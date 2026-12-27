//! A table scan's queues: everything the scan still has to claim, how its
//! workers claim it, how the queues are filled, and each worker's handle onto
//! them for reading deleted positions.

use super::claim_queues::{ClaimQueue, PrefilledQueue, SourceQueues};
use super::claims::{DataFileAwaitingDeletes, PlannedDataFile, PlannedItem, ScanClaim};
use super::speculation::{SPECULATION_ALLOWANCE_FLOOR, SpeculationGate, SpeculationTicket};
use super::{affinity_node, plain_scan_order, steal_order};
use crate::reading::deleted_positions::{DeletedRowsKey, FetchedPositions};
use crate::reading::scan_live_stats::ROW_GROUP_PRUNED_BY_DYNAMIC_FILTER;
use crate::types::deletes::DataFileDeletes;
use crate::types::deletion_bitmap::DeletionBitmap;
use crate::types::metadata::{QueryRowGroupMetadata, RowGroupMetadata, RowSelection};
use crate::types::projection::Projection;
use crate::types::table::ParquetTable;
use crate::{RowGroupFilter, ScanOrder};
use crossbeam_deque::{Injector, Steal};
use dispatch::memory::memory_ctx;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

/// Everything a scan of one table still has to claim, shared by its workers.
/// A row group is queued as its index in the table, on its own or with the
/// other row groups of a file that waits in a queue.
pub(super) struct ScanQueues {
    /// The table the queued indices are row groups of.
    pub(super) table: Arc<ParquetTable>,
    /// The columns the scan reads of every row group.
    projection: Arc<Projection>,
    /// By row group index, how many rows a row group emits whose live rows
    /// are counted in place of reading its file's deleted positions (see
    /// [`create_scan_source`]).
    ///
    /// [`create_scan_source`]: super::create_scan_source
    counted_live_rows: Vec<Option<usize>>,
    /// What is expected to be in memory: the row groups the decompressed
    /// cache holds pages of, and the data files with such a row group whose
    /// deleted rows the cache of deleted rows seemed to keep.
    pub(super) expected_in_memory: SourceQueues,
    /// What is expected to need a read: every other row group, and every
    /// other data file whose deleted positions are still to be read.
    pub(super) expected_reads: SourceQueues,
    /// The data files that wait whole in the planned queues of
    /// `expected_in_memory` and `expected_reads`.
    pub(super) planned_data_files: Vec<PlannedDataFile>,
    /// The data files claimed from `expected_in_memory` whose deleted rows
    /// the cache of deleted rows did not keep whole when a fetcher came to
    /// take them, each with the row groups the filter left it. A fetcher
    /// takes these after the row-group cache misses and before anything in
    /// `expected_reads`: at least one row group of each had cached pages
    /// when the scan was queued.
    deleted_rows_cache_misses: Injector<DataFileAwaitingDeletes>,
    /// The reads of deleted positions that have come back and wait to be
    /// handed on to the stages that gather the positions, oldest first, by
    /// the node of the worker that asked for them; none for a scan no row
    /// group of which waits for its file's deleted rows.
    ///
    /// A read is not handed on while its node has an in-memory row group to
    /// take, and a worker of any node may be the one to take the last of
    /// those, which wakes no other worker. So no read is left to the workers
    /// of its node alone: whichever worker takes that row group comes to the
    /// read itself (see
    /// [`ScanDeleteQueues::take_fetched_positions_to_hand_on`]).
    ///
    /// - A worker that sends the row group on did work, so it has turns
    ///   until one finds nothing else to do and hands the read on.
    /// - A worker whose claim prunes the row group on its CPU turn goes on
    ///   to the read in that turn.
    /// - A worker whose claim prunes it as it steals, with nothing else to
    ///   do, wakes itself for one more turn (see [`InMemoryInjector::steal`]).
    ///
    /// [`InMemoryInjector::steal`]: super::InMemoryInjector#method.steal
    fetched_positions_by_node: Vec<Injector<FetchedPositions>>,
    /// The row groups that still wait for their file's deleted rows: the
    /// count when the queues were filled, less each one that has taken them
    /// since or was pruned (see [`ScanQueues::note_deletes_settled`]).
    row_groups_awaiting_deletes: AtomicUsize,
    /// The row groups neither claimed nor pruned yet: those in a queue and
    /// those waiting for their file's deleted positions (see
    /// [`ScanQueues::note_claimed`]).
    unclaimed_row_groups: AtomicUsize,
    filter: Option<RowGroupFilter>,
    speculation: Option<Arc<SpeculationGate>>,
}

impl ScanQueues {
    /// Count `row_groups` row groups as claimed or pruned, and wake the pool
    /// when the last one goes. A worker can park without having finished its
    /// pipeline while a row group is left: it found the queues not empty and
    /// then nothing to claim, because another worker took the row group in
    /// between or a Top-N scan's throttle turned it away. Neither the drain
    /// nor the finish cascade wakes such a worker on its own: a claim sends
    /// it nothing, and the finish protocol needs *every* worker to run its
    /// own finalization. Without this wake the query hangs with the pool
    /// parked one step short of done.
    pub(super) fn note_claimed(&self, row_groups: usize) {
        let unclaimed = &self.unclaimed_row_groups;
        if row_groups > 0 && unclaimed.fetch_sub(row_groups, Ordering::Relaxed) == row_groups {
            dispatch::waker::waker_set().notify_all();
        }
    }

    /// The metadata the row group at `row_group_index` of the table is read
    /// through. A row group whose live rows are counted emits that many with
    /// none of its file's deleted positions read.
    pub(super) fn build_claimed_row_group(&self, row_group_index: usize) -> QueryRowGroupMetadata {
        let row_group = QueryRowGroupMetadata::new(
            &self.table,
            row_group_index,
            RowSelection::All,
            self.projection.clone(),
        );
        let counted_live_rows = self.counted_live_rows.get(row_group_index);
        match counted_live_rows.copied().flatten() {
            Some(live_rows) if row_group.awaits_deleted_rows() => {
                row_group.with_counted_live_rows(live_rows as u64)
            }
            _ => row_group,
        }
    }

    /// The deleted rows of `data_file_awaiting_deletes`, claimed from what is
    /// expected to be in memory, when the cache of deleted rows keeps them
    /// whole: every position deleted from the data file, pinned for as long
    /// as the bitmap is held.
    fn find_cached_deleted_rows(
        &self,
        data_file_awaiting_deletes: &DataFileAwaitingDeletes,
    ) -> Option<Arc<DeletionBitmap>> {
        let planned_data_file = &self.planned_data_files[data_file_awaiting_deletes.file_index];
        let cached_rows_key = planned_data_file.cached_rows_key.as_ref();
        let cached_rows_key = cached_rows_key
            .expect("a data file expected in memory waits with what keeps its deleted rows");
        let deleted_rows = cached_rows_key.find_whole(memory_ctx().deleted_rows_cache())?;
        Some(Arc::new(deleted_rows))
    }

    /// Queue `data_file_awaiting_deletes`, whose deleted rows the cache of
    /// deleted rows does not keep whole, with its row groups among the
    /// deleted-rows cache misses, for a fetcher to read its deleted
    /// positions. It keeps its slot of the allowance until they are read.
    /// One worker near `node`, the calling worker's, is woken for it.
    fn queue_deleted_rows_cache_miss(
        &self,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
        node: usize,
    ) {
        self.deleted_rows_cache_misses
            .push(data_file_awaiting_deletes);
        // A push into a queue, unlike a channel send, wakes nobody.
        dispatch::waker::waker_set().notify_one_near(node);
    }

    /// Queue the row groups of `data_file_awaiting_deletes` now that
    /// `deleted_rows`, every position deleted from it, is at hand: each
    /// holds the positions from here on when one falls in it, and goes to
    /// its node's `row_groups_with_pinned_deletes` of what is expected to be
    /// in memory when the decompressed cache holds pages of it, of the
    /// expected reads otherwise. One worker is woken near each node that is
    /// handed a row group, and a worker that claims one wakes the next while
    /// more wait (see
    /// [`Self::admit_row_group_with_pinned_deletes_unless_pruned`]). The
    /// data file's slot of a Top-N scan's allowance, and what it counts
    /// against a worker's read-ahead budget, go back once they are queued.
    fn queue_row_groups_with_pinned_deletes(
        &self,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
        deleted_rows: &Arc<DeletionBitmap>,
    ) {
        let DataFileAwaitingDeletes {
            row_groups,
            reservation,
            read_ahead_charge,
            ..
        } = data_file_awaiting_deletes;
        let row_group_count = row_groups.len();
        let node_count = self.expected_reads.count_nodes();
        let mut nodes_to_notify = vec![false; node_count];
        for mut row_group in row_groups {
            row_group.hold_deleted_rows(deleted_rows);
            let metadata = row_group.get_metadata();
            let node = affinity_node(metadata, node_count);
            let source = if metadata.live_decompressed_pages.load(Ordering::Relaxed) > 0 {
                &self.expected_in_memory
            } else {
                &self.expected_reads
            };
            source.push_row_group_with_pinned_deletes(node, row_group);
            nodes_to_notify[node] = true;
        }
        // The row groups are queued before they stop counting as waiting,
        // so the scan never looks drained in between.
        self.note_deletes_settled(row_group_count);
        drop(reservation);
        // The data file counts against the budget until its row groups are
        // queued.
        drop(read_ahead_charge);
        // A push into a queue, unlike a channel send, wakes nobody.
        for (node, should_notify) in nodes_to_notify.into_iter().enumerate() {
            if should_notify {
                dispatch::waker::waker_set().notify_one_near(node);
            }
        }
    }

    /// Claim from the queues `node` has in `source`, one of the scan's two
    /// sources, for a worker of the node: a row group with pinned deletes
    /// when the node has one, the next planned item otherwise. One attempt
    /// at one queue (see [`Self::claim_one`]), so a queue of row groups with
    /// pinned deletes that is not empty is the only one tried, whatever
    /// comes of it.
    pub(super) fn claim_from_own_node(
        self: &Arc<Self>,
        source: &SourceQueues,
        node: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<ScanClaim> {
        if let Some(pinned_deletes_queue) = source.find_pinned_deletes_queue(node)
            && !pinned_deletes_queue.is_empty()
        {
            return self.claim_one(pinned_deletes_queue, |row_group, ticket| {
                ScanClaim::admit_row_group_with_pinned_deletes(
                    self,
                    row_group,
                    ticket,
                    node,
                    custom_stat_sender,
                )
            });
        }
        self.claim_one(&source.planned[node], |next, ticket| {
            ScanClaim::admit_planned(self, next, ticket, node, custom_stat_sender)
        })
    }

    /// Claim for a worker of `node` from the queues every node has in
    /// `source`, one of the scan's two sources: a row group with pinned
    /// deletes of any node before a planned item of any, and within each
    /// the queue of `node` first (see [`Self::claim_from_any_node`]).
    pub(super) fn claim_from_every_node(
        self: &Arc<Self>,
        source: &SourceQueues,
        node: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<ScanClaim> {
        self.claim_from_any_node(
            &source.row_groups_with_pinned_deletes,
            node,
            |row_group, ticket| {
                ScanClaim::admit_row_group_with_pinned_deletes(
                    self,
                    row_group,
                    ticket,
                    node,
                    custom_stat_sender,
                )
            },
        )
        .or_else(|| {
            self.claim_from_any_node(&source.planned, node, |next, ticket| {
                ScanClaim::admit_planned(self, next, ticket, node, custom_stat_sender)
            })
        })
    }

    /// Claim one item of `queue`, a queue of `node`'s or another node's, for a
    /// worker of `node`: `None` when the scan is throttled, the queue is empty or
    /// another worker was at it, or the item claimed was pruned. A single
    /// attempt, so a hot loop does not spin on a queue another worker is at;
    /// the next call tries again.
    fn claim_one<T>(
        &self,
        queue: &impl ClaimQueue<T>,
        admit: impl FnOnce(T, SpeculationTicket<'_>) -> Option<ScanClaim>,
    ) -> Option<ScanClaim> {
        // This pre-check is a plain load; once the queue drains (every pass
        // for the rest of the query) it avoids a write to what the queue's
        // workers share per call.
        if queue.is_empty() {
            return None;
        }
        let ticket = self.acquire_speculation_ticket()?;
        // With no item taken, dropping the ticket releases its reservation; the
        // next call tries again.
        let item = queue.try_take()?;
        admit(item, ticket)
    }

    /// Claim from the queues of every node, the one of `node` first, until an
    /// item is admitted: `None` when the scan is throttled or every queue is
    /// drained.
    fn claim_from_any_node<T>(
        &self,
        node_queues: &[impl ClaimQueue<T>],
        node: usize,
        mut admit: impl FnMut(T, SpeculationTicket<'_>) -> Option<ScanClaim>,
    ) -> Option<ScanClaim> {
        let queue_count = node_queues.len();
        // A ticket is acquired only once a non-empty queue is found; an attempt
        // another worker defeated, or a queue drained under us, carries it to
        // the next attempt rather than bouncing the reservation off the gate.
        let mut ticket = None;
        for offset in 0..queue_count {
            let queue = &node_queues[(node + offset) % queue_count];
            // An attempt that takes nothing comes back here: a drained queue
            // ends the loop, and one another worker was at is tried again.
            while !queue.is_empty() {
                let held = match ticket.take() {
                    Some(held) => held,
                    None => self.acquire_speculation_ticket()?,
                };
                match queue.try_take() {
                    Some(item) => {
                        // A pruned item released the ticket; keep claiming
                        // (back through the gate) rather than handing the
                        // worker a no-op.
                        if let Some(claimed) = admit(item, held) {
                            return Some(claimed);
                        }
                    }
                    None => ticket = Some(held),
                }
            }
        }
        None
    }

    /// Claim a row group with pinned deletes, one of a data file whose
    /// deleted rows are at hand: `None` (and the ticket released) when the
    /// row-group filter [prunes](Self::prune) it. While more of them wait at
    /// `node`, the claiming worker's, one more worker is woken for them:
    /// queuing a data file's row groups wakes one worker near a node however
    /// many of them the node is handed.
    pub(super) fn admit_row_group_with_pinned_deletes_unless_pruned(
        &self,
        row_group: QueryRowGroupMetadata,
        ticket: SpeculationTicket<'_>,
        node: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<QueryRowGroupMetadata> {
        self.note_claimed(1);
        if self.prune(row_group.get_metadata(), custom_stat_sender) {
            return None;
        }
        self.admit_claim(ticket, node);
        let (in_memory, reads) = (&self.expected_in_memory, &self.expected_reads);
        if in_memory.has_row_groups_with_pinned_deletes_at(node)
            || reads.has_row_groups_with_pinned_deletes_at(node)
        {
            dispatch::waker::waker_set().notify_one_near(node);
        }
        Some(row_group)
    }

    /// Whether the row-group filter proves `row_group` holds no matching
    /// row, which is reported through `custom_stat_sender`.
    pub(super) fn prune(
        &self,
        row_group: &RowGroupMetadata,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> bool {
        let is_pruned = self
            .filter
            .as_ref()
            .is_some_and(|filter| !filter(row_group));
        if is_pruned {
            custom_stat_sender.report(ROW_GROUP_PRUNED_BY_DYNAMIC_FILTER, || {
                row_group.describe_for_live_stats()
            });
        }
        is_pruned
    }

    /// Admit a claimed row group: its ticket becomes the claim's outstanding
    /// count. `node` is the claiming worker's.
    pub(super) fn admit_claim(&self, ticket: SpeculationTicket<'_>, node: usize) {
        if let SpeculationTicket::Reserved(gate) = &ticket {
            // The ticket becomes the claim's outstanding count (released when
            // the row group is decoded). While throttled the
            // pool is mostly parked (gated claims are no-op passes) and a
            // claim, unlike a channel send, wakes nobody on its own; waking
            // one worker per admitted claim lets the working set grow with
            // the allowance. The wake prefers this node but spills to the
            // others when nobody here is parked: every other wake during the
            // throttled phase is node-local, so a purely local wake can leave
            // an entire node parked for the whole phase whenever the other
            // node wins the early tickets (a self-reinforcing race: awake
            // workers claim freed tickets before parked ones hear of them),
            // while an unconditional cross-node wake invites remote workers
            // to claim, and decode through, the other node's cached bytes
            // even when local workers were available.
            gate.admitted_claims.fetch_add(1, Ordering::Relaxed);
            dispatch::waker::waker_set().notify_one_near(node);
        }
        ticket.transfer_to_row_group();
    }

    /// Reserve a slot in the speculation allowance, or `None` when the scan is
    /// currently throttled (the allowance already claimed). The reservation
    /// happens *before* the queue pop and atomically (reserve, then check), so
    /// a burst of workers racing the gate cannot collectively overshoot it:
    /// each one either holds a counted slot or backs off. A plain load screens
    /// out the already-throttled case first, so denied passes (every spinning
    /// worker's, while the gate is closed) don't write the shared counter.
    ///
    /// The allowance ramps instead of staying a fixed cap: every *admitted*
    /// claim raises it, so a scan whose boundary can't keep up - a selective
    /// filter above it, a boundary with no publisher, statistics it can't
    /// prune - opens up geometrically instead of trickling forever, and a
    /// boundary that never helps converges to an unthrottled scan. Pruned
    /// claims release their ticket without raising the allowance, so a
    /// well-converged boundary keeps the scan at the small cap while the
    /// remaining queue drains as cheap stats checks.
    pub(super) fn acquire_speculation_ticket(&self) -> Option<SpeculationTicket<'_>> {
        let Some(speculation) = &self.speculation else {
            return Some(SpeculationTicket::Unthrottled);
        };
        let allowance = SPECULATION_ALLOWANCE_FLOOR
            .max(speculation.admitted_claims.load(Ordering::Relaxed) / 2);
        if speculation.outstanding.load(Ordering::Relaxed) >= allowance {
            return None;
        }
        if speculation.outstanding.fetch_add(1, Ordering::Relaxed) >= allowance {
            speculation.outstanding.fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        Some(SpeculationTicket::Reserved(speculation))
    }

    /// The indices in the table of the row groups the row-group filter does
    /// not [prune](Self::prune) of the data file at `file_index` of the
    /// scan's planned data files, as the data file is claimed. `None` when
    /// it prunes them all: the data file's deleted positions are then never
    /// read.
    pub(super) fn prune_claimed_file(
        &self,
        file_index: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<Vec<usize>> {
        let file = &self.planned_data_files[file_index];
        let queued_row_groups = file.row_group_indices.iter().copied();
        let kept_row_groups: Vec<usize> = queued_row_groups
            .filter(|&row_group_index| {
                !self.prune(&self.table.row_groups[row_group_index], custom_stat_sender)
            })
            .collect();
        let pruned_row_groups = file.row_group_indices.len() - kept_row_groups.len();
        self.note_claimed(pruned_row_groups);
        self.note_deletes_settled(pruned_row_groups);
        (!kept_row_groups.is_empty()).then_some(kept_row_groups)
    }

    /// Count `row_groups` fewer row groups as waiting for their file's
    /// deleted rows: each has them at hand from here on, or was pruned. No row
    /// group starts to wait once the queues are filled, so the count only
    /// falls. The pool is woken when it runs out, for the workers that found
    /// nothing to claim while it had not: every worker then owes its finish.
    pub(super) fn note_deletes_settled(&self, row_groups: usize) {
        let awaited = &self.row_groups_awaiting_deletes;
        if row_groups > 0 && awaited.fetch_sub(row_groups, Ordering::AcqRel) == row_groups {
            dispatch::waker::waker_set().notify_all();
        }
    }
}

/// One worker's handle onto a table scan's queues, for what reading deleted
/// positions needs of them: taking a data file whose deleted rows the cache
/// did not keep whole, queueing a data file's row groups once its deleted
/// rows are at hand, and keeping the reads of positions that have come back
/// until they are handed on.
pub struct ScanDeleteQueues {
    queues: Arc<LazyScanQueues>,
    /// Index of this worker's node's queues.
    numa_node_idx: usize,
}

impl ScanQueues {
    /// Whether the scan's claims are throttled while a Top-N boundary converges.
    pub(super) fn is_top_n_throttled(&self) -> bool {
        self.speculation.is_some()
    }

    /// Whether the queues of what is expected to be in memory have nothing
    /// left to claim for now: a row group that waits for a read of its
    /// file's deleted positions is in no queue yet.
    pub(super) fn are_in_memory_queues_empty(&self) -> bool {
        self.expected_in_memory.is_planned_empty()
            && self.expected_in_memory.is_pinned_deletes_queue_empty()
    }

    /// Whether `node` has something expected in memory left to claim,
    /// planned or with pinned deletes.
    fn has_in_memory_work_at(&self, node: usize) -> bool {
        !self.expected_in_memory.is_empty_at(node)
    }

    /// Take the oldest read of deleted positions that waits at `node`.
    fn take_fetched_positions(&self, node: usize) -> Option<FetchedPositions> {
        loop {
            match self.fetched_positions_by_node[node].steal() {
                Steal::Success(fetched) => return Some(fetched),
                Steal::Empty => return None,
                Steal::Retry => {}
            }
        }
    }

    /// The nodes a worker of `node` hands reads of deleted positions on
    /// from, as the queues stand, its own first. None while its own node
    /// has an in-memory row group to take, which goes before the positions
    /// of one more file are decoded: the worker that found none may only
    /// have lost it to another. Nor a node that has one, whose reads are
    /// taken first by its own workers or by this one.
    ///
    /// A Top-N scan hands on from every node whatever is queued: its
    /// throttle may refuse a worker a row group that is queued, and a file
    /// whose positions wait holds a slot of the allowance the throttle
    /// counts.
    fn find_nodes_to_hand_on_from(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        let is_top_n_throttled = self.is_top_n_throttled();
        let is_own_node_held = !is_top_n_throttled && self.has_in_memory_work_at(node);
        let node_count = self.fetched_positions_by_node.len();
        (0..node_count)
            .filter(move |_| !is_own_node_held)
            .map(move |offset| (node + offset) % node_count)
            .filter(move |&candidate| is_top_n_throttled || !self.has_in_memory_work_at(candidate))
    }

    /// Whether a worker of `node` has a read of deleted positions to hand
    /// on, as the queues stand: one waits at a node it hands reads on from.
    pub(super) fn can_hand_on_fetched_positions(&self, node: usize) -> bool {
        self.find_nodes_to_hand_on_from(node)
            .any(|candidate| !self.fetched_positions_by_node[candidate].is_empty())
    }
}

impl ScanDeleteQueues {
    /// The deleted rows of `data_file_awaiting_deletes`, claimed from what is
    /// expected to be in memory, when the cache of deleted rows keeps them
    /// whole (see [`ScanQueues::find_cached_deleted_rows`]). The data
    /// file's row groups are then
    /// [queued with them](Self::queue_row_groups_with_pinned_deletes), and
    /// otherwise the data file is
    /// [queued for a read](Self::queue_deleted_rows_cache_miss).
    pub fn find_cached_deleted_rows(
        &self,
        data_file_awaiting_deletes: &DataFileAwaitingDeletes,
    ) -> Option<Arc<DeletionBitmap>> {
        let queues = self.queues.get();
        let queues = queues.expect("a file is claimed from the queues once they are filled");
        queues.find_cached_deleted_rows(data_file_awaiting_deletes)
    }

    /// Queue `data_file_awaiting_deletes`, claimed from what is expected to
    /// be in memory, among the deleted-rows cache misses: the cache of
    /// deleted rows does not keep its deleted rows whole, so a fetcher is to
    /// read its deleted positions (see
    /// [`ScanQueues::queue_deleted_rows_cache_miss`]).
    pub fn queue_deleted_rows_cache_miss(
        &self,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
    ) {
        let queues = self.queues.get();
        let queues = queues.expect("a file is claimed from the queues once they are filled");
        queues.queue_deleted_rows_cache_miss(data_file_awaiting_deletes, self.numa_node_idx);
    }

    /// Take a data file claimed from what is expected to be in memory whose
    /// deleted rows the cache of deleted rows did not keep whole when a
    /// fetcher came to take them, to read its deleted positions for the row
    /// groups the filter left it.
    pub fn take_deleted_rows_cache_miss(&self) -> Option<DataFileAwaitingDeletes> {
        let queues = self.queues.get()?;
        loop {
            match queues.deleted_rows_cache_misses.steal() {
                Steal::Success(data_file_awaiting_deletes) => {
                    return Some(data_file_awaiting_deletes);
                }
                Steal::Empty => return None,
                Steal::Retry => {}
            }
        }
    }

    /// Queue the row groups of `data_file_awaiting_deletes` now that
    /// `deleted_rows`, every position deleted from it, is at hand (see
    /// [`ScanQueues::queue_row_groups_with_pinned_deletes`]).
    pub fn queue_row_groups_with_pinned_deletes(
        &self,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
        deleted_rows: &Arc<DeletionBitmap>,
    ) {
        let queues = self.queues.get();
        let queues = queues.expect("a file is claimed from the queues once they are filled");
        queues.queue_row_groups_with_pinned_deletes(data_file_awaiting_deletes, deleted_rows);
    }

    /// Queue `fetched`, a read of deleted positions that has come back to
    /// this worker, at its node, for a fetcher to hand on.
    pub(crate) fn queue_fetched_positions(&self, fetched: FetchedPositions) {
        let queues = self.queues.get();
        let queues = queues.expect("a file is claimed from the queues once they are filled");
        queues.fetched_positions_by_node[self.numa_node_idx].push(fetched);
        // A push into a queue, unlike a channel send, wakes nobody.
        dispatch::waker::waker_set().notify_one_near(self.numa_node_idx);
    }

    /// Take the oldest read of deleted positions that has come back to a
    /// worker of this one's node, to hand it on, or with none waiting
    /// there, one that has come back to a worker of the next node in turn
    /// that has one. Unless the scan is a Top-N scan, none is taken while
    /// this worker's node has an in-memory row group to take, nor is a read
    /// of a node that has one (see
    /// [`ScanQueues::find_nodes_to_hand_on_from`]). Queues still to be
    /// filled hold no read.
    pub(crate) fn take_fetched_positions_to_hand_on(&self) -> Option<FetchedPositions> {
        let queues = self.queues.get()?;
        queues
            .find_nodes_to_hand_on_from(self.numa_node_idx)
            .find_map(|node| queues.take_fetched_positions(node))
    }

    /// Whether a read of deleted positions that has come back, to a worker
    /// of any node, still waits to be handed on.
    pub(crate) fn has_fetched_positions_to_hand_on(&self) -> bool {
        let queues = self.queues.get();
        queues.is_some_and(|queues| {
            queues
                .fetched_positions_by_node
                .iter()
                .any(|queue| !queue.is_empty())
        })
    }

    /// Whether a row group still waits for its file's deleted rows: no
    /// worker is done while one does, as any of them may be the one to read
    /// the positions it turns out to need. Queues still to be filled may
    /// hold such a row group.
    pub fn has_row_groups_awaiting_deletes(&self) -> bool {
        self.queues
            .get()
            .is_none_or(|queues| queues.row_groups_awaiting_deletes.load(Ordering::Acquire) > 0)
    }
}

/// Factory of each worker's [`ScanDeleteQueues`], its handle onto a scan's
/// queues for reading deleted positions (see [`create_scan_source`]).
///
/// [`create_scan_source`]: super::create_scan_source
#[derive(Clone)]
pub struct ScanDeleteQueuesFactory {
    pub(super) queues: Arc<LazyScanQueues>,
}

impl ScanDeleteQueuesFactory {
    /// Runs on the worker thread, so the handle can snapshot which node's
    /// queues are local to it, and the scan's queues are filled by the
    /// first worker to build a handle on them.
    pub(crate) fn build(&self) -> ScanDeleteQueues {
        self.queues.try_fill_once();
        ScanDeleteQueues {
            queues: self.queues.clone(),
            numa_node_idx: dispatch::worker::current_node(),
        }
    }
}

/// A scan's queues, filled once by the first worker to build a handle on
/// them: filling asks the pool's cache of deleted rows what it holds, which
/// only a worker can.
///
/// Two fields so that no worker waits for the one filling. `fill` goes to one
/// worker; until it is done the others see `filled` empty, find nothing to
/// claim and the scan unfinished, and are woken when it is set. A `LazyLock`
/// would block them instead.
pub(super) struct LazyScanQueues {
    /// Fills the queues; taken by the one worker that runs it.
    pub(super) fill: Mutex<Option<FillScanQueues>>,
    /// The queues, which each claim taken off them keeps a handle on.
    pub(super) filled: OnceLock<Arc<ScanQueues>>,
}

pub(super) type FillScanQueues = Box<dyn FnOnce() -> ScanQueues + Send>;

impl LazyScanQueues {
    /// Fill the queues on the calling worker, unless a worker has taken that
    /// on before it.
    pub(super) fn try_fill_once(&self) {
        let fill = match self.fill.try_lock() {
            Ok(mut fill) => fill.take(),
            // The worker holding the lock is taking the fill, or finding it
            // taken.
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(_)) => unreachable!("taking the fill never panics"),
        };
        let Some(fill) = fill else {
            return;
        };
        let is_first_fill = self.filled.set(Arc::new(fill())).is_ok();
        assert!(is_first_fill, "a scan's queues are filled once");
        // A worker that found the queues still to be filled may have parked,
        // and a push into a queue, unlike a channel send, wakes nobody.
        dispatch::waker::waker_set().notify_all();
    }

    /// The queues, once they are filled.
    pub(super) fn get(&self) -> Option<&Arc<ScanQueues>> {
        self.filled.get()
    }
}

/// Whether a scan of `table` has a file whose deleted positions it is still
/// to read: one with deleted positions and a row group whose
/// live rows `counted_live_rows` does not count (see
/// [`create_scan_source`]). It is told from the table's metadata, so a scan
/// knows which stages it has before its queues are filled.
///
/// [`create_scan_source`]: super::create_scan_source
pub(crate) fn has_data_files_awaiting_deletes(
    table: &ParquetTable,
    counted_live_rows: &[Option<usize>],
) -> bool {
    let mut row_groups = table.row_groups.iter().enumerate();
    row_groups.any(|(index, row_group)| {
        find_awaited_deletes(row_group, index, counted_live_rows).is_some()
    })
}

/// The deletes of the file of `row_group`, the row group at `index` of a
/// scan's table, when the scan reads the row group only once it has read the
/// file's deleted positions: the file has some, and
/// `counted_live_rows` does not count the row group's live rows.
fn find_awaited_deletes<'a>(
    row_group: &'a RowGroupMetadata,
    index: usize,
    counted_live_rows: &[Option<usize>],
) -> Option<&'a Arc<DataFileDeletes>> {
    let deletes = row_group.deletes.as_ref()?;
    let is_counted = counted_live_rows.get(index).copied().flatten().is_some();
    (!is_counted).then_some(deletes)
}

/// The queues of a scan of `table` (see [`create_scan_source`]), filled as
/// the caches of the pool stand now.
///
/// [`create_scan_source`]: super::create_scan_source
pub(super) fn fill_scan_queues(
    table: &Arc<ParquetTable>,
    projection: Projection,
    filter: Option<RowGroupFilter>,
    scan_order: Option<ScanOrder>,
    outstanding_row_groups: Option<Arc<AtomicUsize>>,
    node_count: usize,
    counted_live_rows: Vec<Option<usize>>,
) -> ScanQueues {
    let order = match &scan_order {
        Some(order) => steal_order(table, order),
        None => plain_scan_order(table, &projection),
    };
    let projection = Arc::new(projection);
    // Read in the table's order, the order the row groups' metadata lies in
    // memory in; the scan's order visits it at random.
    let is_expected_in_memory: Vec<bool> = table
        .row_groups
        .iter()
        .map(|row_group| row_group.live_decompressed_pages.load(Ordering::Relaxed) > 0)
        .collect();
    let awaited_deletes: Vec<Option<&Arc<DataFileDeletes>>> = table
        .row_groups
        .iter()
        .enumerate()
        .map(|(index, row_group)| find_awaited_deletes(row_group, index, &counted_live_rows))
        .collect();

    // What the scan claims, in its order: a row group, or a file standing
    // where the first of its row groups does.
    let mut planned_items = Vec::with_capacity(order.len());
    let mut planned_data_files: Vec<PlannedDataFile> = Vec::new();
    // The row groups of a data file share its deletes, which tell it from
    // every other data file of the table.
    let mut file_indices: HashMap<*const DataFileDeletes, usize> = HashMap::new();
    let mut row_groups_awaiting_deletes = 0;
    for &index in &order {
        let Some(deletes) = awaited_deletes[index] else {
            planned_items.push(PlannedItem::RowGroup(index));
            continue;
        };
        row_groups_awaiting_deletes += 1;
        match file_indices.entry(Arc::as_ptr(deletes)) {
            Entry::Occupied(file_index) => {
                let file = &mut planned_data_files[*file_index.get()];
                file.row_group_indices.push(index);
            }
            Entry::Vacant(file_index) => {
                file_index.insert(planned_data_files.len());
                planned_items.push(PlannedItem::DataFileAwaitingDeletes(
                    planned_data_files.len(),
                ));
                planned_data_files.push(PlannedDataFile {
                    deletes: deletes.clone(),
                    row_group_indices: vec![index],
                    cached_rows_key: None,
                });
            }
        }
    }
    // The caches are asked only about a file with a row group the scan
    // expects in memory, and once for the file.
    for file in &mut planned_data_files {
        let mut row_groups = file.row_group_indices.iter();
        if row_groups.any(|&index| is_expected_in_memory[index]) {
            let open_file = &table.row_groups[file.row_group_indices[0]].open_file;
            let key = DeletedRowsKey::new(open_file, &file.deletes);
            let deleted_rows_cache = memory_ctx().deleted_rows_cache();
            file.cached_rows_key =
                Some(key).filter(|key| key.peek_is_cached_whole(deleted_rows_cache));
        }
    }

    let mut in_memory: Vec<Vec<PlannedItem>> = vec![Vec::new(); node_count];
    let mut reads: Vec<Vec<PlannedItem>> = vec![Vec::new(); node_count];
    for planned_item in planned_items {
        let (first_row_group, waits_in_memory) = match planned_item {
            PlannedItem::RowGroup(index) => (index, is_expected_in_memory[index]),
            PlannedItem::DataFileAwaitingDeletes(file_index) => {
                let file = &planned_data_files[file_index];
                (file.row_group_indices[0], file.cached_rows_key.is_some())
            }
        };
        let node_queues = if waits_in_memory {
            &mut in_memory
        } else {
            &mut reads
        };
        let node = affinity_node(&table.row_groups[first_row_group], node_count);
        node_queues[node].push(planned_item);
    }

    // A row group that awaits deleted rows is queued once they are at hand,
    // and a read of deleted positions comes back only to a scan with such a
    // row group: a scan with none builds no queue of either.
    let delete_queue_count = if row_groups_awaiting_deletes == 0 {
        0
    } else {
        node_count
    };
    let build_pinned_deletes_queues = || (0..delete_queue_count).map(|_| Injector::new()).collect();
    ScanQueues {
        table: table.clone(),
        projection,
        counted_live_rows,
        expected_in_memory: SourceQueues {
            planned: in_memory.into_iter().map(PrefilledQueue::new).collect(),
            row_groups_with_pinned_deletes: build_pinned_deletes_queues(),
        },
        expected_reads: SourceQueues {
            planned: reads.into_iter().map(PrefilledQueue::new).collect(),
            row_groups_with_pinned_deletes: build_pinned_deletes_queues(),
        },
        planned_data_files,
        deleted_rows_cache_misses: Injector::new(),
        fetched_positions_by_node: (0..delete_queue_count).map(|_| Injector::new()).collect(),
        row_groups_awaiting_deletes: AtomicUsize::new(row_groups_awaiting_deletes),
        unclaimed_row_groups: AtomicUsize::new(order.len()),
        filter,
        speculation: outstanding_row_groups.map(|outstanding| {
            Arc::new(SpeculationGate {
                outstanding,
                admitted_claims: AtomicUsize::new(0),
            })
        }),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A scan's handle for reading deleted positions as a worker of the
    /// first node builds it, the scan's queues filled if no handle was built
    /// before.
    pub(crate) fn build_delete_queues_of_first_node(
        delete_queues: &ScanDeleteQueuesFactory,
    ) -> ScanDeleteQueues {
        delete_queues.queues.try_fill_once();
        ScanDeleteQueues {
            queues: delete_queues.queues.clone(),
            numa_node_idx: 0,
        }
    }
}
