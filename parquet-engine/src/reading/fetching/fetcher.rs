//! The [`RowGroupFetcher`]: drives the column-chunk IO for in-flight row groups.
//!
//! It accepts claimed row groups, as their metadata
//! ([`QueryRowGroupMetadata`]) or as the claims of a table scan, which it
//! builds the metadata for (see [`FetcherInput`]), takes the pages
//! the decompressed cache already holds for each one, and reads the rest of
//! its projected column chunks — local files via io_uring disk reads, remote
//! objects via HTTP range reads on the same ring. Non-key compaction reads keep
//! completed buffers compressed until the shared release order allows them through. The
//! slot/routing/in-flight bookkeeping lives in the dispatch requester; this
//! type retains only the [`RowGroupRequest`] keyed by the logical request id.
//!
//! A table scan's fetcher. Solid arrows are what it takes and sends on.
//! Dashed arrows are what is put in the scan's queues as the scan runs.
//!
//! ```text
//!   ┌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┐
//!   ╎ a table scan's queues: state its workers share, not an operator ╎◀┄┄┄┄┄┄┄┐
//!   └╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┘        ┆
//!        │ 1            │ 2b*          │ 3                ▲                    ┆
//!        │              │              │                  ┆ 4*                 ┆ 5*
//!        ▼              ▼              ▼                  ▼                    ┆
//!   ┌─────────────────────────────────────────────────────────────────┐        ┆
//!   │                         RowGroupFetcher                         │◀──▶ 2a ┆
//!   └─────────────────────────────────────────────────────────────────┘        ┆
//!        │ RowGroupBuffer                 │ FetchedPositions*                  ┆
//!        ▼                                ▼                                    ┆
//!   the next stage              ┌─────────────────────────────────────┐        ┆
//!                               │ stages gathering deleted positions* │┄┄┄┄┄┄┄┄┘
//!                               └─────────────────────────────────────┘
//!
//!   1   Expected in memory: the in-memory injector, the operator's input,
//!       taken in `consume`. A row group expected to be in memory, or a
//!       data file whose deleted rows seemed cached.
//!   2a  Row-group cache misses: a row group of 1 that needs a read after
//!       all. A queue every worker's fetcher shares: pushed to in `consume`,
//!       taken from when the fetcher asks for a read.
//!   2b* Deleted-rows cache misses: a data file of 1 whose deleted rows
//!       were expected in the cache of deleted rows and were not all there,
//!       taken when the fetcher asks for a read.
//!   3   Expected reads: the read injector, which the fetcher holds, taken
//!       when it asks for a read. A row group, or a data file whose deleted
//!       positions are to be read.
//!   4*  A read of positions that has come back is queued in the scan's
//!       queues, by node, until a fetcher takes it to hand it on.
//!   5*  Once a data file's deleted rows are at hand its row groups are
//!       queued, each holding the data file's bitmap when a deleted row
//!       falls in it, for 1 and 3 to hand out: by the stages, or by the
//!       fetcher where the cache of deleted rows keeps them.
//! ```
//!
//! What is marked `*` is there only in a scan with data files whose deleted
//! positions are still to be read; the stages that gather them are those of
//! [`crate::reading::deleted_positions`]. A late materialization's fetcher
//! takes 1 and 3 from queues its materializer sends row groups to and has a
//! 2a of its own, and a compaction's takes 3 alone, from the queue its row
//! groups are sent to: neither has a scan's queues.
//!
//! What the fetcher does with each source:
//!
//! - What is expected in memory (1) arrives on its input channel and is
//!   taken on the worker's CPU turn, which reaches the fetcher only when
//!   nothing further down the pipeline has work. A row group that is in
//!   memory is sent on straight away. One that needs a read after all is
//!   not read there: it is pushed to the row-group cache misses (2a). A
//!   data file that arrives there has its deleted rows taken from the cache
//!   of deleted rows, and goes to the deleted-rows cache misses (2b) when
//!   the cache does not keep them whole (see
//!   [Deleted positions](#deleted-positions)).
//! - The cache misses (2a, 2b) are shared by every worker's fetcher and
//!   kept in the order they were found.
//! - The expected reads (3) wait in a receiver the fetcher holds itself.
//!
//! The next read asked for is a row-group cache miss (2a) when there is one,
//! then a deleted-rows cache miss (2b), and only then an expected read (3).
//!
//! - The decompressed cache holds part of a row group of 2a, so its read is
//!   the smaller one and those pages are there to be used before they are
//!   evicted. It is one read from being worked on, and counts only its own
//!   bytes against the budget.
//! - A data file of 2b needs its deletes read and decoded before any of its
//!   row groups can be worked on, and its charge also counts its row groups
//!   that have no cached pages. It goes before the expected reads because at
//!   least one of its row groups had cached pages when the scan was queued.
//!
//! A plain scan asks for the next read whenever the worker saturates the
//! available IO, ahead of its CPU work, so the read is on its way before the
//! worker needs it. A Top-N scan asks only on the CPU turn, once no in-memory
//! row group is left: a row group it asks for early is judged against a
//! boundary that has not tightened yet, and is read for nothing.
//!
//! Every read of a row group counts the row group's projected bytes against
//! the worker's read-ahead budget for the medium the table is read from (see
//! [`dispatch::io::ReadAheadBudget`] and
//! [`ParquetTable::get_read_medium`](crate::ParquetTable::get_read_medium)),
//! and the fetcher asks for one only while that budget has room.
//!
//! A row group whose read has come back is not sent on at once. It waits in
//! the fetcher, still counted against the budget, and is sent on once no
//! in-memory row group is left, so what is in memory is worked on first.
//!
//! # Deleted positions
//!
//! A data file awaiting deletes is one item in place of its first waiting row
//! group. It goes to 1 if any of its row groups has cached pages and all its
//! deleted rows seem cached. Otherwise it goes to 3. The scan filters the row
//! groups on claim and skips the data file if none remain.
//!
//! For a data file from 2b* or 3, [`DeleteReadState`] checks the cache of
//! deleted rows. A complete hit goes straight to 5* at no charge. Otherwise
//! the fetcher reads the blob or each delete file whole, skipping delete files
//! covered by a usable partial bitmap. Before the first read it charges the
//! worker's read-ahead budget for those bytes plus the projected bytes of the
//! remaining row groups with no pages in the decompressed cache.
//!
//! The fetcher queues the bytes at its node (4*) and decodes nothing. The
//! stages check the blob or add positions decoded from delete files to any
//! cached subset. At 5* each row group is queued on its own node. A fetcher
//! can claim it from 1 if it has cached pages, from 3 otherwise. Only row
//! groups with deleted rows pin the bitmap. Queuing releases the data file's
//! charge and Top-N slot, if any. Row-group reads count separately.
//!
//! A blob counts as one read. The fetcher asks for delete files in order, one
//! read per file, as many as the turn allows. On later turns it asks
//! for the rest first, even with a full byte budget. With room in the budget
//! and a read left this turn, it tries 2a, then 2b*, then 3. For 3 it tries
//! its node once, then steals across nodes. Both attempts prefer row groups
//! with pinned deletes to planned items. Top-N defers only 3 while 1 has work
//! on any node.
//!
//! If 1 yields a local claim, [`RowGroupFetcher::consume`] takes the CPU turn.
//! Otherwise `run` tries to hand on one read from 4*, local node first, oldest
//! first per node. A plain scan requires 1 to be empty on both the local node
//! and the read's node. Top-N skips both checks since its throttle can block
//! claims. Handing one on ends the turn. Otherwise `run` tries the next read,
//! then sends one ready row group if it has one.

use super::ReleaseOrder;
use super::delete_reads::DeleteReadState;
use crate::reading::fetching::table_source::claims::FetcherInput;
use crate::reading::scan_live_stats::{ROW_GROUP_FROM_MEMORY, ROW_GROUP_READ};
use crate::types::metadata::QueryRowGroupMetadata;
use crate::types::requests::{RowGroupBuffer, RowGroupRequest};
use dispatch::Receiver;
use dispatch::Sender;
use dispatch::Unary;
use dispatch::WorkStatus;
use dispatch::io::{OperatorIO, ReadAheadCharge, ReadMedium, ReadRequestId, ReadResponse};
use dispatch::memory::{SlabAllocator, memory_ctx};
use dispatch::{SharedWorkQueueReceiver, SharedWorkQueueSender};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

type CacheMissQueue = (
    SharedWorkQueueSender<QueryRowGroupMetadata>,
    SharedWorkQueueReceiver<QueryRowGroupMetadata>,
);

/// `ReadsReceiver` is where the fetcher takes what it is to read: a table
/// scan's read injector, or the queue a late materialization or a
/// compaction sends row groups to as the dataflow runs. It hands out what
/// the fetcher's input channel does: a table scan's claims, which the
/// fetcher builds the metadata of as it takes them, or the metadata whoever
/// sent a row group built (see [`FetcherInput`]).
pub struct RowGroupFetcher<ReadsReceiver> {
    /// The medium the table is read from, whose read-ahead budget the
    /// fetcher's reads count against.
    read_medium: ReadMedium,
    /// Whether the reads are asked for ahead of the worker's CPU work. A
    /// Top-N scan asks for them on the CPU turn.
    reads_ahead_of_cpu_work: bool,
    /// Created on the first direct read so idle workers reserve no ring buffers.
    read_allocator: Option<SlabAllocator>,
    /// Where the fetcher takes what it is to read: a table scan's read
    /// injector, which hands out what the scan expected to need a read, or
    /// the queue a late materialization or a compaction sends row groups to.
    reads_receiver: ReadsReceiver,
    populate_cache: bool,
    /// The row-group cache misses: the row groups expected to be in memory
    /// that need a read after all, shared by the workers' fetchers. `None`
    /// for a compaction, which takes expected reads alone.
    row_group_cache_misses: Option<CacheMissQueue>,
    /// What the deleted positions of a table scan's data files are read
    /// with, and the reads of them this fetcher has asked for or has still
    /// to ask for; `None` for a scan none of whose data files has any still
    /// to be read, for a late materialization, whose rows already passed a
    /// scan, and for a compaction.
    delete_reads: Option<DeleteReadState>,
    /// The reads of row groups on their way, each with what it counts
    /// against the worker's read-ahead budget.
    row_group_reads_in_flight: HashMap<ReadRequestId, (RowGroupRequest, ReadAheadCharge)>,
    /// Shared across workers of one ordered scan. Other scans send in completion order.
    release_order: Option<Arc<ReleaseOrder>>,
    /// Completed reads, still compressed and charged to the read-ahead budget.
    fetched_row_groups: VecDeque<RowGroupBuffer>,
    /// What this fetcher reports each row group it reads or finds in memory
    /// through. It sends nothing for a query without live stats.
    custom_stat_sender: dispatch::CustomStatSender,
}

impl<R> RowGroupFetcher<R> {
    #[allow(clippy::too_many_arguments)] // one call per worker's fetcher; each piece is needed
    pub(super) fn new(
        read_medium: ReadMedium,
        reads_ahead_of_cpu_work: bool,
        reads_receiver: R,
        populate_cache: bool,
        row_group_cache_misses: Option<CacheMissQueue>,
        release_order: Option<Arc<ReleaseOrder>>,
        delete_reads: Option<DeleteReadState>,
        custom_stat_sender: dispatch::CustomStatSender,
    ) -> Self {
        Self {
            read_medium,
            reads_ahead_of_cpu_work,
            read_allocator: None,
            reads_receiver,
            populate_cache,
            row_group_cache_misses,
            delete_reads,
            row_group_reads_in_flight: HashMap::new(),
            release_order,
            fetched_row_groups: VecDeque::new(),
            custom_stat_sender,
        }
    }

    fn next_ready_read(&mut self) -> Option<RowGroupBuffer> {
        let Some(order) = &self.release_order else {
            return self.fetched_row_groups.pop_front();
        };
        let limit = order.release_limit();
        let index = self
            .fetched_row_groups
            .iter()
            .position(|buffer| buffer.metadata.request_number < limit)?;
        self.fetched_row_groups.remove(index)
    }

    /// Ask for the next read. The delete files of a claimed data file that
    /// wait for a turn with a read left come first, whatever room the
    /// read-ahead budget has. Anything else is asked for while the budget
    /// has room, in the order of
    /// [`take_next_to_read`](Self::take_next_to_read).
    fn issue_next_read<I>(&mut self, io: &mut OperatorIO) -> dispatch::UnaryResult<WorkStatus>
    where
        I: Into<FetcherInput>,
        R: Receiver<I>,
    {
        if let Some(delete_reads) = &mut self.delete_reads
            && delete_reads.has_queued_delete_files()
        {
            return delete_reads.read_queued_delete_files(io);
        }
        if !io.has_read_ahead_room(self.read_medium) {
            return Ok(WorkStatus::Pending);
        }
        match self.take_next_to_read() {
            None => return Ok(WorkStatus::Pending),
            Some(FetcherInput::RowGroup(row_group)) => self.read_row_group(row_group, io)?,
            Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) => {
                let delete_reads = self.delete_reads.as_mut();
                let delete_reads = delete_reads
                    .expect("a data file awaiting deletes reaches a fetcher that reads deletes");
                delete_reads.read_deletes_of_data_file(
                    data_file_awaiting_deletes,
                    self.read_medium,
                    io,
                )?;
            }
        }
        Ok(WorkStatus::Ran)
    }

    /// Take what the next read is asked for, from the first of these that
    /// has something:
    ///
    /// - 2a, the row-group cache misses: a row group expected to be in
    ///   memory that needs a read after all;
    /// - 2b, the deleted-rows cache misses: a data file whose deleted rows
    ///   were expected in the cache of deleted rows and were not all there;
    /// - 3, the expected reads: what the receiver's `try_recv` hands out,
    ///   then what its `steal` does. For a table scan that is this worker's
    ///   node's queues, then every node's. What the receiver hands out has
    ///   its metadata built here.
    fn take_next_to_read<I>(&self) -> Option<FetcherInput>
    where
        I: Into<FetcherInput>,
        R: Receiver<I>,
    {
        if let Some((_, receiver)) = &self.row_group_cache_misses
            && let Some(row_group) = receiver.try_recv()
        {
            return Some(FetcherInput::RowGroup(row_group));
        }
        if let Some(delete_reads) = &self.delete_reads
            && let Some(data_file_awaiting_deletes) =
                delete_reads.delete_queues.take_deleted_rows_cache_miss()
        {
            return Some(FetcherInput::DataFileAwaitingDeletes(
                data_file_awaiting_deletes,
            ));
        }
        let reads_receiver = &self.reads_receiver;
        let claimed = reads_receiver
            .try_recv()
            .or_else(|| reads_receiver.steal())?;
        Some(claimed.into())
    }

    /// Ask for the projected column chunks of `row_group` the decompressed
    /// cache does not hold.
    fn read_row_group(
        &mut self,
        row_group: QueryRowGroupMetadata,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let projected_bytes = row_group.compute_projected_bytes();
        let read_ahead_charge = io.charge_read_ahead(self.read_medium, projected_bytes);
        let request = RowGroupRequest::from(row_group);
        if request.reads_nothing() {
            self.custom_stat_sender.report(ROW_GROUP_FROM_MEMORY, || {
                request
                    .metadata
                    .row_group_metadata
                    .describe_for_live_stats()
            });
            // In memory after all. It still waits its turn behind the row
            // groups that were expected to be.
            self.fetched_row_groups
                .push_back(request.into_row_group_buffer(None, Some(read_ahead_charge)));
        } else {
            self.custom_stat_sender.report(ROW_GROUP_READ, || {
                let mut row_group = request
                    .metadata
                    .row_group_metadata
                    .describe_for_live_stats();
                let bytes: usize = request.file_ranges().map(|range| range.len).sum();
                row_group["bytes"] = bytes.into();
                row_group
            });
            let open_data_file = request.open_file().clone();
            let compressed_cache = &memory_ctx().page_caches().compressed;
            let id = if self.populate_cache {
                io.read(compressed_cache, open_data_file, request.file_ranges())?
            } else {
                let allocator = self
                    .read_allocator
                    .get_or_insert_with(|| SlabAllocator::new(false));
                io.read_direct_ranges(
                    open_data_file,
                    request.file_ranges(),
                    allocator,
                    compressed_cache,
                )?
            };
            self.row_group_reads_in_flight
                .insert(id, (request, read_ahead_charge));
        }
        Ok(())
    }
}

impl<I, R> Unary<I, RowGroupBuffer> for RowGroupFetcher<R>
where
    I: Into<FetcherInput>,
    R: Receiver<I>,
{
    /// Take a row group expected to be in memory, whose metadata is built
    /// here when `claimed` comes without. One that is in memory builds its
    /// buffer straight away and counts against no budget. One that needs a
    /// read is pushed to the row-group cache misses, to be asked for once
    /// no in-memory row group is left.
    ///
    /// A data file awaiting deletes arrives in place of a row group when the
    /// cache of deleted rows seemed to keep its deleted rows. Nothing is
    /// sent on for it here. When the cache keeps the rows whole the data
    /// file's row groups are queued with them (see
    /// [`ScanDeleteQueues::queue_row_groups_with_pinned_deletes`](super::ScanDeleteQueues::queue_row_groups_with_pinned_deletes)),
    /// and arrive next, each as a row group. When it does not, the data
    /// file goes to the deleted-rows cache misses, for a fetcher to read its
    /// deleted positions.
    fn consume(
        &mut self,
        claimed: I,
        sender: &mut dyn Sender<RowGroupBuffer>,
        _io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let row_group = match claimed.into() {
            FetcherInput::RowGroup(row_group) => row_group,
            FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes) => {
                let delete_reads = self.delete_reads.as_ref();
                let delete_reads = delete_reads
                    .expect("a data file awaiting deletes reaches a fetcher that reads deletes");
                let delete_queues = &delete_reads.delete_queues;
                match delete_queues.find_cached_deleted_rows(&data_file_awaiting_deletes) {
                    Some(deleted_rows) => delete_queues.queue_row_groups_with_pinned_deletes(
                        data_file_awaiting_deletes,
                        &deleted_rows,
                    ),
                    None => delete_queues.queue_deleted_rows_cache_miss(data_file_awaiting_deletes),
                }
                return Ok(());
            }
        };
        let (misses, _) = self.row_group_cache_misses.as_mut().ok_or_else(|| {
            crate::op_err(std::io::Error::other("direct read received a cache probe"))
        })?;
        let request = RowGroupRequest::from(row_group);
        if request.reads_nothing() {
            self.custom_stat_sender.report(ROW_GROUP_FROM_MEMORY, || {
                request
                    .metadata
                    .row_group_metadata
                    .describe_for_live_stats()
            });
            sender.send(request.into_row_group_buffer(None, None))?;
            return Ok(());
        }
        misses.send(request.into_metadata())?;
        Ok(())
    }

    fn saturates_available_io(&self) -> bool {
        true
    }

    /// Ask for the next read ahead of the worker's CPU work, unless this is a
    /// scan that asks only on the CPU turn.
    fn saturate_available_io(
        &mut self,
        _sender: &mut dyn Sender<RowGroupBuffer>,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<WorkStatus> {
        if !self.reads_ahead_of_cpu_work {
            return Ok(WorkStatus::Pending);
        }
        self.issue_next_read(io)
    }

    /// Keep what has come back until the worker's CPU turn reaches the
    /// fetcher with no in-memory row group claimed (see [`run`](Self::run)).
    fn process_read_response(
        &mut self,
        _sender: &mut dyn Sender<RowGroupBuffer>,
        _io: &mut OperatorIO,
        response: ReadResponse,
    ) -> dispatch::UnaryResult<()> {
        match self.row_group_reads_in_flight.remove(&response.id()) {
            Some((request, read_ahead_charge)) => {
                let buffer = request.into_row_group_buffer(Some(response), Some(read_ahead_charge));
                self.fetched_row_groups.push_back(buffer);
            }
            // A read that is not a row group's is a read of deletes.
            None => {
                let delete_reads = self.delete_reads.as_mut();
                let delete_reads = delete_reads.expect("response for an unknown read");
                delete_reads.queue_delete_read_response(response);
            }
        }
        Ok(())
    }

    /// The worker's CPU turn with no in-memory row group of its node
    /// claimed. Hand on a read of deleted positions that has come back.
    /// Otherwise ask for the next read while the budget has room and, in
    /// the same turn, send on a row group whose read is back.
    fn run(
        &mut self,
        sender: &mut dyn Sender<RowGroupBuffer>,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<WorkStatus> {
        if let Some(delete_reads) = &mut self.delete_reads
            && delete_reads.try_hand_on_fetched_positions()?
        {
            return Ok(WorkStatus::Ran);
        }
        let read_status = self.issue_next_read(io)?;
        match self.next_ready_read() {
            Some(row_group_buffer) => {
                let request_number = row_group_buffer.metadata.request_number;
                sender.send(row_group_buffer)?;
                if let Some(order) = &self.release_order {
                    order.sent(request_number);
                }
                Ok(WorkStatus::Ran)
            }
            None => Ok(read_status),
        }
    }

    fn finish(&mut self, _sender: &mut dyn Sender<RowGroupBuffer>) -> dispatch::UnaryResult<bool> {
        let delete_reads = self.delete_reads.as_ref();
        Ok(self.row_group_reads_in_flight.is_empty()
            && self.fetched_row_groups.is_empty()
            && delete_reads.is_none_or(|delete_reads| !delete_reads.has_unfinished_reads()))
    }

    /// The row groups still to be asked for or sent on keep the fetcher from
    /// finishing. The row groups in the shared queues do so on every worker:
    /// any of them may be the one to take the next. So does a row group that
    /// still waits for its data file's deleted rows, whichever workers are
    /// reading, handing on and decoding the positions, and a delete file
    /// this fetcher has still to ask for.
    fn has_pending_work(&self) -> bool {
        !self.fetched_row_groups.is_empty()
            || !self.reads_receiver.is_empty()
            || self
                .row_group_cache_misses
                .as_ref()
                .is_some_and(|(_, receiver)| !receiver.is_empty())
            || self
                .delete_reads
                .as_ref()
                .is_some_and(DeleteReadState::has_pending_work)
    }
}
