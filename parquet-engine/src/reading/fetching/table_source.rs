//! Shared work queues for a table scan.
//!
//! [`create_scan_source`] sets up two
//! [sources of planned work](claim_queues::SourceQueues). The scan queues
//! row groups individually unless they need their data file's deleted
//! positions. Those row groups form one item with the file.
//!
//! - [`InMemoryInjector`] supplies work expected in memory. A single page
//!   in the decompressed cache qualifies a row group, even if the scan
//!   skips that column. A data file awaiting deletes needs at least one
//!   such row group. The cache of deleted rows must also seem to keep its
//!   deleted rows whole.
//! - [`ReadInjector`] supplies the rest of the plan as expected reads.
//!
//! Dispatch calls `try_recv` on the in-memory injector during CPU work
//! and `steal` when idle. The [fetcher](super::fetcher) checks the caches.
//! Misses form a third source of work, split between two shared queues.
//!
//! The fetcher first requests any remaining delete files for a data file
//! it already claimed. With room for read-ahead, it then looks for new
//! work in this order.
//!
//! 1. Row groups missing projected pages, from the fetchers' miss queue.
//! 2. Data files whose deleted rows the cache of deleted rows does not keep
//!    whole, from [`ScanDeleteQueues`].
//! 3. Expected reads from the read injector (`try_recv` then `steal`).
//!
//! Top-N defers only expected reads while any node has in-memory work queued.
//!
//! When a worker claims a data file, the scan filters its row groups.
//! If none survive, the scan skips the delete read. The fetcher can reuse
//! deleted rows the cache keeps whole. Otherwise it reads the blob, or the
//! delete files whose rows the cache does not keep, and hands the bytes on
//! to [`crate::reading::deleted_positions`].
//!
//! Once the data file's deleted rows are at hand, the scan queues each
//! surviving row group on its own node. It checks for cached pages again
//! to choose the source. Both injectors prefer these row groups to planned
//! items. A row group pins the data file's bitmap only if it contains
//! deleted rows.
//!
//! Row groups are assigned to nodes by a stable hash of their identity (file +
//! index within the file), so the *same* row group lands on the *same* node
//! query after query. Everything a claim produces (the read into the
//! compressed cache, decompression, decode) happens on the claiming worker,
//! so sticky assignment keeps a row group's cached bytes on one node and its
//! next scan node-local. A worker whose node's queue runs dry claims from
//! other nodes' queues rather than idle (the stolen row group is still read
//! and decoded entirely on the claiming node; only its cached bytes end up
//! remote for a later query).
//!
//! [`ScanDeleteQueues`]: scan_queues::ScanDeleteQueues

mod claim_queues;
pub(super) mod claims;
pub(super) mod scan_queues;
mod speculation;

use crate::types::metadata::RowGroupMetadata;
use crate::types::projection::Projection;
use crate::types::table::ParquetTable;
use arrow_array::{ArrayRef, Scalar};
use claims::ScanClaim;
use dispatch::{Receiver, RootChannelFactory};
use scan_queues::{
    FillScanQueues, LazyScanQueues, ScanDeleteQueuesFactory, ScanQueues, fill_scan_queues,
};
use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{RowGroupFilter, ScanOrder};

/// The NUMA node a row group is assigned to, by a hash of its stable identity
/// (its file and its index within that file). Deterministic across queries so
/// assignment is sticky for as long as the file stays open, and uniform enough
/// to split any table's row groups evenly across nodes.
fn affinity_node(row_group: &RowGroupMetadata, node_count: usize) -> usize {
    let mut hasher = DefaultHasher::new();
    row_group.open_file.hash(&mut hasher);
    row_group.file_row_group_idx.hash(&mut hasher);
    (hasher.finish() % node_count as u64) as usize
}

use crate::types::table::scalar_lt;

/// Steal order for the row groups of `table` under a Top-N's [`ScanOrder`]:
/// indices sorted so the most-promising row group (smallest `min` ascending,
/// largest `max` descending) is handed out first, making the dynamic boundary
/// tighten before the bulk of the data is touched. Row groups lacking the stat
/// can't be pruned (missing stats are never eliminated), so they must be read
/// regardless — they go last. Reordering is purely an optimization: any order is
/// correct (the Top-N re-sorts), this just minimizes how much gets read.
fn steal_order(table: &ParquetTable, order: &ScanOrder) -> Vec<usize> {
    let n = table.row_groups.len();
    let mut keyed: Vec<(usize, Scalar<ArrayRef>)> = Vec::with_capacity(n);
    let mut unkeyed: Vec<usize> = Vec::new();
    for idx in 0..n {
        let stat = table.row_groups[idx]
            .column_statistics(order.column_idx)
            .and_then(|s| if order.descending { s.max() } else { s.min() });
        match stat {
            Some(scalar) => keyed.push((idx, scalar)),
            None => unkeyed.push(idx),
        }
    }
    keyed.sort_by(|(_, a), (_, b)| {
        // Smallest `min` first when ascending; largest `max` first when
        // descending (reverse the ascending comparison).
        let ord = if scalar_lt(a, b) {
            CmpOrdering::Less
        } else if scalar_lt(b, a) {
            CmpOrdering::Greater
        } else {
            CmpOrdering::Equal
        };
        if order.descending { ord.reverse() } else { ord }
    });
    let mut result: Vec<usize> = keyed.into_iter().map(|(idx, _)| idx).collect();
    result.extend(unkeyed);
    result
}

/// Order a plain scan's row groups for handout, by two keys:
///
/// 1. Most decompressed-cache-resident pages first, so the scan consumes them
///    before its own churn can evict them - without this, a repeated scan asks
///    for each row group exactly when its cached pages are the oldest thing in
///    the ring, and hits nothing.
/// 2. Ties (a fully cold table in particular, where every count is zero) break
///    to the largest projected compressed size. A row group's whole decode is
///    pinned to the worker that claims it, so a scan's wall time is the
///    makespan of placing unequal-cost row groups onto workers; handing out the
///    biggest first is the classic longest-processing-time rule - the
///    expensive row groups start immediately and the small ones fill the gaps
///    behind them. With any other order, a large row group claimed behind
///    another job sets a whole query's critical path (worst when the row-group
///    count is close to the worker count, where one unlucky claim adds an
///    entire extra job to the tail). Cache-resident row groups jumping the LPT
///    queue can't set that critical path: their decode skips the expensive
///    decompression, so they are the cheap tail-filler jobs anyway.
pub(crate) fn plain_scan_order(table: &ParquetTable, projection: &Projection) -> Vec<usize> {
    let mut order: Vec<usize> = (0..table.row_groups.len()).collect();
    let projected_size = |idx: usize| -> i64 {
        let row_group = &table.row_groups[idx];
        projection
            .indices()
            .iter()
            .map(|&col| row_group.columns[col].total_compressed_size)
            .sum()
    };
    // The cache counters move concurrently (other queries insert and evict
    // pages mid-sort), so each must be read exactly once - a per-comparison
    // re-read hands the sort an inconsistent ordering. sort_by_cached_key
    // guarantees the single read.
    order.sort_by_cached_key(|&idx| {
        Reverse((
            table.row_groups[idx]
                .live_decompressed_pages
                .load(Ordering::Relaxed),
            projected_size(idx),
        ))
    });
    order
}

/// Factory of each worker's [`InMemoryInjector`] over what a scan expects
/// to be in memory (see [`create_scan_source`]).
#[derive(Clone)]
pub struct InMemoryInjectorFactory {
    queues: Arc<LazyScanQueues>,
}

/// Factory of each worker's [`ReadInjector`] over what a scan expects to
/// need a read (see [`create_scan_source`]).
#[derive(Clone)]
pub struct ReadInjectorFactory {
    queues: Arc<LazyScanQueues>,
}

/// The source of a table scan's work (see [`create_scan_source`]): the
/// factories of each worker's handles onto the scan's one set of queues.
pub struct ScanSource {
    /// What is expected to be in memory: the input of each worker's fetcher.
    pub in_memory_injector: InMemoryInjectorFactory,
    /// What is expected to need a read: what each worker's fetcher takes
    /// when it asks for a read.
    pub read_injector: ReadInjectorFactory,
    /// What reading deleted positions needs of the queues.
    pub delete_queues: ScanDeleteQueuesFactory,
    /// The row groups a Top-N scan has claimed and not yet cut into decode
    /// ranges, which its claims are throttled against (see
    /// [`SpeculationGate`]). `None` for any other scan.
    ///
    /// [`SpeculationGate`]: speculation::SpeculationGate
    pub outstanding_row_groups: Option<Arc<AtomicUsize>>,
}

/// What a scan of `table` claims, as the factories of three handles on the
/// same queues (see [`ScanSource`]): what is expected to be in memory, what
/// is expected to need a read, and what reading deleted positions needs of
/// the queues. The queues are filled once, by the first worker to build a
/// handle, and no other worker waits for that (see [`LazyScanQueues`]).
///
/// Each row group that waits for no deleted position has its index pushed
/// into its affinity node's planned queue of one of the two sources
/// (`node_count` queues of each): expected to be in memory when the
/// decompressed cache holds pages of it, expected to need a read otherwise.
/// The sources share the filter and the Top-N throttle, so a scan is pruned
/// and throttled as one. When `filter` is set, each row group is offered to it on
/// claim and skipped if it returns `false`. When `scan_order` is set (a Top-N
/// boundary on one key), row groups are pushed in that key's order so the
/// most-promising are claimed first and the boundary prunes the rest;
/// otherwise decompressed-cache-covered row groups go first, largest-first
/// within a tie (see [`plain_scan_order`]).
///
/// The row groups of a file with deleted positions still to be read wait
/// together, as one item of a planned queue, where the first of them stands
/// in the scan's order:
///
/// - In what is expected to be in memory, when the decompressed cache holds
///   pages of one of them and the cache of deleted rows of the pool the scan
///   runs on seems to keep the file's deleted rows whole (see
///   [`DeletedRowsKey::peek_is_cached_whole`]), which is asked once for such a
///   file, pins nothing and leaves the order the caches evict in as it was.
///   The fetcher of the worker that claims the file asks the cache for the
///   rows (see [`ScanQueues::find_cached_deleted_rows`]), and queues the
///   file's row groups with them.
/// - In the expected reads otherwise. Whoever claims the file reads the
///   positions.
///
/// Either claim offers the file's row groups to the filter first, and asks
/// for the deleted rows of no file it is left with no row group of.
///
/// A scan that emits no column and is not asked which rows it emits waits
/// for the deleted positions of no file whose live rows are counted:
/// `counted_live_rows` holds, by row group index, how many rows such a row
/// group emits, and the row group is queued as one that waits for nothing.
/// Any other scan passes none.
///
/// A Top-N scan also gets the count its claims are throttled against: the
/// row groups it has claimed and not yet cut into decode ranges (see
/// [`SpeculationGate`]).
///
/// [`DeletedRowsKey::peek_is_cached_whole`]:
///     crate::reading::deleted_positions::DeletedRowsKey::peek_is_cached_whole
/// [`SpeculationGate`]: speculation::SpeculationGate
pub fn create_scan_source(
    table: &Arc<ParquetTable>,
    projection: Projection,
    filter: Option<RowGroupFilter>,
    scan_order: Option<ScanOrder>,
    node_count: usize,
    counted_live_rows: &[Option<usize>],
) -> ScanSource {
    let table = table.clone();
    let counted_live_rows = counted_live_rows.to_vec();
    let outstanding_row_groups = scan_order.is_some().then(|| Arc::new(AtomicUsize::new(0)));
    let outstanding_of_gate = outstanding_row_groups.clone();
    let fill: FillScanQueues = Box::new(move || {
        fill_scan_queues(
            &table,
            projection,
            filter,
            scan_order,
            outstanding_of_gate,
            node_count,
            counted_live_rows,
        )
    });
    let queues = Arc::new(LazyScanQueues {
        fill: Mutex::new(Some(fill)),
        filled: OnceLock::new(),
    });
    ScanSource {
        in_memory_injector: InMemoryInjectorFactory {
            queues: queues.clone(),
        },
        read_injector: ReadInjectorFactory {
            queues: queues.clone(),
        },
        delete_queues: ScanDeleteQueuesFactory { queues },
        outstanding_row_groups,
    }
}

impl RootChannelFactory<ScanClaim> for InMemoryInjectorFactory {
    type Receiver = InMemoryInjector;

    /// Runs on the worker thread, so the receiver can snapshot which node's
    /// queue is local to it, and the scan's queues are filled by the first
    /// worker to build a handle on them. `context` is the fetcher's, which
    /// the receiver feeds and reports as.
    fn build(self, context: &dispatch::OperatorBuildContext) -> Self::Receiver {
        self.queues.try_fill_once();
        InMemoryInjector {
            numa_node_idx: dispatch::worker::current_node(),
            queues: self.queues,
            custom_stat_sender: context.create_custom_stat_sender(),
        }
    }
}

impl RootChannelFactory<ScanClaim> for ReadInjectorFactory {
    type Receiver = ReadInjector;

    /// Runs on the worker thread, so the receiver can snapshot which node's
    /// queues are local to it, and the scan's queues are filled by the first
    /// worker to build a handle on them. `context` is the fetcher's, which
    /// the receiver feeds and reports as.
    fn build(self, context: &dispatch::OperatorBuildContext) -> Self::Receiver {
        self.queues.try_fill_once();
        ReadInjector {
            numa_node_idx: dispatch::worker::current_node(),
            queues: self.queues,
            custom_stat_sender: context.create_custom_stat_sender(),
        }
    }
}

/// A [`Receiver`] that claims what a scan expects to be in memory: a row
/// group, or a file whose deleted rows seemed cached. It claims from its own
/// node's queues on the hot path, from other nodes' queues only when its
/// own run dry (see [`SourceQueues`]).
///
/// [`SourceQueues`]: claim_queues::SourceQueues
pub struct InMemoryInjector {
    queues: Arc<LazyScanQueues>,
    /// Index of this worker's node's queue.
    numa_node_idx: usize,
    /// What each row group the scan's filter eliminates is reported through:
    /// the sender of the fetcher this injector feeds. It sends nothing for a
    /// query without live stats.
    custom_stat_sender: dispatch::CustomStatSender,
}

impl Receiver<ScanClaim> for InMemoryInjector {
    /// Queues still to be filled are not empty: the scan's row groups are
    /// on their way into them.
    fn is_empty(&self) -> bool {
        let queues = self.queues.get();
        queues.is_some_and(|queues| queues.are_in_memory_queues_empty())
    }

    /// Pull eagerly from this node's own queue. The injector is the *only*
    /// source of row groups, so it must be reachable from `run_cpu_work` (which
    /// calls `try_recv`), otherwise row groups are claimed only in the worker's
    /// idle branch, one at a time. A pruned row group also returns `None`:
    /// the next call takes the queue's next.
    ///
    /// A file whose deleted rows the cache of deleted rows seemed to keep is
    /// claimed here as any file is: the cache is asked nothing until a
    /// fetcher takes the claim.
    fn try_recv(&self) -> Option<ScanClaim> {
        let queues = self.queues.get()?;
        queues.claim_from_own_node(
            &queues.expected_in_memory,
            self.numa_node_idx,
            &self.custom_stat_sender,
        )
    }

    /// Pull on the idle path: drain this node's queue first, then fall back
    /// to other nodes' queues so a node that finished its share keeps its
    /// CPUs busy instead of waiting out the tail.
    ///
    /// A steal that hands nothing back may have taken a node's last
    /// in-memory row group off its queue, pruned. A read of deleted
    /// positions that was held for that row group can then be handed on,
    /// by a fetcher whose turn is over: it found the read held, and a
    /// pruned claim wakes nobody. So a worker that steals nothing and has
    /// such a read to hand on wakes itself for one more turn, which hands
    /// it on. A read that is still held asks for no turn: the worker that
    /// takes the row group it is held for comes to it.
    fn steal(&self) -> Option<ScanClaim> {
        let queues = self.queues.get()?;
        let claimed = queues.claim_from_every_node(
            &queues.expected_in_memory,
            self.numa_node_idx,
            &self.custom_stat_sender,
        );
        if claimed.is_none() && queues.can_hand_on_fetched_positions(self.numa_node_idx) {
            let this_worker = dispatch::worker::WORKER_IDX.get();
            dispatch::waker::waker_set().notify_worker(this_worker);
        }
        claimed
    }
}

/// A [`Receiver`] that claims what a scan expects to need a read: a row
/// group, or a file whose deleted positions are still to be read. The row
/// groups whose file's deleted rows came to hand since the scan started go
/// first, then the rest in the scan's order (see [`SourceQueues`]).
///
/// [`SourceQueues`]: claim_queues::SourceQueues
pub struct ReadInjector {
    queues: Arc<LazyScanQueues>,
    /// Index of this worker's node's queues.
    numa_node_idx: usize,
    /// What each row group the scan's filter eliminates is reported through:
    /// the sender of the fetcher this injector feeds. It sends nothing for a
    /// query without live stats.
    custom_stat_sender: dispatch::CustomStatSender,
}

impl ReadInjector {
    /// Whether a Top-N scan still has something expected to be in memory to
    /// claim, at any node: no expected read is claimed until then. What is
    /// in memory is the cheap way to tighten the boundary, and a row group
    /// claimed before it has tightened is read for nothing.
    fn must_wait_for_in_memory_work(queues: &ScanQueues) -> bool {
        queues.is_top_n_throttled() && !queues.are_in_memory_queues_empty()
    }
}

impl Receiver<ScanClaim> for ReadInjector {
    /// Queues still to be filled are not empty: what the scan has to ask
    /// reads for is on its way into them.
    fn is_empty(&self) -> bool {
        self.queues.get().is_some_and(|queues| {
            queues.expected_reads.is_pinned_deletes_queue_empty()
                && queues.expected_reads.is_planned_empty()
        })
    }

    /// Claim from this node's own queues. A read must be reachable from the
    /// worker's hot path, otherwise a high-latency remote scan never builds
    /// read-ahead (in-flight reads peak at 1 per worker).
    fn try_recv(&self) -> Option<ScanClaim> {
        let queues = self.queues.get()?;
        if Self::must_wait_for_in_memory_work(queues) {
            return None;
        }
        queues.claim_from_own_node(
            &queues.expected_reads,
            self.numa_node_idx,
            &self.custom_stat_sender,
        )
    }

    /// Claim from the queues of every node, this node's first.
    fn steal(&self) -> Option<ScanClaim> {
        let queues = self.queues.get()?;
        if Self::must_wait_for_in_memory_work(queues) {
            return None;
        }
        queues.claim_from_every_node(
            &queues.expected_reads,
            self.numa_node_idx,
            &self.custom_stat_sender,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::claims::{DataFileAwaitingDeletes, FetcherInput};
    use super::scan_queues::ScanDeleteQueues;
    use super::scan_queues::tests::build_delete_queues_of_first_node;
    use super::speculation::SPECULATION_ALLOWANCE_FLOOR;
    use super::*;
    use crate::reading::deleted_positions::{DeletedRowsKey, FetchedPositions};
    use crate::test_utils::{build_unread_deletes, dummy_row_group, read_bitmap_of};
    use crate::types::columns::TableColumns;
    use crate::types::deletes::{DataFileDeletes, DeleteFile};
    use crate::types::deletion_bitmap::DeletionBitmap;
    use crate::types::deletion_bitmap_builder::DeletionBitmapBuilder;
    use crate::types::metadata::QueryRowGroupMetadata;
    use dispatch::memory::{RingCache, SlabAllocator, memory_ctx};

    fn table_of(count: usize) -> Arc<ParquetTable> {
        Arc::new(ParquetTable::new(
            (0..count).map(|_| dummy_row_group()).collect(),
        ))
    }

    #[test]
    fn cache_covered_row_groups_are_fed_first() {
        let table = table_of(3);
        table.row_groups[1]
            .live_decompressed_pages
            .store(5, Ordering::Relaxed);
        table.row_groups[2]
            .live_decompressed_pages
            .store(2, Ordering::Relaxed);

        let order = plain_scan_order(&table, &Projection::columns([]));

        assert_eq!(order, vec![1, 2, 0]);
    }

    #[test]
    fn equal_size_ties_keep_file_order() {
        let table = table_of(4);

        let order = plain_scan_order(&table, &Projection::columns([]));

        assert_eq!(order, vec![0, 1, 2, 3]);
    }

    fn sized_row_group(compressed_size: i64) -> Arc<RowGroupMetadata> {
        let dummy = dummy_row_group();
        Arc::new(RowGroupMetadata {
            open_file: dummy.open_file.clone(),
            schema: dummy.schema.clone(),
            columns: vec![crate::types::metadata::ColumnChunkMeta {
                codec: crate::thrift::general::CompressionCodec::SNAPPY,
                dictionary_page_offset: None,
                data_page_offset: 0,
                total_compressed_size: compressed_size,
                total_uncompressed_size: compressed_size,
                max_def_level: 0,
                physical_type: 0,
                fixed_len_byte_width: None,
                data_pages_all_dictionary: false,
                absent: false,
                pages: 0..0,
            }],
            statistics: Arc::default(),
            num_rows: 0,
            file_row_offset: 0,
            file_row_count: 0,
            deletes: None,
            file_row_group_idx: 0,
            page_locations: Arc::from([]),
            live_decompressed_pages: Arc::new(AtomicUsize::new(0)),
        })
    }

    #[test]
    fn a_cold_table_is_claimed_largest_first() {
        let table = Arc::new(ParquetTable::new(vec![
            sized_row_group(10),
            sized_row_group(30),
            sized_row_group(20),
        ]));

        let order = plain_scan_order(&table, &Projection::columns([0]));

        assert_eq!(order, vec![1, 2, 0]);
    }

    /// What one worker of a one-node pool claims of a scan of the first
    /// column of `table`, none of whose files awaits deletes: the row groups
    /// expected to be in memory, then those expected to need a read, each in
    /// the order it claims them.
    fn claim_row_groups(
        table: &Arc<ParquetTable>,
        filter: Option<RowGroupFilter>,
    ) -> [Vec<QueryRowGroupMetadata>; 2] {
        dispatch::memory::init_test_free_pool(0);
        let ScanSource {
            in_memory_injector: in_memory,
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(table, Projection::columns([0]), filter, None, 1, &[]);
        let _delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let in_memory = InMemoryInjector {
            queues: in_memory.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let expect_row_group = |next| match next {
            FetcherInput::RowGroup(row_group) => row_group,
            FetcherInput::DataFileAwaitingDeletes(_) => {
                panic!("no file of the table awaits deletes")
            }
        };
        let claimed_in_memory = std::iter::from_fn(|| take_fetcher_input(&in_memory));
        let claimed_reads = std::iter::from_fn(|| take_fetcher_input(&reads));
        [
            claimed_in_memory.map(expect_row_group).collect(),
            claimed_reads.map(expect_row_group).collect(),
        ]
    }

    /// What a fetcher takes of the next claim on `source`, the way it
    /// claims with nothing else to do: the claim with its metadata built.
    fn take_fetcher_input(source: &impl Receiver<ScanClaim>) -> Option<FetcherInput> {
        source.steal().map(FetcherInput::from)
    }

    #[test]
    fn row_groups_are_claimed_in_scan_order_each_as_the_tables_own() {
        let table = Arc::new(ParquetTable::new(vec![
            sized_row_group(10),
            sized_row_group(30),
            sized_row_group(20),
        ]));

        let [_, claimed] = claim_row_groups(&table, None);

        let claimed_indices: Vec<usize> =
            claimed.iter().map(|row_group| row_group.index()).collect();
        assert_eq!(claimed_indices, vec![1, 2, 0]);
        assert!(claimed.iter().all(|row_group| Arc::ptr_eq(
            &row_group.row_group_metadata,
            &table.row_groups[row_group.index()]
        )));
    }

    #[test]
    fn a_row_group_holding_cached_pages_is_claimed_from_the_in_memory_queues() {
        let table = Arc::new(ParquetTable::new(vec![
            sized_row_group(10),
            sized_row_group(30),
            sized_row_group(20),
        ]));
        table.row_groups[2]
            .live_decompressed_pages
            .store(1, Ordering::Relaxed);

        let claimed = claim_row_groups(&table, None);

        let claimed_indices: [Vec<usize>; 2] =
            claimed.map(|claimed| claimed.iter().map(|row_group| row_group.index()).collect());
        assert_eq!(claimed_indices, [vec![2], vec![1, 0]]);
    }

    #[test]
    fn a_row_group_the_filter_rejects_is_never_handed_out() {
        let table = Arc::new(ParquetTable::new(vec![
            sized_row_group(10),
            sized_row_group(30),
            sized_row_group(20),
        ]));
        let rejects_the_largest: RowGroupFilter =
            Arc::new(|row_group| row_group.columns[0].total_compressed_size != 30);

        let [_, claimed] = claim_row_groups(&table, Some(rejects_the_largest));

        let claimed_indices: Vec<usize> =
            claimed.iter().map(|row_group| row_group.index()).collect();
        assert_eq!(claimed_indices, vec![2, 0]);
    }

    /// A bitmap of no deleted position.
    fn build_empty_bitmap() -> DeletionBitmap {
        read_bitmap_of(&roaring::RoaringTreemap::new())
    }

    /// A table with a row group per entry of `deletes`, each a row group of
    /// the file whose deletes its entry is.
    fn table_with_deletes(deletes: &[Option<&Arc<DataFileDeletes>>]) -> Arc<ParquetTable> {
        let row_groups = deletes
            .iter()
            .enumerate()
            .map(|(index, deletes)| {
                Arc::new(RowGroupMetadata {
                    deletes: deletes.cloned(),
                    file_row_group_idx: index,
                    live_decompressed_pages: Arc::default(),
                    ..(*dummy_row_group()).clone()
                })
            })
            .collect();
        Arc::new(ParquetTable::new(row_groups))
    }

    /// The source of a scan of `table` as one worker of a one-node pool
    /// claims from it, its queues filled as the caches of the calling
    /// thread's pool stand.
    fn build_scan_source_with_current_caches(
        table: &Arc<ParquetTable>,
        scan_order: Option<ScanOrder>,
    ) -> (InMemoryInjector, ReadInjector, ScanDeleteQueues) {
        let ScanSource {
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(table, Projection::columns([]), None, scan_order, 1, &[]);
        let delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let in_memory = InMemoryInjector {
            queues: reads.queues.clone(),
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        (in_memory, reads, delete_queues)
    }

    /// The source of a scan of `table` as one worker of a one-node pool
    /// whose caches hold nothing claims from it.
    fn build_scan_source_with_fresh_caches(
        table: &Arc<ParquetTable>,
        filter: Option<RowGroupFilter>,
        scan_order: Option<ScanOrder>,
    ) -> (ReadInjector, ScanDeleteQueues) {
        dispatch::memory::init_test_free_pool(0);
        let ScanSource {
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(table, Projection::columns([]), filter, scan_order, 1, &[]);
        let delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        (reads, delete_queues)
    }

    /// The row groups `in_memory` hands a worker's fetcher until it has
    /// nothing left. A file it hands out has its row groups queued with its
    /// deleted rows where the cache keeps them whole, so those in memory
    /// follow as row groups, and is queued among the deleted-rows cache
    /// misses where it does not.
    fn drain_in_memory_row_groups(
        in_memory: &InMemoryInjector,
        delete_queues: &ScanDeleteQueues,
    ) -> Vec<QueryRowGroupMetadata> {
        let claimed = std::iter::from_fn(|| take_fetcher_input(in_memory));
        claimed
            .filter_map(|next| match next {
                FetcherInput::RowGroup(row_group) => Some(row_group),
                FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes) => {
                    match delete_queues.find_cached_deleted_rows(&data_file_awaiting_deletes) {
                        Some(deleted_rows) => delete_queues.queue_row_groups_with_pinned_deletes(
                            data_file_awaiting_deletes,
                            &deleted_rows,
                        ),
                        None => {
                            delete_queues.queue_deleted_rows_cache_miss(data_file_awaiting_deletes)
                        }
                    }
                    None
                }
            })
            .collect()
    }

    /// What `reads` hands out until it has nothing left, each row group by
    /// its index and each file by the indices of its row groups.
    fn drain_reads(reads: &ReadInjector) -> Vec<Vec<usize>> {
        std::iter::from_fn(|| take_fetcher_input(reads))
            .map(|next| match next {
                FetcherInput::RowGroup(row_group) => vec![row_group.index()],
                FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes) => {
                    data_file_awaiting_deletes
                        .row_groups()
                        .iter()
                        .map(QueryRowGroupMetadata::index)
                        .collect()
                }
            })
            .collect()
    }

    #[test]
    fn a_plain_scan_claims_a_file_awaiting_deletes_where_its_first_row_group_stands() {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[None, Some(&deletes), None, Some(&deletes)]);
        let (reads, _delete_queues) = build_scan_source_with_fresh_caches(&table, None, None);

        let claimed = drain_reads(&reads);

        assert_eq!(claimed, vec![vec![0], vec![1, 3], vec![2]]);
    }

    #[test]
    fn a_scan_in_a_keys_order_claims_a_file_awaiting_deletes_where_its_first_row_group_stands() {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[None, Some(&deletes), None, Some(&deletes)]);
        let order = ScanOrder {
            column_idx: 0,
            descending: false,
        };
        let (reads, _delete_queues) =
            build_scan_source_with_fresh_caches(&table, None, Some(order));

        let claimed = drain_reads(&reads);

        assert_eq!(claimed, vec![vec![0], vec![1, 3], vec![2]]);
    }

    #[test]
    fn the_row_groups_queued_with_pinned_deletes_are_claimed_before_the_reads_left() {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes), None]);
        let order = ScanOrder {
            column_idx: 0,
            descending: false,
        };
        let (reads, delete_queues) = build_scan_source_with_fresh_caches(&table, None, Some(order));
        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) =
            take_fetcher_input(&reads)
        else {
            panic!("the file stands first in the key's order");
        };

        delete_queues.queue_row_groups_with_pinned_deletes(
            data_file_awaiting_deletes,
            &Arc::new(build_empty_bitmap()),
        );
        let claimed = drain_reads(&reads);

        assert_eq!(claimed, vec![vec![0], vec![1], vec![2]]);
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn the_cached_row_groups_queued_with_pinned_deletes_are_claimed_before_those_that_waited_for_nothing()
     {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes), None]);
        for cached in [0, 2] {
            table.row_groups[cached]
                .live_decompressed_pages
                .store(1, Ordering::Relaxed);
        }
        let (reads, delete_queues) = build_scan_source_with_fresh_caches(&table, None, None);
        let in_memory = InMemoryInjector {
            queues: reads.queues.clone(),
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) =
            take_fetcher_input(&reads)
        else {
            panic!("the file stands first among the reads");
        };

        delete_queues.queue_row_groups_with_pinned_deletes(
            data_file_awaiting_deletes,
            &Arc::new(build_empty_bitmap()),
        );
        let claimed_in_memory: Vec<usize> = drain_in_memory_row_groups(&in_memory, &delete_queues)
            .iter()
            .map(QueryRowGroupMetadata::index)
            .collect();
        let claimed_reads = drain_reads(&reads);

        assert_eq!(claimed_in_memory, vec![0, 2]);
        assert_eq!(claimed_reads, vec![vec![1]]);
        assert!(Receiver::is_empty(&in_memory) && Receiver::is_empty(&reads));
    }

    #[test]
    fn a_row_groups_metadata_is_built_when_a_fetcher_takes_its_claim_and_not_before() {
        let table = table_of(1);
        let (reads, _delete_queues) = build_scan_source_with_fresh_caches(&table, None, None);
        let holders_before_the_claim = Arc::strong_count(&table.row_groups[0]);

        let claim = reads.steal().unwrap();
        let holders_of_a_claim = Arc::strong_count(&table.row_groups[0]);
        let _taken = FetcherInput::from(claim);
        let holders_once_taken = Arc::strong_count(&table.row_groups[0]);

        assert_eq!(holders_of_a_claim, holders_before_the_claim);
        assert_eq!(holders_once_taken, holders_before_the_claim + 1);
    }

    #[test]
    fn claiming_the_last_row_group_of_a_scan_wakes_the_pool() {
        let (reads, _delete_queues) = build_scan_source_with_fresh_caches(&table_of(2), None, None);
        let waker = dispatch::waker::worker_waker();
        let wakes_with_two_left = waker.wake_count();

        reads.steal().unwrap();
        let wakes_with_one_left = waker.wake_count();
        reads.steal().unwrap();
        let wakes_with_none_left = waker.wake_count();

        assert_eq!(wakes_with_one_left, wakes_with_two_left);
        assert_eq!(wakes_with_none_left, wakes_with_two_left + 1);
    }

    #[test]
    fn a_handle_on_queues_still_to_be_filled_claims_nothing_until_another_worker_fills_them() {
        dispatch::memory::init_test_free_pool(0);
        let table = table_of(2);
        let ScanSource {
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(&table, Projection::columns([]), None, None, 1, &[]);
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };

        let claimed_before = drain_reads(&reads);
        let was_empty_before = Receiver::is_empty(&reads);
        let delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let claimed_after = drain_reads(&reads);

        assert!(claimed_before.is_empty() && !was_empty_before);
        assert_eq!(claimed_after, vec![vec![0], vec![1]]);
        assert!(Receiver::is_empty(&reads) && !delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn a_file_whose_row_groups_are_all_pruned_is_never_handed_out() {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes), None]);
        let prune_files_with_deletes: RowGroupFilter =
            Arc::new(|row_group| row_group.deletes.is_none());
        let (reads, delete_queues) =
            build_scan_source_with_fresh_caches(&table, Some(prune_files_with_deletes), None);

        let claimed = drain_reads(&reads);

        assert_eq!(claimed, vec![vec![2]]);
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn a_claimed_file_holds_the_row_groups_the_filter_keeps_alone() {
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes), Some(&deletes)]);
        let prune_the_second: RowGroupFilter =
            Arc::new(|row_group| row_group.file_row_group_idx != 1);
        let (reads, _delete_queues) =
            build_scan_source_with_fresh_caches(&table, Some(prune_the_second), None);

        let claimed = take_fetcher_input(&reads);

        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) = claimed
        else {
            panic!("the file is all the scan has to claim");
        };
        let row_groups: Vec<usize> = data_file_awaiting_deletes
            .row_groups()
            .iter()
            .map(QueryRowGroupMetadata::index)
            .collect();
        assert_eq!(row_groups, vec![0, 2]);
        assert!(
            data_file_awaiting_deletes
                .row_groups()
                .iter()
                .all(|row_group| {
                    row_group.awaits_deleted_rows()
                        && Arc::ptr_eq(
                            &row_group.row_group_metadata,
                            &table.row_groups[row_group.index()],
                        )
                })
        );
    }

    #[test]
    fn a_row_group_whose_live_rows_are_counted_is_claimed_with_no_deleted_position_read() {
        dispatch::memory::init_test_free_pool(0);
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
        let ScanSource {
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(
            &table,
            Projection::columns([]),
            None,
            None,
            1,
            &[None, Some(3)],
        );
        let _delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };

        let claimed = [take_fetcher_input(&reads), take_fetcher_input(&reads)];

        let [
            Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)),
            Some(FetcherInput::RowGroup(counted)),
        ] = claimed
        else {
            panic!("the file that awaits deletes and the counted row group are claimed apart");
        };
        assert_eq!((counted.index(), counted.live_rows()), (1, 3));
        assert!(!counted.awaits_deleted_rows());
        assert_eq!(data_file_awaiting_deletes.row_groups().len(), 1);
        assert_eq!(data_file_awaiting_deletes.row_groups()[0].index(), 0);
    }

    /// A four-worker pool, for the scans whose workers build their handles
    /// on the scan's queues side by side.
    fn four_worker_dispatcher() -> &'static dispatch::DataFlowDispatcher {
        static DISPATCH: std::sync::OnceLock<dispatch::Dispatch> = std::sync::OnceLock::new();
        DISPATCH
            .get_or_init(|| dispatch::Dispatch::spin_up(4, 32, None))
            .dispatcher()
    }

    #[test]
    fn a_scan_fails_when_its_queues_cannot_be_filled() {
        let without_its_column_chunk = Arc::new(RowGroupMetadata {
            columns: Vec::new(),
            ..(*sized_row_group(1)).clone()
        });
        let table = Arc::new(ParquetTable::new(vec![
            without_its_column_chunk.clone(),
            without_its_column_chunk,
        ]));

        let scanned = crate::table_input(
            four_worker_dispatcher(),
            &table,
            Projection::columns([0]),
            false,
        )
        .collect();

        assert!(scanned.is_err());
    }

    /// The deletes of a file whose deleted positions are still to be read
    /// from the Parquet files named `names`.
    fn build_deletes_in_parquet_files(names: &[&str]) -> Arc<DataFileDeletes> {
        let files = names.iter().map(|name| DeleteFile {
            file: object_storage::DataFile::local((*name).into(), 8),
            columns: TableColumns::by_name(Vec::new()),
            collect: Arc::new(|_, _| Ok(())),
        });
        Arc::new(DataFileDeletes::DeleteFiles(files.collect()))
    }

    /// Keep no deleted row, in the cache of deleted rows of the calling
    /// thread's pool, as the rows the positions `deletes` stores
    /// delete from the file of the tables of [`table_with_deletes`].
    fn cache_deleted_rows(deletes: &DataFileDeletes) {
        let data_file = &dummy_row_group().open_file;
        let key = DeletedRowsKey::new(data_file, deletes);
        let mut allocator = SlabAllocator::new(true);
        let gathered = DeletionBitmapBuilder::new(64, &mut allocator);
        key.cache_deleted_rows(memory_ctx().deleted_rows_cache(), &gathered.encode());
    }

    /// Have a scan expect the row groups of `table` at `indices` in memory.
    fn mark_in_memory(table: &ParquetTable, indices: &[usize]) {
        for &index in indices {
            let pages = &table.row_groups[index].live_decompressed_pages;
            pages.store(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn a_file_waits_in_memory_only_with_a_row_group_in_memory_and_its_deleted_rows_kept() {
        dispatch::memory::init_test_free_pool(8);
        let cases = [(true, true), (true, false), (false, true), (false, false)];
        for (has_deleted_rows_cached, has_row_group_in_memory) in cases {
            let deletes = build_deletes_in_parquet_files(&["positions.parquet"]);
            let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
            if has_row_group_in_memory {
                mark_in_memory(&table, &[1]);
            }
            if has_deleted_rows_cached {
                cache_deleted_rows(&deletes);
            }

            let (in_memory, reads, _delete_queues) =
                build_scan_source_with_current_caches(&table, None);

            let waits_in_memory = !Receiver::is_empty(&in_memory);
            assert_eq!(
                waits_in_memory,
                has_deleted_rows_cached && has_row_group_in_memory
            );
            assert_eq!(Receiver::is_empty(&reads), waits_in_memory);
            memory_ctx().deleted_rows_cache().clear();
        }
    }

    #[test]
    fn a_file_in_memory_reaches_a_fetcher_as_its_row_groups_holding_the_deleted_rows_kept() {
        dispatch::memory::init_test_free_pool(8);
        let deletes = build_deletes_in_parquet_files(&["positions.parquet"]);
        let table = table_with_deletes(&[Some(&deletes), None, Some(&deletes), Some(&deletes)]);
        mark_in_memory(&table, &[0, 3]);
        cache_deleted_rows(&deletes);
        let (in_memory, reads, delete_queues) = build_scan_source_with_current_caches(&table, None);

        let claimed_in_memory = drain_in_memory_row_groups(&in_memory, &delete_queues);
        let claimed_reads: Vec<FetcherInput> =
            std::iter::from_fn(|| take_fetcher_input(&reads)).collect();

        let list_row_group = |row_group: &QueryRowGroupMetadata| {
            (row_group.index(), row_group.awaits_deleted_rows())
        };
        let in_memory: Vec<(usize, bool)> = claimed_in_memory.iter().map(list_row_group).collect();
        let reads: Vec<(usize, bool)> = claimed_reads
            .iter()
            .map(|next| match next {
                FetcherInput::RowGroup(row_group) => list_row_group(row_group),
                FetcherInput::DataFileAwaitingDeletes(_) => {
                    panic!("the file's deleted rows are kept")
                }
            })
            .collect();
        assert_eq!(in_memory, vec![(0, false), (3, false)]);
        assert_eq!(reads, vec![(2, false), (1, false)]);
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn a_file_whose_deleted_rows_are_kept_for_only_some_of_its_objects_waits_among_the_reads() {
        dispatch::memory::init_test_free_pool(8);
        let deletes_before = build_deletes_in_parquet_files(&["first.parquet"]);
        let deletes = build_deletes_in_parquet_files(&["first.parquet", "second.parquet"]);
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
        mark_in_memory(&table, &[0, 1]);
        cache_deleted_rows(&deletes_before);
        let (_, reads, _delete_queues) = build_scan_source_with_current_caches(&table, None);

        let claimed = take_fetcher_input(&reads);

        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) = claimed
        else {
            panic!("the file's second object is still to be read");
        };
        assert_eq!(data_file_awaiting_deletes.row_groups().len(), 2);
    }

    #[test]
    fn a_file_in_memory_whose_deleted_rows_the_cache_let_go_of_waits_whole_for_a_fetcher() {
        dispatch::memory::init_test_free_pool(8);
        let deletes = build_deletes_in_parquet_files(&["positions.parquet"]);
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
        mark_in_memory(&table, &[0]);
        cache_deleted_rows(&deletes);
        let (in_memory, reads, delete_queues) = build_scan_source_with_current_caches(&table, None);
        memory_ctx().deleted_rows_cache().clear();

        let claimed_before_the_read = drain_in_memory_row_groups(&in_memory, &delete_queues);
        let is_scan_drained = !delete_queues.has_row_groups_awaiting_deletes();
        let data_file_awaiting_deletes = delete_queues.take_deleted_rows_cache_miss().unwrap();
        let row_groups_left_to_the_fetcher = data_file_awaiting_deletes.row_groups().len();
        delete_queues.queue_row_groups_with_pinned_deletes(
            data_file_awaiting_deletes,
            &Arc::new(build_empty_bitmap()),
        );
        let claimed_once_queued = drain_in_memory_row_groups(&in_memory, &delete_queues);

        assert!(claimed_before_the_read.is_empty() && !is_scan_drained);
        assert_eq!(row_groups_left_to_the_fetcher, 2);
        assert_eq!(claimed_once_queued.len(), 1);
        assert_eq!(claimed_once_queued[0].index(), 0);
        assert_eq!(drain_reads(&reads), vec![vec![1]]);
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn a_file_in_memory_whose_row_groups_are_all_pruned_is_left_to_no_fetcher() {
        dispatch::memory::init_test_free_pool(8);
        let deletes = build_deletes_in_parquet_files(&["positions.parquet"]);
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
        mark_in_memory(&table, &[0]);
        cache_deleted_rows(&deletes);
        let prune_every_row_group: RowGroupFilter = Arc::new(|_| false);
        let ScanSource {
            in_memory_injector: in_memory,
            delete_queues,
            ..
        } = create_scan_source(
            &table,
            Projection::columns([]),
            Some(prune_every_row_group),
            None,
            1,
            &[],
        );
        let delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let in_memory = InMemoryInjector {
            queues: in_memory.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };

        let claimed = in_memory.steal();

        assert!(claimed.is_none());
        assert!(delete_queues.take_deleted_rows_cache_miss().is_none());
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
    }

    #[test]
    fn a_scan_in_a_keys_order_leaves_no_more_files_to_the_fetchers_than_its_allowance() {
        dispatch::memory::init_test_free_pool(8);
        let files_deletes: Vec<Arc<DataFileDeletes>> = (0..SPECULATION_ALLOWANCE_FLOOR + 2)
            .map(|_| build_deletes_in_parquet_files(&["positions.parquet"]))
            .collect();
        let deletes: Vec<Option<&Arc<DataFileDeletes>>> = files_deletes.iter().map(Some).collect();
        let table = table_with_deletes(&deletes);
        let every_row_group: Vec<usize> = (0..deletes.len()).collect();
        mark_in_memory(&table, &every_row_group);
        cache_deleted_rows(&files_deletes[0]);
        let order = ScanOrder {
            column_idx: 0,
            descending: false,
        };
        let (in_memory, _reads, delete_queues) =
            build_scan_source_with_current_caches(&table, Some(order));
        memory_ctx().deleted_rows_cache().clear();

        let claimed_in_memory = drain_in_memory_row_groups(&in_memory, &delete_queues);
        let left_to_the_fetchers: Vec<DataFileAwaitingDeletes> =
            std::iter::from_fn(|| delete_queues.take_deleted_rows_cache_miss()).collect();

        assert!(claimed_in_memory.is_empty());
        assert_eq!(left_to_the_fetchers.len(), SPECULATION_ALLOWANCE_FLOOR);
    }

    #[test]
    fn a_file_in_memory_claimed_and_dropped_is_left_to_no_fetcher_and_awaited_by_no_worker() {
        dispatch::memory::init_test_free_pool(8);
        let deletes = build_deletes_in_parquet_files(&["positions.parquet"]);
        let table = table_with_deletes(&[Some(&deletes), Some(&deletes)]);
        mark_in_memory(&table, &[0]);
        cache_deleted_rows(&deletes);
        let (in_memory, reads, delete_queues) = build_scan_source_with_current_caches(&table, None);
        // A claim that asked the cache for the file's deleted rows would
        // find none and leave the file to a fetcher.
        memory_ctx().deleted_rows_cache().clear();

        drop(in_memory.steal().unwrap());

        assert!(delete_queues.take_deleted_rows_cache_miss().is_none());
        assert!(!delete_queues.has_row_groups_awaiting_deletes());
        assert!(Receiver::is_empty(&in_memory) && Receiver::is_empty(&reads));
    }

    #[test]
    fn a_file_in_memory_claimed_and_dropped_gives_back_its_slot_of_a_top_n_scans_allowance() {
        dispatch::memory::init_test_free_pool(8);
        let files_deletes: Vec<Arc<DataFileDeletes>> = (0..SPECULATION_ALLOWANCE_FLOOR + 2)
            .map(|_| build_deletes_in_parquet_files(&["positions.parquet"]))
            .collect();
        let deletes: Vec<Option<&Arc<DataFileDeletes>>> = files_deletes.iter().map(Some).collect();
        let table = table_with_deletes(&deletes);
        let every_row_group: Vec<usize> = (0..deletes.len()).collect();
        mark_in_memory(&table, &every_row_group);
        cache_deleted_rows(&files_deletes[0]);
        let order = ScanOrder {
            column_idx: 0,
            descending: false,
        };
        let (in_memory, _reads, _delete_queues) =
            build_scan_source_with_current_caches(&table, Some(order));

        let claimed_and_dropped = std::iter::from_fn(|| in_memory.steal()).count();

        assert_eq!(claimed_and_dropped, SPECULATION_ALLOWANCE_FLOOR + 2);
    }

    #[test]
    fn a_scan_in_a_keys_order_claims_no_more_files_awaiting_deletes_than_its_allowance() {
        let files_deletes: Vec<Arc<DataFileDeletes>> = (0..SPECULATION_ALLOWANCE_FLOOR + 2)
            .map(|_| build_unread_deletes())
            .collect();
        let deletes: Vec<Option<&Arc<DataFileDeletes>>> = files_deletes.iter().map(Some).collect();
        let table = table_with_deletes(&deletes);
        let order = ScanOrder {
            column_idx: 0,
            descending: false,
        };
        let (reads, delete_queues) = build_scan_source_with_fresh_caches(&table, None, Some(order));

        let mut claimed: Vec<FetcherInput> =
            std::iter::from_fn(|| take_fetcher_input(&reads)).collect();
        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) = claimed.pop()
        else {
            panic!("every file's deleted positions are still to be read");
        };
        delete_queues.queue_row_groups_with_pinned_deletes(
            data_file_awaiting_deletes,
            &Arc::new(build_empty_bitmap()),
        );
        let claimed_once_queued = drain_reads(&reads);

        assert_eq!(claimed.len(), SPECULATION_ALLOWANCE_FLOOR - 1);
        assert_eq!(
            claimed_once_queued,
            vec![vec![SPECULATION_ALLOWANCE_FLOOR - 1]]
        );
    }

    /// A scan, as one worker of a one-node pool with fresh caches claims
    /// from it, of two in-memory row groups its filter prunes at their
    /// claim and of a file whose deleted positions are still to be read:
    /// what the scan expects in memory, the worker's handle for reading
    /// deleted positions, and a read of the file's positions that has come
    /// back, which the in-memory row groups hold while it is kept.
    fn build_scan_with_a_read_held_for_prunable_row_groups()
    -> (InMemoryInjector, ScanDeleteQueues, FetchedPositions) {
        dispatch::memory::init_test_free_pool(0);
        let deletes = build_unread_deletes();
        let table = table_with_deletes(&[None, None, Some(&deletes)]);
        mark_in_memory(&table, &[0, 1]);
        let keep_files_with_deletes: RowGroupFilter =
            Arc::new(|row_group| row_group.deletes.is_some());
        let ScanSource {
            in_memory_injector: in_memory,
            read_injector: reads,
            delete_queues,
            ..
        } = create_scan_source(
            &table,
            Projection::columns([]),
            Some(keep_files_with_deletes),
            None,
            1,
            &[],
        );
        let delete_queues = build_delete_queues_of_first_node(&delete_queues);
        let in_memory = InMemoryInjector {
            queues: in_memory.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let reads = ReadInjector {
            queues: reads.queues,
            numa_node_idx: 0,
            custom_stat_sender: dispatch::CustomStatSender::default(),
        };
        let Some(FetcherInput::DataFileAwaitingDeletes(data_file_awaiting_deletes)) =
            take_fetcher_input(&reads)
        else {
            panic!("the file is the scan's one expected read");
        };
        let DataFileDeletes::Blob(blob) = deletes.as_ref() else {
            panic!("the file's deleted positions are in a blob");
        };
        let fetched = FetchedPositions::Blob {
            blob: blob.clone(),
            bytes: Vec::new(),
            data_file_awaiting_deletes,
        };
        (in_memory, delete_queues, fetched)
    }

    #[test]
    fn an_idle_steal_that_prunes_the_row_groups_a_read_is_held_for_wakes_its_worker() {
        let (in_memory, delete_queues, fetched) =
            build_scan_with_a_read_held_for_prunable_row_groups();
        delete_queues.queue_fetched_positions(fetched);
        let was_held = delete_queues.take_fetched_positions_to_hand_on().is_none();
        let wake_count_before = dispatch::waker::worker_waker().wake_count();

        let stolen = in_memory.steal();

        let wake_count_after = dispatch::waker::worker_waker().wake_count();
        assert!(was_held && stolen.is_none());
        assert_eq!(wake_count_after, wake_count_before + 1);
        assert!(delete_queues.take_fetched_positions_to_hand_on().is_some());
    }

    #[test]
    fn an_idle_steal_that_prunes_wakes_no_worker_with_no_read_to_hand_on() {
        let (in_memory, _delete_queues, _fetched) =
            build_scan_with_a_read_held_for_prunable_row_groups();
        let wake_count_before = dispatch::waker::worker_waker().wake_count();

        let stolen = in_memory.steal();

        assert!(stolen.is_none());
        assert_eq!(
            dispatch::waker::worker_waker().wake_count(),
            wake_count_before
        );
    }
}
