//! Row-group fetching pipeline: issuing IO requests and collecting raw column
//! buffers.
//!
//! This module turns claimed row groups
//! ([`QueryRowGroupMetadata`])
//! into fully populated [`RowGroupBuffer`](crate::RowGroupBuffer)s by reading
//! column chunks from disk via io-uring, with cache lookups to avoid redundant
//! reads.
//!
//! - [`create_scan_source`] / `InMemoryInjector` / `ReadInjector` — the root
//!   data source that enqueues every row group in a
//!   [`ParquetTable`](crate::ParquetTable) into queues the workers claim
//!   from, so they can pull row groups on demand: one set for what is
//!   expected to be in memory, one for what is expected to need a read. The
//!   row groups of a data file whose deleted positions are still to be read
//!   wait together in one of the two, and are enqueued one by one once the
//!   rows the positions delete are at hand: taken from the cache of deleted
//!   rows by the fetcher of the worker that claims the data file, or read by
//!   a fetcher and all gathered (see [`crate::reading::deleted_positions`]).
//! - [`RowGroupFetcherFactory`] / [`fetcher::RowGroupFetcher`] — the unary
//!   operator that receives a claimed row group, builds its metadata where
//!   the claim comes without (a table scan's), plans its read against the
//!   decompressed cache, submits IO requests for what is missing (disk or
//!   HTTP), collects completions, and emits the finished `RowGroupBuffer`
//!   downstream. It takes the row groups expected to be in memory when its
//!   worker has no other work, and asks for the others ahead of the worker's
//!   CPU work, bounded by the worker's read-ahead budgets of bytes.

/// Builds one worker's [`RowGroupFetcher`], carrying the medium its table
/// is read from (see
/// [`ParquetTable::get_read_medium`](crate::ParquetTable::get_read_medium)),
/// whether it asks for reads ahead of its worker's CPU work, the factory of
/// the receiver of what it is to read (a table scan's
/// [`table_source::ReadInjectorFactory`], or the queue a late
/// materialization's materializer or a compaction sends row groups to), the
/// queue of row-group cache misses every worker's fetcher pushes to and
/// takes from, and, for a table scan with data files whose deleted positions
/// are still to be read, the factory of what the fetcher reads them with (see
/// [`DeleteReadStateFactory`]).
pub struct RowGroupFetcherFactory<ReadsReceiverFactory> {
    read_medium: dispatch::io::ReadMedium,
    reads_ahead_of_cpu_work: bool,
    reads_receiver_factory: ReadsReceiverFactory,
    /// Shared by the workers that release non-key reads in request order.
    release_order: Option<std::sync::Arc<ReleaseOrder>>,
    populate_cache: bool,
    /// A row group expected to be in memory that needs a read after all is
    /// moved to this queue.
    row_group_cache_misses: Option<dispatch::SharedWorkQueueChannelFactory<QueryRowGroupMetadata>>,
    delete_reads: Option<DeleteReadStateFactory>,
}

impl<ReadsReceiverFactory> RowGroupFetcherFactory<ReadsReceiverFactory> {
    pub fn new(
        read_medium: dispatch::io::ReadMedium,
        reads_ahead_of_cpu_work: bool,
        reads_receiver_factory: ReadsReceiverFactory,
        row_group_cache_misses: dispatch::SharedWorkQueueChannelFactory<QueryRowGroupMetadata>,
    ) -> Self {
        Self {
            read_medium,
            reads_ahead_of_cpu_work,
            reads_receiver_factory,
            release_order: None,
            populate_cache: true,
            row_group_cache_misses: Some(row_group_cache_misses),
            delete_reads: None,
        }
    }

    /// Have the fetcher read the deleted positions of a table scan's data
    /// files, which it takes through `delete_queues` and whose row groups
    /// it queues there, and hand each read that has come back on through
    /// `fetched_positions`, for any worker to decode.
    pub(crate) fn enable_deleted_positions_reads(
        mut self,
        delete_queues: ScanDeleteQueuesFactory,
        fetched_positions: dispatch::SharedWorkQueueChannelFactory<FetchedPositions>,
    ) -> Self {
        self.delete_reads = Some(DeleteReadStateFactory {
            delete_queues,
            fetched_positions,
        });
        self
    }

    /// Direct reads come exclusively from the receiver of reads, and none
    /// is of deleted positions.
    pub(crate) fn direct(
        read_medium: dispatch::io::ReadMedium,
        requests: ReadsReceiverFactory,
        release_order: Option<std::sync::Arc<ReleaseOrder>>,
    ) -> Self {
        Self {
            read_medium,
            reads_ahead_of_cpu_work: true,
            reads_receiver_factory: requests,
            release_order,
            populate_cache: false,
            row_group_cache_misses: None,
            delete_reads: None,
        }
    }
}

impl<Input, ReadsReceiverFactory> dispatch::UnaryFactory<Input, crate::RowGroupBuffer>
    for RowGroupFetcherFactory<ReadsReceiverFactory>
where
    Input: Into<FetcherInput>,
    ReadsReceiverFactory: dispatch::RootChannelFactory<Input> + 'static,
{
    type Unary = RowGroupFetcher<ReadsReceiverFactory::Receiver>;

    /// Runs on the worker thread, where the receivers are built: a table
    /// scan's snapshots which node's queue is local to the worker, as does
    /// its handle onto the scan's queues for reading deleted positions.
    fn build_unary(self, context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        Built::new(RowGroupFetcher::new(
            self.read_medium,
            self.reads_ahead_of_cpu_work,
            // Built for the same operator, so what it skips is reported as
            // the fetcher's.
            dispatch::RootChannelFactory::build(self.reads_receiver_factory, context),
            self.populate_cache,
            self.row_group_cache_misses
                .map(dispatch::ChannelFactory::build),
            self.release_order,
            self.delete_reads.map(DeleteReadStateFactory::build),
            context.create_custom_stat_sender(),
        ))
    }
}
mod delete_reads;
mod fetcher;
mod release_order;
pub(crate) use release_order::ReleaseOrder;

mod table_source;
use crate::reading::deleted_positions::FetchedPositions;
use crate::reading::fetching::delete_reads::DeleteReadStateFactory;
use crate::reading::fetching::fetcher::RowGroupFetcher;
use crate::types::metadata::QueryRowGroupMetadata;
use dispatch::OperatorBuildContext;
use dispatch::{Built, BuiltUnary};
pub use table_source::claims::{DataFileAwaitingDeletes, FetcherInput};
pub(crate) use table_source::plain_scan_order;
pub(crate) use table_source::scan_queues::has_data_files_awaiting_deletes;
pub use table_source::scan_queues::{ScanDeleteQueues, ScanDeleteQueuesFactory};
pub use table_source::{InMemoryInjectorFactory, ScanSource, create_scan_source};
