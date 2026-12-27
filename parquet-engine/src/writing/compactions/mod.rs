//! [`compact_to_object_store`] merges input files and streams the result to object storage.
//! The planner prefetches sort keys in file order. Merge jobs can finish
//! out of order, so the fetcher waits for each batch's turn in output order.
//!
//! Both scans run in one dataflow. Solid arrows
//! carry data. Dashed lines show requests.
//!
//! ```text
//!                 Sort keys                                      Non-key columns
//!
//!       ┌───────────────────────────┐                     ┌───────────────────────────┐
//!       │     Sort key requests     │◀╌╌╌┐           ┌╌╌╌▶│      Non-key requests     │
//!       └───────────────────────────┘    ┆           ┆    └───────────────────────────┘
//!                     │ sort columns     ┆           ┆                  │ one column, one range
//!                     ▼                  ┆           ┆                  ▼
//!       ┌───────────────────────────┐    ┆           ┆    ┌───────────────────────────┐
//!       │      RowGroupFetcher      │    ┆           ┆    │      RowGroupFetcher      │
//!       │          Indexer          │    ┆           ┆    │          Indexer          │
//!       │        Decompressor       │    ┆           ┆    │        Decompressor       │
//!       │        RangeCutter        │    ┆           ┆    │        RangeCutter        │
//!       │          Decoder          │    ┆           ┆    │          Decoder          │
//!       └───────────────────────────┘    ┆           ┆    └───────────────────────────┘
//!                     │ sort keys        ┆           ┆                  │
//!                     ▼                  ┆           ┆                  │
//!       ┌───────────────────────────┐    ┆           ┆                  │
//!       │    SortKeyMergePlanner    │╌╌╌╌┘           ┆                  │
//!       └───────────────────────────┘                ┆                  │
//!                     │ merge jobs                   ┆                  │
//!                     ▼                              ┆                  │
//!       ┌───────────────────────────┐                ┆                  │
//!       │    SortKeyMergeExecutor   │                ┆                  │
//!       └───────────────────────────┘                ┆                  │
//!                     │ merged keys                  ┆                  │
//!                     ▼                              ┆                  │
//!       ┌───────────────────────────┐                ┆                  │
//!       │  PositionedColumnFetcher  │╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┘                  │
//!       └───────────────────────────┘                                   │
//!                     │ one sort column                                 │ one non-key column
//!                     └────────────────────────┬────────────────────────┘
//!                                              ▼
//!                                           fan_in
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │     ColumnCoordinator     │
//!                                └───────────────────────────┘
//!                                              │ one complete output group column
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │ ColumnShredder (parallel) │
//!                                └───────────────────────────┘
//!                                              │ fragments in the output layout
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │  LeafSplitter (parallel)  │
//!                                └───────────────────────────┘
//!                                              │ one leaf and shared row order
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │   LeafEncoder (parallel)  │
//!                                └───────────────────────────┘
//!                                              │ one job per page
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │   PageEncoder (parallel)  │
//!                                └───────────────────────────┘
//!                                              │ encoded pages in completion order
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │       PartAssembler       │
//!                                └───────────────────────────┘
//!                                              │ numbered 16 MiB parts, then the final part
//!                                              ▼
//!                                ┌───────────────────────────┐
//!                                │  PartUploader (parallel)  │
//!                                └───────────────────────────┘
//! ```
//!
//! Variant sampling overlaps the first fetch of sort keys. Other columns
//! wait for the layout before reading. ColumnShredder reuses matching
//! variant paths and converts the rest to the chosen layout.
//!
//! PartAssembler keeps row groups contiguous and starts sending full parts
//! while later columns are still encoding. PartUploader completes each file
//! as soon as all its writes succeed, regardless of their completion order.

mod column_coordinator;
mod column_encoder;
mod column_shredder;
mod error;
mod input_file;
mod leaf_splitter;
mod multipart;
mod part_assembler;
mod positioned_column_fetcher;
mod scan;
mod shredding_plan;
mod sort_key_merge;
mod sort_key_merge_executor;

pub use error::{MultipartError, SortKeyOrderError};
use std::sync::Arc;

use crate::{FileRowGroups, ParquetTable, TableColumns};
use column_encoder::{LeafEncoder, PageEncoder};
use crossbeam_queue::SegQueue;
use dispatch::{DataFlowDispatcher, DefaultUnaryFactory, shared_work_queue_waking_io_waiters};
use multipart::{CompletedFile, Part, PartUploader};
use object_storage::{ObjectPath, ObjectStore};
use part_assembler::PartAssembler;
use scan::gather_columns;
use shredding_plan::OutputLayout;

/// Output sizes for a compaction. Files split only between complete row groups.
pub struct CompactionSize {
    /// Maximum rows in each output group, up to [`super::ROW_GROUP_ROWS`].
    pub row_group_rows: usize,
    /// Target compressed bytes per file. A tail smaller than half the target
    /// stays in the preceding file.
    pub target_file_bytes: usize,
}

/// How much the table knows about the order of its input files.
#[derive(Clone, Copy)]
pub enum InputOrder<'a> {
    /// Each file is sorted ascending with nulls first.
    Sorted(&'a [String]),
    /// The table has sort columns but the files have no sort metadata.
    /// Verify order within and between groups as the keys arrive.
    Unverified(&'a [String]),
}

/// Merge files in the declared key order. With no keys, preserve input
/// order. The caller publishes the files after every write succeeds.
pub fn compact_to_object_store(
    dispatcher: &DataFlowDispatcher,
    table: &Arc<ParquetTable>,
    order: InputOrder<'_>,
    store: Arc<dyn ObjectStore>,
    directory: &ObjectPath,
    declared_columns: &TableColumns,
    size: CompactionSize,
) -> Result<Vec<FileRowGroups>, MultipartError> {
    if !(1..=super::ROW_GROUP_ROWS).contains(&size.row_group_rows) {
        return Err(SortKeyOrderError::InvalidOutputRowGroupRows(size.row_group_rows).into());
    }
    // Both scans must agree on physical positions. Reject deletes before
    // starting either scan so deleted values can never reappear in the output.
    let mut row_groups = table.row_groups().iter();
    if row_groups.any(|group| group.deletes.is_some()) {
        return Err(SortKeyOrderError::DeletedRows.into());
    }
    let group_count = (table.total_rows() as usize).div_ceil(size.row_group_rows);
    if group_count == 0 {
        return Ok(Vec::new());
    }
    let layout = OutputLayout::start(table, declared_columns, size.row_group_rows)?;
    let opened_uploads = Arc::new(SegQueue::new());
    let assembler = PartAssembler::new(
        layout.clone(),
        group_count,
        size.target_file_bytes,
        store.clone(),
        directory.clone(),
        opened_uploads.clone(),
    );
    let completed = run_compaction(dispatcher, table, order, layout, assembler);

    let outcome = completed.and_then(|completed| {
        multipart::output_files(
            completed,
            opened_uploads.len(),
            store.as_ref(),
            declared_columns,
        )
    });

    if outcome.is_err() {
        while let Some(upload) = opened_uploads.pop() {
            upload.cleanup(dispatcher, store.as_ref());
        }
    }
    outcome
}

fn run_compaction(
    dispatcher: &DataFlowDispatcher,
    table: &Arc<ParquetTable>,
    order: InputOrder<'_>,
    layout: Arc<OutputLayout>,
    assembler: PartAssembler,
) -> Result<Vec<CompletedFile>, MultipartError> {
    // Without a key merge, all column reads are queued up front. Choose the
    // layout first so decoded columns can go straight to encoding.
    if matches!(order, InputOrder::Sorted([]) | InputOrder::Unverified([])) {
        layout.sample_and_plan(dispatcher, table)?;
    }

    let coordinator_worker = dispatcher.next_worker();
    let jobs = gather_columns(dispatcher, table, order, layout.clone(), coordinator_worker)?;
    let workers = dispatcher.worker_count();
    let aligned_columns = jobs.chain(
        encoding_queue(workers, coordinator_worker),
        DefaultUnaryFactory::<column_shredder::ColumnShredder>::create_for_workers(workers),
    );
    let leaves = aligned_columns.chain(
        encoding_queue(workers, coordinator_worker),
        DefaultUnaryFactory::<leaf_splitter::LeafSplitter>::create_for_workers(workers),
    );
    let pages = leaves.chain(
        encoding_queue(workers, coordinator_worker),
        DefaultUnaryFactory::<LeafEncoder>::create_for_workers(workers),
    );
    let encoded = pages.chain(
        encoding_queue(workers, coordinator_worker),
        DefaultUnaryFactory::<PageEncoder>::create_for_workers(workers),
    );
    let compaction = encoded
        .chain_on_single_worker(dispatcher.next_worker(), assembler)
        .chain(
            shared_work_queue_waking_io_waiters::<Part>(workers)
                .into_iter()
                .collect(),
            DefaultUnaryFactory::<PartUploader>::create_for_workers(workers),
        )
        .execute();

    if layout.find_planned().is_some() {
        return Ok(compaction.collect()?);
    }

    // Dispatch can merge keys while the caller waits for the variant sample.
    // If planning fails, the coordinator will never receive a layout. Cancel
    // and drain all workers before returning the original error or panic.
    let planning = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        layout.sample_and_plan(dispatcher, table)
    }));
    if matches!(planning, Ok(Ok(()))) {
        dispatcher.waker_set().notify_all();
    } else {
        compaction.cancel();
    }
    let completed = compaction.collect();
    planning.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
    Ok(completed?)
}

/// Keep the coordinator free to drain decoded fragments.
fn encoding_queue<T: Send>(
    workers: usize,
    coordinator_worker: usize,
) -> Vec<dispatch::SharedWorkQueueChannelFactory<T>> {
    // An idle encoder may be waiting for an upload to finish. Wake it when
    // new CPU work arrives.
    let mut channels: Vec<_> = shared_work_queue_waking_io_waiters(workers)
        .into_iter()
        .collect();
    if workers > 1 {
        channels[coordinator_worker].send_only();
    }
    channels
}
