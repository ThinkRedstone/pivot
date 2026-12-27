//! Parallel **footer metadata** fetch — the table-load pipeline, run once at
//! `CREATE`/`ATTACH` (the reading pipeline scans the row groups it produces).
//! A small work-stealing dataflow with one module per stage, carrying one
//! [`FileRowGroups`] (a file's [`FileRef`] plus the row groups read from its
//! footer) per file end to end. This layer is Parquet-specific and knows nothing
//! of any table log: [`load_file_row_groups`] returns one result per input file,
//! in input order, so the owning table format pairs each with its file entry by
//! position.
//!
//! - [`FileInjectorFactory`] (from `object_storage::file_injector`) — the source: hands
//!   out the input files.
//! - [`fetcher`] — reads each file's footer (over the io_uring ring, through the
//!   compressed cache) on whatever worker steals it, emitting one [`FileRowGroups`].
//! - [`writer`] — the terminal fan-in sink: gathers the [`FileRowGroups`] on one
//!   worker and hands them to the transaction-staging closure.
//!
//! It is consumed two ways, both over the same fetch core
//! ([`fetch_file_row_group_factories`]): [`load_file_row_groups`] collects the
//! [`FileRowGroups`] on the coordinator and returns them as a **value** (the
//! `ParquetTable::from_*` constructors, which flatten them into a table), while
//! [`create_load_and_stage_spec`] returns a `RecordBatchOperatorSpec` ending
//! in the [`writer`] sink that hands the `Vec<FileRowGroups>` to a staging closure
//! for the `CREATE TABLE` transaction.

mod fetcher;
mod footer_heap_bytes;
mod writer;

use crate::types::columns::TableColumns;
use crate::types::deletes::DataFileDeletes;
use crate::types::metadata::RowGroupMetadata;
use dispatch::OperatorBuildContext;
use dispatch::{Built, BuiltUnary};
use dispatch::{
    DataFlowDispatcher, OperatorSpec, RecordBatchOperatorSpec, RootUnaryOperatorFactory,
    UnaryFactory, fan_in,
};
use fetcher::FileRowGroupsFetcher;
pub(crate) use fetcher::footer_len_from_tail;
pub use footer_heap_bytes::{
    estimate_footer_heap_bytes, measure_allocation, measure_shared_allocation,
};
use object_storage::file_injector::FileInjectorFactory;
use object_storage::{DataFile, DataFileLocation, FileRef, ObjectPath};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use writer::FileRowGroupsSinkFactory;

/// A file's footer metadata: its store identity ([`FileRef`]) and the row groups
/// read from its footer, in file-local order. The Parquet-level result of the
/// metadata-fetch pipeline; a table format can join it with its own file entry.
pub struct FileRowGroups {
    pub file: FileRef,
    pub row_groups: Vec<Arc<RowGroupMetadata>>,
}

impl FileRowGroups {
    /// Record `deletes`, where the rows the file's row-level deletes removed
    /// are stored, on every row group of the file, so a scan reads them and
    /// drops the rows. A row group something else holds too, a cache of
    /// footers or another plan, is left as it is: the deletes go on a copy
    /// of it, which takes its place here.
    pub fn mark_deletes(&mut self, deletes: DataFileDeletes) {
        let deletes = Arc::new(deletes);
        for row_group in &mut self.row_groups {
            Arc::make_mut(row_group).deletes = Some(deletes.clone());
        }
    }
}

/// Builds each worker's [`FileRowGroupsFetcher`], carrying the table's
/// declared columns so every parsed footer is reconciled with them.
struct MetadataFetcherFactory {
    table_columns: TableColumns,
}

impl UnaryFactory<DataFile, FileRowGroups> for MetadataFetcherFactory {
    type Unary = FileRowGroupsFetcher;

    fn build_unary(self, _context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        Built::new(FileRowGroupsFetcher::new(self.table_columns))
    }
}

/// Use the writer's footer and page locations to build scan metadata.
/// Only the file handle needs to be opened after upload. This avoids an
/// extra read of the file and a nested dataflow on the upload worker.
pub fn file_row_groups_from_metadata(
    file: FileRef,
    source: DataFileLocation,
    metadata: crate::thrift::footer::FileMetaData,
    page_locations: crate::types::page_locations::FilePageLocations,
    table_columns: &TableColumns,
) -> Result<FileRowGroups, crate::ParquetTableError> {
    let open_file = source
        .open_read(file.size)
        .map_err(crate::ParquetTableError::IO)?;
    let row_groups = crate::types::table::row_groups_from_metadata(
        metadata,
        page_locations,
        open_file,
        table_columns,
    )?
    .into_iter()
    .map(Arc::new)
    .collect();
    Ok(FileRowGroups { file, row_groups })
}

/// The per-worker source→fetch factories: each worker steals files from a shared
/// injector and reads their footers, emitting one [`FileRowGroups`] per file (the
/// file's [`FileRef`] rides along on the [`DataFile`] and lands on the result).
fn fetch_file_row_group_factories(
    files: &[DataFile],
    dispatcher: &DataFlowDispatcher,
    table_columns: TableColumns,
) -> Vec<
    RootUnaryOperatorFactory<DataFile, FileRowGroups, MetadataFetcherFactory, FileInjectorFactory>,
> {
    let injector = FileInjectorFactory::new(files);
    let workers = dispatcher.worker_count();
    let siblings = Arc::new(AtomicUsize::new(workers));
    (0..workers)
        .map(|_| {
            RootUnaryOperatorFactory::new(
                MetadataFetcherFactory {
                    table_columns: table_columns.clone(),
                },
                injector.clone(),
                siblings.clone(),
                dispatcher.plan_node_id(),
            )
        })
        .collect()
}

/// Read every file's footer in parallel and collect the resulting
/// [`FileRowGroups`] on the coordinator: one per file, in the order of `files`,
/// whose paths must be distinct. The fetch stage already emits `FileRowGroups`, so the dataflow's typed
/// `collect` drains them directly — no terminal sink. Drives the dataflow, so it
/// must run on the **coordinator**, not inside a `run_on_worker` closure.
pub fn load_file_row_groups(
    dispatcher: &DataFlowDispatcher,
    files: &[DataFile],
    table_columns: TableColumns,
) -> Result<Vec<FileRowGroups>, dispatch::DataFlowError> {
    // When there is nothing to fetch, skip the dataflow round-trip entirely.
    // Every query's compile resolves its table through here, and a warm
    // catalog has no missing footers, so this is the common case.
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let loaded: Vec<FileRowGroups> = OperatorSpec::new(
        dispatcher.clone(),
        fetch_file_row_group_factories(files, dispatcher, table_columns),
    )
    .collect()?;
    // Workers finish in any order: hand the footers back in the order of `files`.
    let mut footers: HashMap<ObjectPath, FileRowGroups> = loaded
        .into_iter()
        .map(|footer| (footer.file.path.clone(), footer))
        .collect();
    Ok(files
        .iter()
        .map(|file| {
            footers
                .remove(&file.file.path)
                .expect("every distinct file's footer is read once")
        })
        .collect())
}

/// A `RecordBatchOperatorSpec` that, when executed, reads every file's footer in
/// parallel and — at its terminal stage — regroups the [`FileRowGroups`] and
/// hands them to `stage` once on the terminal worker, in whichever order the
/// workers finished. Emits no rows. The stage
/// closure must only enqueue the loaded metadata; durable table creation belongs
/// to the transaction's commit path, outside the dispatch pool.
pub fn create_load_and_stage_spec<C>(
    dispatcher: &DataFlowDispatcher,
    files: &[DataFile],
    table_columns: TableColumns,
    stage: C,
) -> RecordBatchOperatorSpec
where
    C: FnOnce(Vec<FileRowGroups>) + Send + 'static,
{
    let fetch = OperatorSpec::new(
        dispatcher.clone(),
        fetch_file_row_group_factories(files, dispatcher, table_columns),
    );

    // One worker receives every row group and the staging closure; the channel
    // closing is the "all fetched" signal. Rotate that role across creations.
    let worker_count = dispatcher.worker_count();
    let target = dispatcher.next_worker();
    let mut stage = Some(stage);
    let sinks: Vec<_> = (0..worker_count)
        .map(|worker| {
            FileRowGroupsSinkFactory::new(if worker == target { stage.take() } else { None })
        })
        .collect();
    RecordBatchOperatorSpec::from_spec(
        fetch.chain(fan_in::<FileRowGroups>(worker_count, target), sinks),
    )
}
