//! Scan for a projection with no data columns.
//!
//! The page-driven read pipeline is column-driven: with zero projected columns
//! it fetches nothing, produces no pages, and emits nothing. This source instead
//! emits one batch per row group straight from each row group's `num_rows` — no
//! IO, no decode — chunked to [`RECORD_BATCH_SIZE`] so a downstream `LIMIT` can
//! reject most of them after the first chunk.
//!
//! Row groups are emitted in the order a plain scan claims them, those with
//! pages in the decompressed cache first (see [`plain_scan_order`]). The rows
//! a `LIMIT` keeps are the first emitted, and the `Materialize` above it reads
//! their columns, so rows from a row group that is in memory spare that read.
//!
//! Row-group/row-index metadata columns are appended only when requested: a
//! late-materialized plain `LIMIT` (whose narrow scan has no sort/filter key)
//! needs them for the downstream `Materialize`; any other zero-column scan (a
//! row count) gets plain empty-schema rows.
//!
//! # Deleted rows
//!
//! A file with deleted positions is counted with none of them read when it
//! is known how many there are and nothing asks which rows they are: the
//! file's rows less that many are emitted (see
//! [`count_live_rows_per_row_group`]), which the table's metadata may say.
//! Otherwise the file's deleted rows are gathered first
//! ([`count_rows_to_emit_per_row_group`] tells which it is), as any scan
//! gathers them, and those of no file that is counted: the row groups go
//! through the scan's fetcher, which reads the positions of the files that
//! are not, or finds their deleted rows in the cache of deleted rows (see
//! [`crate::reading::deleted_positions`]), and nothing of a row group, and
//! hands each row group to the [`LiveRowEmitter`] that ends the chain, which
//! emits its live rows, counted or left by the rows gathered.

use dispatch::{
    Built, BuiltNullary, BuiltUnary, OperatorBuildContext, OperatorIO, Unary, UnaryFactory,
};
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions, UInt32Array};
use arrow_schema::Schema;
use crossbeam_deque::{Injector, Steal};
use dispatch::memory::memory_ctx;
use dispatch::{
    DataFlowDispatcher, Nullary, NullaryFactory, NullaryResult, RECORD_BATCH_SIZE,
    RecordBatchOperatorSpec, Sender, WorkStatus,
};

use crate::RowGroupFilter;
use crate::reading::deleted_positions::DeletedRowsKey;
use crate::reading::fetching::plain_scan_order;
use crate::reading::record_batch_metadata::{with_row_group_metadata, with_row_group_positions};
use crate::types::metadata::{QueryRowGroupMetadata, RowGroupMetadata, RowSelection};
use crate::types::projection::Projection;
use crate::types::requests::RowGroupBuffer;
use crate::types::table::ParquetTable;

/// The row groups of a table cut where the data file changes: the row groups
/// it holds of one data file with deletes together, every other row group on
/// its own.
///
/// A table holds the row groups of a data file with deletes one after
/// another: [`FileRowGroups::mark_deletes`] gives the row groups of one file
/// deletes no other file shares, a table is built of the row groups of one
/// file after those of another, and [`ParquetTable::prune_row_groups`] takes
/// row groups out of a table and moves none.
///
/// [`FileRowGroups::mark_deletes`]: crate::metadata::FileRowGroups::mark_deletes
fn chunk_row_groups_by_deletes(
    row_groups: &[Arc<RowGroupMetadata>],
) -> impl Iterator<Item = &[Arc<RowGroupMetadata>]> {
    row_groups.chunk_by(|row_group, next| {
        matches!(
            (&row_group.deletes, &next.deletes),
            (Some(deletes), Some(deletes_of_next)) if Arc::ptr_eq(deletes, deletes_of_next)
        )
    })
}

/// How many rows each row group of `table` emits, by its index, where that
/// is known with no deleted position read. `None` for each row group of a
/// file with deleted positions when the table's metadata does not say how
/// many there are, or `table` is short of a row group of the file, whose
/// share of them is not known. A file's row groups are counted together,
/// as [`chunk_row_groups_by_deletes`] finds them one after another.
///
/// Which of a file's rows are deleted is not known here, only how many: they
/// are taken off the file's row groups in order, so the rows emitted per row
/// group add up to the file's live rows and say nothing of where those are.
fn count_live_rows_per_row_group(table: &ParquetTable) -> Vec<Option<usize>> {
    let mut live_rows = Vec::with_capacity(table.row_groups.len());
    for row_groups in chunk_row_groups_by_deletes(&table.row_groups) {
        let first = &row_groups[0];
        let Some(deletes) = &first.deletes else {
            live_rows.push(Some(first.num_rows as usize));
            continue;
        };
        let stored_rows: u64 = row_groups
            .iter()
            .map(|row_group| row_group.num_rows as u64)
            .sum();
        let is_whole = stored_rows == first.file_row_count;
        // The deleted rows not yet taken off a row group, when it is known
        // how many the file has.
        let mut deleted_rows_left = deletes
            .count_deleted_rows()
            .filter(|deleted_rows| is_whole && *deleted_rows <= stored_rows);
        live_rows.extend(row_groups.iter().map(|row_group| {
            let deleted_rows_left = deleted_rows_left.as_mut()?;
            let row_group_rows = row_group.num_rows as u64;
            let deleted_rows = (*deleted_rows_left).min(row_group_rows);
            *deleted_rows_left -= deleted_rows;
            Some((row_group_rows - deleted_rows) as usize)
        }));
    }
    live_rows
}

impl ParquetTable {
    /// How many rows a scan of the whole table returns, counted with nothing
    /// read: each row group's rows less its deleted ones. A file with
    /// deleted positions has as many deleted rows as the table's metadata
    /// counts, or, when it does not count them, as many as the cache of
    /// deleted rows of the pool keeps of the file (see
    /// [`DeletedRowsKey::find_whole`]), a position named more than once
    /// counted once. The cache is asked once for the file, whose row groups
    /// a table holds one after another, and pins nothing past the count. It
    /// is the cache of the pool whose worker this is asked on.
    ///
    /// `None` when only a scan, which reads the deleted rows, counts the
    /// rows they leave: the table holds some of the row groups of a file
    /// with deleted positions and not the others, the cache does not keep
    /// the deleted rows of such a file whole, or the metadata counts more
    /// deleted rows than the file holds.
    pub fn count_live_rows_without_reading(&self) -> Option<i64> {
        // The row groups a table holds of one file with deletes are counted
        // together; every other row group on its own.
        chunk_row_groups_by_deletes(&self.row_groups)
            .map(count_live_rows_of_file_without_reading)
            .sum()
    }
}

/// The live rows of `row_groups`: one row group of a file with no deleted
/// position, or the row groups a table holds of one file with some, counted
/// when they are the whole file (see
/// [`ParquetTable::count_live_rows_without_reading`]).
fn count_live_rows_of_file_without_reading(row_groups: &[Arc<RowGroupMetadata>]) -> Option<i64> {
    let first = &row_groups[0];
    let Some(deletes) = &first.deletes else {
        return Some(first.num_rows);
    };
    let stored_rows: u64 = row_groups
        .iter()
        .map(|row_group| row_group.num_rows as u64)
        .sum();
    // A file's deleted rows are counted for the whole file: a table short
    // of some of its row groups is counted by a scan.
    if stored_rows != first.file_row_count {
        return None;
    }
    let deleted_rows = match deletes.count_deleted_rows() {
        Some(deleted_rows) => deleted_rows,
        None => {
            let key = DeletedRowsKey::new(&first.open_file, deletes);
            let deleted = key.find_whole(memory_ctx().deleted_rows_cache())?;
            deleted.count_deleted_in(0..stored_rows)
        }
    };
    Some(stored_rows.checked_sub(deleted_rows)? as i64)
}

/// How many rows a scan of `table` with no data column emits of each row
/// group, by its index, where it has no deleted position to read first:
/// `None` for each row group of a file whose positions it reads before it
/// emits the file's rows. It reads a file's deleted positions when it is
/// asked which rows it emits (`add_row_group_metadata`), may leave row
/// groups out (`filter`), or cannot count the file's live rows (see
/// [`count_live_rows_per_row_group`]).
pub(crate) fn count_rows_to_emit_per_row_group(
    table: &ParquetTable,
    filter: &Option<RowGroupFilter>,
    add_row_group_metadata: bool,
) -> Vec<Option<usize>> {
    if add_row_group_metadata || filter.is_some() {
        // A row group of a file with deletes is counted once they are read.
        return table
            .row_groups
            .iter()
            .map(|row_group| {
                row_group
                    .deletes
                    .is_none()
                    .then_some(row_group.num_rows as usize)
            })
            .collect();
    }
    count_live_rows_per_row_group(table)
}

/// Build a scan that emits the rows of an empty (zero-data-column) projection
/// of `table`: `live_rows` of each row group, by its index, as
/// [`count_rows_to_emit_per_row_group`] counted them.
pub(crate) fn empty_projection_scan(
    dispatcher: &DataFlowDispatcher,
    table: &Arc<ParquetTable>,
    filter: Option<RowGroupFilter>,
    add_row_group_metadata: bool,
    live_rows: Vec<usize>,
) -> RecordBatchOperatorSpec {
    let n = dispatcher.worker_count();
    let row_groups = Arc::new(Injector::new());
    let no_columns = Arc::new(Projection::columns([]));
    for idx in plain_scan_order(table, &no_columns) {
        row_groups.push(CountedRowGroup {
            row_group: QueryRowGroupMetadata::new(
                table,
                idx,
                RowSelection::All,
                no_columns.clone(),
            ),
            live_rows: live_rows[idx],
        });
    }
    let factories = (0..n).map(|_| EmptyProjectionScanFactory {
        row_groups: row_groups.clone(),
        filter: filter.clone(),
        add_row_group_metadata,
    });
    RecordBatchOperatorSpec::from_nullary(dispatcher, factories)
}

/// A row group with how many of its rows are emitted.
struct CountedRowGroup {
    row_group: QueryRowGroupMetadata,
    live_rows: usize,
}

/// Per-worker factory for [`EmptyProjectionScan`]. Workers share one
/// work-stealing queue of row groups, so each row group is emitted exactly once.
struct EmptyProjectionScanFactory {
    row_groups: Arc<Injector<CountedRowGroup>>,
    filter: Option<RowGroupFilter>,
    add_row_group_metadata: bool,
}

impl NullaryFactory<RecordBatch> for EmptyProjectionScanFactory {
    type Nullary = EmptyProjectionScan;
    fn build_nullary(self) -> BuiltNullary<EmptyProjectionScan> {
        Built::new(EmptyProjectionScan {
            row_groups: self.row_groups,
            filter: self.filter,
            add_row_group_metadata: self.add_row_group_metadata,
        })
    }
}

struct EmptyProjectionScan {
    row_groups: Arc<Injector<CountedRowGroup>>,
    filter: Option<RowGroupFilter>,
    add_row_group_metadata: bool,
}

/// A batch of `rows` rows and no column. Zero data columns + an explicit row
/// count; never fails.
fn build_empty_rows(rows: usize) -> RecordBatch {
    RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        vec![],
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .expect("empty batch")
}

/// Hand `send` the `live_rows` rows `row_group` emits, in batches of no
/// column, with the row-group/row-index metadata columns when
/// `add_row_group_metadata` asks for them.
fn emit_live_rows<E>(
    row_group: &QueryRowGroupMetadata,
    live_rows: usize,
    add_row_group_metadata: bool,
    mut send: impl FnMut(RecordBatch) -> Result<(), E>,
) -> Result<(), E> {
    if add_row_group_metadata && row_group.may_hold_deleted_rows() {
        // The surviving rows by position, since the deleted ones leave gaps.
        let rows = 0..row_group.num_rows() as u32;
        let mut deleted = row_group.deleted_rows_in(rows.clone()).peekable();
        let positions: Vec<u32> = rows
            .filter(|row| deleted.next_if_eq(row).is_none())
            .collect();
        for chunk in positions.chunks(RECORD_BATCH_SIZE) {
            send(with_row_group_positions(
                build_empty_rows(chunk.len()),
                row_group.index(),
                UInt32Array::from(chunk.to_vec()),
            ))?;
        }
        return Ok(());
    }
    let mut offset = 0;
    while offset < live_rows {
        let chunk = (live_rows - offset).min(RECORD_BATCH_SIZE);
        let empty = build_empty_rows(chunk);
        send(if add_row_group_metadata {
            with_row_group_metadata(empty, row_group.index(), offset)
        } else {
            empty
        })?;
        offset += chunk;
    }
    Ok(())
}

impl Nullary<RecordBatch> for EmptyProjectionScan {
    fn run(
        &mut self,
        sender: &mut dyn Sender<RecordBatch>,
        _io: &mut dispatch::OperatorIO,
    ) -> NullaryResult<WorkStatus> {
        let CountedRowGroup {
            row_group,
            live_rows,
        } = match self.row_groups.steal() {
            Steal::Success(row_group) => row_group,
            Steal::Empty | Steal::Retry => return Ok(WorkStatus::Pending),
        };
        // A pruned row group contributes no rows; skip without emitting.
        if let Some(filter) = &self.filter
            && !filter(row_group.get_metadata())
        {
            return Ok(WorkStatus::Ran);
        }
        emit_live_rows(
            &row_group,
            live_rows,
            self.add_row_group_metadata,
            |batch| sender.send(batch),
        )?;
        Ok(WorkStatus::Ran)
    }

    fn finish(&mut self, _sender: &mut dyn Sender<RecordBatch>) -> NullaryResult<bool> {
        Ok(self.row_groups.is_empty())
    }
}

/// Builds each worker's [`LiveRowEmitter`].
pub(crate) struct LiveRowEmitterFactory {
    pub(crate) add_row_group_metadata: bool,
}

impl UnaryFactory<RowGroupBuffer, RecordBatch> for LiveRowEmitterFactory {
    type Unary = LiveRowEmitter;

    fn build_unary(self, _context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        Built::new(LiveRowEmitter {
            add_row_group_metadata: self.add_row_group_metadata,
        })
    }
}

/// Ends the chain of a scan of no data column that has deleted positions to
/// read: emits the live rows of each row group its fetcher sends on, which
/// holds the positions deleted from its file when there are any, or the
/// count of its live rows when the file's positions were not read.
pub(crate) struct LiveRowEmitter {
    add_row_group_metadata: bool,
}

impl Unary<RowGroupBuffer, RecordBatch> for LiveRowEmitter {
    fn consume(
        &mut self,
        row_group: RowGroupBuffer,
        sender: &mut dyn Sender<RecordBatch>,
        _io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let row_group = &row_group.metadata;
        emit_live_rows(
            row_group,
            row_group.live_rows() as usize,
            self.add_row_group_metadata,
            |batch| sender.send(batch),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading::record_batch_metadata::{global_row_group, row_index};
    use crate::test_utils::{dummy_row_group, first_row_group_metadata, hold_deleted_rows};
    use crate::types::requests::RowGroupRequest;
    use dispatch::Dispatch;
    use dispatch::test_utils::run_unary_to_completion;

    /// A table of row groups holding `rows` rows each.
    fn table_of_row_groups(rows: &[i64]) -> Arc<ParquetTable> {
        let dummy = dummy_row_group();
        let row_groups = rows
            .iter()
            .enumerate()
            .map(|(index, rows)| {
                Arc::new(RowGroupMetadata {
                    num_rows: *rows,
                    file_row_count: *rows as u64,
                    file_row_group_idx: index,
                    page_locations: Arc::from([]),
                    live_decompressed_pages: Arc::default(),
                    ..(*dummy).clone()
                })
            })
            .collect();
        Arc::new(ParquetTable::new(row_groups))
    }

    /// The scan of no column of `table`, a table with no deleted rows.
    fn scan_no_column(
        dispatcher: &DataFlowDispatcher,
        table: &Arc<ParquetTable>,
        add_row_group_metadata: bool,
    ) -> RecordBatchOperatorSpec {
        let live_rows = count_rows_to_emit_per_row_group(table, &None, add_row_group_metadata);
        let live_rows = live_rows
            .into_iter()
            .map(|live_rows| live_rows.expect("no file has deleted rows"))
            .collect();
        empty_projection_scan(dispatcher, table, None, add_row_group_metadata, live_rows)
    }

    /// The batches a scan of no column emits of a row group of `rows` rows
    /// whose fetcher hands it on holding its `deleted` rows as those deleted
    /// from its file.
    fn emit_rows_left_live(
        rows: i64,
        deleted: &[u32],
        add_row_group_metadata: bool,
    ) -> Vec<RecordBatch> {
        let table = table_of_row_groups(&[rows]);
        let row_group = first_row_group_metadata(&table, RowSelection::All);
        let row_group = hold_deleted_rows(row_group, deleted);
        let fetched = RowGroupRequest::from(row_group).into_row_group_buffer(None, None);
        let emitter = LiveRowEmitter {
            add_row_group_metadata,
        };
        run_unary_to_completion(emitter, vec![fetched])
    }

    #[test]
    fn deleted_rows_are_left_out_of_the_count() {
        let batches = emit_rows_left_live(5, &[1, 3], false);

        let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
        assert_eq!(rows, 3);
    }

    #[test]
    fn a_row_group_with_cached_pages_is_emitted_first() {
        let dispatch = Dispatch::spin_up(1, 32, None);
        let table = table_of_row_groups(&[5, 4, 3]);
        table.row_groups[2]
            .live_decompressed_pages
            .store(1, std::sync::atomic::Ordering::Relaxed);

        let batches = scan_no_column(dispatch.dispatcher(), &table, true)
            .collect()
            .unwrap();

        let first_row_group = global_row_group(&batches[0])
            .values()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap()
            .value(0);
        assert_eq!(first_row_group, 2);
    }

    #[test]
    fn deleted_rows_leave_gaps_in_the_row_indices() {
        let batches = emit_rows_left_live(5, &[1, 3], true);

        let positions: Vec<u32> = batches
            .iter()
            .flat_map(|batch| row_index(batch).values().to_vec())
            .collect();
        assert_eq!(positions, vec![0, 2, 4]);
    }
}
