//! The binding of one query to a catalog table kept in Parquet files: the
//! filters pushed into it, and what a scan of the table reads once they are
//! applied, selected once and shared by everything the query asks of the
//! binding.
//!
//! A datastore says how its table is scanned, counted and written
//! ([`ParquetBackedTable`]); the binding ([`ParquetTableBinding`]) is the same
//! for all of them.

use std::sync::{Arc, Mutex};

use arrow_array::{ArrayRef, Scalar};
use dispatch::{DataFlowDispatcher, Projection, RecordBatchOperatorSpec};
use planner::catalog::{
    BoundTable, Column, DynamicScanPredicate, Error as CatalogError, Result as CatalogResult,
    TableReference, TableRevision,
};
use planner::expression::Expression;

use crate::reading::scan_live_stats::{
    FILES_IN_TABLE, FILES_SELECTED, ROW_GROUPS_IN_SELECTED_FILES,
};
use crate::{
    ParquetTable, PushedPredicate, equality_predicates, materialize, scan_order_from,
    table_input_with_filter_and_eq_predicates,
};

/// What a scan over some filters reads of a table version.
pub struct ScanSelection {
    /// The row groups the scan reads, in an order the version and the
    /// filters fix.
    pub row_groups: Arc<ParquetTable>,
    /// Whether each column (in the table's column order) can hold a NULL in
    /// the files the scan reads, as the data shows it, not as the schema
    /// declares it. A column is reported free of NULLs only when that is
    /// proven for every one of those files, so a table may answer for more
    /// files than the scan reads. A column
    /// [`ParquetBackedTable::declared_nullability`] reports free of NULLs is
    /// free of them here; any other is reported nullable by a scan that
    /// reads no file.
    pub nullability: Vec<bool>,
    /// How many data files the scan reads: those the filters could not rule
    /// out by partition or by the files' column bounds.
    pub files_selected: usize,
    /// How many data files the table version holds, the ones the filters
    /// ruled out included. `None` when the table's metadata does not count
    /// them, as an Iceberg manifest list of format version 1 may not.
    pub files_in_table: Option<u64>,
}

/// One version of a catalog table as a [`ParquetTableBinding`] reads and
/// writes it: what differs between the datastores whose tables are Parquet
/// files.
pub trait ParquetBackedTable: std::fmt::Debug + Send + Sync {
    /// The identity and version of the table a plan over it is cached under.
    fn revision(&self) -> TableRevision;

    fn columns(&self) -> Vec<Column>;

    /// Whether each column (in [`columns`](Self::columns) order) may hold a
    /// NULL in a file of this version, as the table's metadata declares it
    /// with nothing read: `false` for a column it lets no file hold a NULL
    /// in.
    fn declared_nullability(&self) -> Vec<bool>;

    /// What a scan over `filters`, the predicates pushed into it, reads:
    /// the row groups of the files this version's metadata cannot rule out,
    /// in an order fixed by the version, so the same filters yield the same
    /// row-group positions for scanning and materialization.
    fn select_scan(&self, filters: &[Expression]) -> CatalogResult<ScanSelection>;

    /// The rows a scan of the whole table returns, when this version's
    /// metadata counts them exactly; `None` when it does not.
    fn count_rows(&self) -> Option<i64>;

    /// The size of the whole table as the cost model takes it; `None` when
    /// the metadata gives none.
    fn estimate_row_count(&self) -> Option<u64>;

    /// The dataflow writing the rows of `input` into the table (see
    /// [`BoundTable::compile_insert`]).
    fn compile_insert(
        &self,
        input: RecordBatchOperatorSpec,
    ) -> CatalogResult<RecordBatchOperatorSpec>;

    /// The dataflow staging the removal of the rows `conditions` are all
    /// true of (see [`BoundTable::compile_delete`]).
    fn compile_delete(
        &self,
        conditions: &[Expression],
        dispatcher: &DataFlowDispatcher,
    ) -> CatalogResult<RecordBatchOperatorSpec>;
}

/// One reference to a table in a query: the version of the table the
/// query's transaction resolved, and the filters pushed into this
/// reference. Cloned per reference, so each accumulates its own filters.
#[derive(Clone)]
pub struct ParquetTableBinding {
    /// The qualified name this binding was resolved under, as the catalog
    /// routed it.
    reference: TableReference,
    /// The table as its datastore scans, counts and writes it, shared by
    /// the clones of this binding.
    table: Arc<dyn ParquetBackedTable>,
    pub columns: Vec<Column>,
    /// The filters pushed down for this binding. The table selects files
    /// by them whole; the single-column comparisons among them prune row
    /// groups and feed the scan's equality checks.
    filters: Vec<Expression>,
    /// What a scan of this binding reads, once something asked for it:
    /// nullability, statistics, scanning and late materialization, the last
    /// compiled from a clone of this binding, reuse the one load. A plan
    /// kept for a later execution keeps the footers it reads here.
    cached_scan_selection: Arc<Mutex<Option<Arc<ScanSelection>>>>,
    /// The worker pool whose caches may count the table's rows where its
    /// metadata does not: planning runs off the pool, and only a worker
    /// reaches those caches.
    dispatcher: DataFlowDispatcher,
}

impl std::fmt::Debug for ParquetTableBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetTableBinding")
            .field("reference", &self.reference)
            .field("table", &self.table)
            .field("filters", &self.filters)
            .finish_non_exhaustive()
    }
}

impl ParquetTableBinding {
    /// A binding over `table` with no filters pushed yet, which asks the
    /// pool of `dispatcher` what the table's metadata leaves it to count.
    /// Nothing of the table is read.
    pub fn new(
        reference: TableReference,
        table: impl ParquetBackedTable + 'static,
        dispatcher: DataFlowDispatcher,
    ) -> Self {
        let columns = table.columns();
        Self {
            reference,
            table: Arc::new(table),
            columns,
            filters: Vec::new(),
            cached_scan_selection: Arc::default(),
            dispatcher,
        }
    }

    /// Clone `parquet`'s row groups and keep only those that survive this
    /// binding's pushed-down predicates. A min/max stat that proves no row
    /// in a group can match drops it; a stats-comparison error keeps the
    /// group. No footer I/O. Exposed so pruning can be asserted directly.
    pub fn pruned_parquet(&self, parquet: &ParquetTable) -> ParquetTable {
        parquet.prune_row_groups(&self.list_pushed_predicates())
    }

    /// What a scan of this binding reads: the files the pushed filters
    /// cannot rule out in the bound version, their row groups less the ones
    /// their own statistics rule out. Selected by whatever asks first, under
    /// a lock the clones share, and kept on a successful load, so a scan
    /// and its late materialize address the same global row-group indices
    /// and no footer is read twice.
    fn load_scan_selection(&self) -> CatalogResult<Arc<ScanSelection>> {
        let mut cached = self.cached_scan_selection.lock().unwrap();
        if let Some(selection) = cached.as_ref() {
            return Ok(Arc::clone(selection));
        }
        let selected = self.table.select_scan(&self.filters)?;
        let selection = Arc::new(ScanSelection {
            row_groups: Arc::new(self.pruned_parquet(&selected.row_groups)),
            nullability: selected.nullability,
            files_selected: selected.files_selected,
            files_in_table: selected.files_in_table,
        });
        *cached = Some(Arc::clone(&selection));
        Ok(selection)
    }

    /// The row groups a scan of this binding reads.
    fn load_pruned_parquet(&self) -> CatalogResult<Arc<ParquetTable>> {
        Ok(Arc::clone(&self.load_scan_selection()?.row_groups))
    }

    /// The single-column constant comparisons among the pushed filters:
    /// what a row group's statistics can be tested against.
    fn list_pushed_predicates(&self) -> Vec<PushedPredicate> {
        self.filters
            .iter()
            .flat_map(PushedPredicate::from_filter)
            .collect()
    }

    /// Whether the scan this binding stands for reads the whole table.
    fn is_unfiltered(&self) -> bool {
        self.filters.is_empty()
    }
}

impl BoundTable for ParquetTableBinding {
    fn table_reference(&self) -> TableReference {
        self.reference.clone()
    }

    fn table_revision(&self) -> TableRevision {
        self.table.revision()
    }

    fn supports_late_materialization(&self) -> bool {
        true
    }

    /// Every table kept in Parquet files applies them: the reader resolves a
    /// pushed path against each row group's own layout, so a file reads the
    /// leaves the path needs whichever fields it shredded, and a file
    /// without the column yields no value for it. An extract is applied to
    /// every decoded row, those the table format deleted included, before
    /// they are dropped, so a deleted row whose value cannot be cast fails
    /// the scan.
    fn applies_variant_extracts(&self) -> bool {
        true
    }

    fn compile_scan(
        &self,
        dispatcher: &DataFlowDispatcher,
        projection: Projection,
        dynamic_filters: Vec<DynamicScanPredicate>,
        emit_row_group_metadata: bool,
    ) -> CatalogResult<RecordBatchOperatorSpec> {
        // The file set this query was bound against, less what the pushed
        // predicates rule out by partition, by file bounds and by row-group
        // statistics.
        let parquet = self.load_pruned_parquet()?;

        // A variant path predicate reaches its shredded typed leaf only in the
        // files that shred it, so each row group resolves the path itself.
        let eq_predicates = equality_predicates(&self.list_pushed_predicates());

        // Only a query with live stats is told how many files and row
        // groups the scan chose from and which row groups the statistics
        // ruled out, so only it pays for selecting the scan again as it was
        // before they were removed.
        if dispatcher.live_stats_enabled() {
            let selected = self.table.select_scan(&self.filters)?;
            if let Some(files_in_table) = selected.files_in_table {
                dispatcher.report_planning_stat(FILES_IN_TABLE, || files_in_table.into());
            }
            dispatcher.report_planning_stat(FILES_SELECTED, || selected.files_selected.into());
            dispatcher.report_planning_stat(ROW_GROUPS_IN_SELECTED_FILES, || {
                selected.row_groups.row_groups().len().into()
            });
            selected
                .row_groups
                .report_row_groups_pruned_by_statistics(&self.list_pushed_predicates(), dispatcher);
        }

        // Order the scan by the Top-N's key so its boundary tightens after the
        // first row group and the rest get pruned, instead of racing file order.
        let scan_order = scan_order_from(&dynamic_filters);
        Ok(table_input_with_filter_and_eq_predicates(
            dispatcher,
            &parquet,
            projection,
            emit_row_group_metadata,
            parquet.build_row_group_filter(dynamic_filters),
            scan_order,
            Arc::new(eq_predicates),
        ))
    }

    fn compile_insert(
        &self,
        input: RecordBatchOperatorSpec,
        _dispatcher: &DataFlowDispatcher,
    ) -> CatalogResult<RecordBatchOperatorSpec> {
        self.table.compile_insert(input)
    }

    fn compile_delete(
        &self,
        conditions: &[Expression],
        dispatcher: &DataFlowDispatcher,
    ) -> CatalogResult<RecordBatchOperatorSpec> {
        self.table.compile_delete(conditions, dispatcher)
    }

    fn columns(&self) -> Vec<Column> {
        self.columns.clone()
    }

    /// The columns the table's metadata declares free of NULLs are answered
    /// with nothing read; the others for the files the pushed filters keep.
    /// A scan that cannot be selected may hold a NULL in any of those;
    /// compiling it reports what is wrong.
    fn nullability(&self) -> Vec<bool> {
        let declared_nullability = self.table.declared_nullability();
        if declared_nullability.iter().all(|is_nullable| !is_nullable) {
            return declared_nullability;
        }
        match self.load_scan_selection() {
            Ok(selection) => selection.nullability.clone(),
            Err(_) => declared_nullability,
        }
    }

    fn clone_box(&self) -> Box<dyn BoundTable> {
        Box::new(self.clone())
    }

    fn materialize(
        &self,
        input: RecordBatchOperatorSpec,
        projection: Projection,
    ) -> CatalogResult<RecordBatchOperatorSpec> {
        // A row reference is a position in the *scanning* view's flat row-group
        // list, so this has to build the identical view: same bound version,
        // same file selection, and the same stats pruning
        // [`compile_scan`](BoundTable::compile_scan) applies. Re-reading from a
        // view that kept even one row group the scan dropped shifts every later
        // index and silently returns another row group's rows.
        Ok(materialize(input, self.load_pruned_parquet()?, projection))
    }

    fn pushdown_filter(&mut self, filter: Expression) -> CatalogResult<bool> {
        // Just record it: pruning happens when the scan is selected. The
        // upstream `Filter` is kept (`Ok(false)`), so pruning only excludes
        // work and never decides which rows the query returns.
        self.filters.push(filter);
        // What was selected for fewer filters is not this binding's view; it
        // stays the view of the clones made before this filter.
        self.cached_scan_selection = Arc::default();

        Ok(false)
    }

    fn column_min_max(&self, column: usize) -> Option<(Scalar<ArrayRef>, Scalar<ArrayRef>)> {
        // Only sound for the whole, unfiltered table: a pushed-down filter
        // means the scan this binding stands for excludes rows.
        if !self.is_unfiltered() {
            return None;
        }
        // Exact extrema come from the row groups a scan would read; a view
        // that cannot be selected means "scan", which reports what is wrong.
        self.load_pruned_parquet().ok()?.column_min_max(column)
    }

    fn row_count(&self) -> CatalogResult<Option<i64>> {
        // Only sound for the whole, unfiltered table: a pushed-down filter
        // means the scan this binding stands for excludes rows.
        if !self.is_unfiltered() {
            return Ok(None);
        }
        if let Some(rows) = self.table.count_rows() {
            return Ok(Some(rows));
        }
        // A table whose metadata does not count its rows is counted from
        // the row groups a scan would read where the pool's caches, which a
        // worker reaches, hold every deleted row still to be read. A view
        // that cannot be selected means "scan", which reports what is wrong.
        let Ok(row_groups) = self.load_pruned_parquet() else {
            return Ok(None);
        };
        // The worker's answer is the count, or that a file's deleted rows
        // are not all cached. A dataflow that fails has neither, and fails
        // the query.
        self.dispatcher
            .run_on_worker(move || row_groups.count_live_rows_without_reading())
            .map_err(|error| CatalogError::Other(Box::new(error)))
    }

    fn estimate_row_count(&self) -> Option<u64> {
        // A planning estimate wants the base table's full size: pushed
        // predicates deliberately don't apply, since the cost model accounts
        // for filter selectivity itself.
        self.table.estimate_row_count()
    }
}
