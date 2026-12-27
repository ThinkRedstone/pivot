//! Metadata types that describe Parquet row groups and their column chunks.
//!
//! These structs sit between the raw Parquet file metadata and the rest of the
//! query engine. [`RowGroupMetadata`] captures the static, file-level
//! information for a single row group (offsets, sizes, schema), while
//! [`QueryRowGroupMetadata`] augments it with per-query state such as the set
//! of row indices that survived predicate filtering. [`ColumnChunkMeta`] holds
//! the byte-level layout of an individual column chunk needed by the
//! decompressor to locate pages on disk.

use crate::thrift::general::CompressionCodec;
use crate::types::deletes::DataFileDeletes;
use crate::types::deletion_bitmap::DeletionBitmap;
use crate::types::leaves::{plan_leaves, resolve_output_reads};
use crate::types::page_locations::{LeafPages, PageLocation};
use crate::types::table::ParquetTable;
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, ArrowNativeTypeOp, Scalar, downcast_primitive_array};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, SchemaRef};
use dispatch::Projection;
use dispatch::io::OpenFile;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// One entry per leaf in column-chunk order, shared by every row group in the
/// file. Each leaf holds one bound array indexed by file-local row-group index.
pub(crate) type FileStatistics = Vec<Option<FileLeafStatistics>>;

/// One leaf column's statistics across a file's row groups. Every field is
/// indexed by file-local row group position.
pub(crate) struct FileLeafStatistics {
    /// Lower bounds, one element per row group, null where a row group recorded
    /// none. `None` when the leaf's Arrow type has no decodable bound, which
    /// simply leaves it out of range pruning.
    pub(crate) min: Option<ArrayRef>,
    /// Upper bounds, on the same terms as `min`.
    pub(crate) max: Option<ArrayRef>,
    /// Whether each row group's lower bound is a value the row group really
    /// holds, rather than only a bound below every value.
    pub(crate) min_is_exact: Vec<bool>,
    /// Whether each row group's upper bound is exact, on the same terms.
    pub(crate) max_is_exact: Vec<bool>,
    pub(crate) null_counts: Vec<Option<i64>>,
    pub(crate) distinct_counts: Vec<Option<i64>>,
    /// How many values are NaN; empty for a leaf that is not floating-point.
    pub(crate) nan_counts: Vec<Option<i64>>,
}

/// One row group's view of its file's statistics for a single leaf. Bounds come
/// out as single-value [`Scalar<ArrayRef>`], the shape the planner uses for SQL
/// constants, so a pushdown predicate compares a query constant against them
/// without further conversion.
pub struct ColumnStatistics<'a> {
    row_group: usize,
    min: Option<&'a ArrayRef>,
    max: Option<&'a ArrayRef>,
    min_is_exact: bool,
    max_is_exact: bool,
    pub null_count: Option<i64>,
    pub distinct_count: Option<i64>,
    /// How many of a floating-point leaf's values are NaN, which the bounds may
    /// leave out. `None` where the writer did not count them.
    pub nan_count: Option<i64>,
}

impl<'a> ColumnStatistics<'a> {
    /// This row group's lower bound, or `None` where the writer recorded none
    /// (an all-null column, or statistics omitted). A present bound is valid but
    /// may be conservative rather than the true extremum.
    pub fn min(&self) -> Option<Scalar<ArrayRef>> {
        self.bound(self.min)
    }

    /// This row group's upper bound, on the same terms as [`Self::min`].
    pub fn max(&self) -> Option<Scalar<ArrayRef>> {
        self.bound(self.max)
    }

    /// This row group's smallest value, or `None` where the lower bound is
    /// missing or only bounds the values from below.
    pub fn exact_min(&self) -> Option<Scalar<ArrayRef>> {
        self.min().filter(|_| self.min_is_exact)
    }

    /// This row group's largest value, on the same terms as [`Self::exact_min`].
    pub fn exact_max(&self) -> Option<Scalar<ArrayRef>> {
        self.max().filter(|_| self.max_is_exact)
    }

    /// How this row group's lower and upper bound each order against
    /// `constant`, a single value. The bounds are read in place from the file's
    /// columns of bounds. `None` where a bound is missing, the constant is null,
    /// or the bounds are not fixed-width values, strings or binary values of the
    /// constant's type.
    pub fn order_bounds_against(
        &self,
        constant: &dyn Array,
    ) -> Option<(std::cmp::Ordering, std::cmp::Ordering)> {
        if constant.is_null(0) {
            return None;
        }
        Some((
            self.order_bound_against(self.min?.as_ref(), constant)?,
            self.order_bound_against(self.max?.as_ref(), constant)?,
        ))
    }

    /// How this row group's value in a leaf's column of bounds orders against
    /// `constant`.
    fn order_bound_against(
        &self,
        bounds: &dyn Array,
        constant: &dyn Array,
    ) -> Option<std::cmp::Ordering> {
        if bounds.is_null(self.row_group) || bounds.data_type() != constant.data_type() {
            return None;
        }
        downcast_primitive_array!(
            (bounds, constant) => {
                Some(bounds.value(self.row_group).compare(constant.value(0)))
            }
            // Strings and binary values order by their bytes.
            (DataType::Utf8View, DataType::Utf8View) => Some(
                bounds.as_string_view().value(self.row_group).as_bytes()
                    .cmp(constant.as_string_view().value(0).as_bytes()),
            ),
            (DataType::Utf8, DataType::Utf8) => Some(
                bounds.as_string::<i32>().value(self.row_group).as_bytes()
                    .cmp(constant.as_string::<i32>().value(0).as_bytes()),
            ),
            (DataType::BinaryView, DataType::BinaryView) => Some(
                bounds.as_binary_view().value(self.row_group)
                    .cmp(constant.as_binary_view().value(0)),
            ),
            (DataType::Binary, DataType::Binary) => Some(
                bounds.as_binary::<i32>().value(self.row_group)
                    .cmp(constant.as_binary::<i32>().value(0)),
            ),
            _ => None
        )
    }

    /// Slice this row group's own value out of a leaf's column of bounds.
    fn bound(&self, column: Option<&'a ArrayRef>) -> Option<Scalar<ArrayRef>> {
        let column = column?;
        (!column.is_null(self.row_group)).then(|| Scalar::new(column.slice(self.row_group, 1)))
    }
}

/// Byte-level layout of a single column chunk within a row group.
///
/// Used by the decompressor to seek directly to the dictionary and data pages
/// on disk without re-parsing Parquet footer metadata at read time.
#[derive(Clone)]
pub struct ColumnChunkMeta {
    /// Compression codec of every page in this chunk, from the footer. Whether
    /// the engine can decompress it is checked when a page is actually read,
    /// so a chunk in an unsupported codec is fine as long as row-group pruning
    /// or the projection keeps its pages from being decoded.
    pub codec: CompressionCodec,
    /// Offset of the dictionary page, if the column uses dictionary encoding.
    pub dictionary_page_offset: Option<i64>,
    /// Offset of the first data page.
    pub data_page_offset: i64,
    /// Total size of all compressed pages in this column chunk (bytes).
    pub total_compressed_size: i64,
    /// What those pages hold decoded (bytes), before compression.
    pub total_uncompressed_size: i64,
    /// Maximum definition level for this column (indicates nesting / nullability depth).
    pub max_def_level: i16,
    /// The chunk's Parquet physical type id, disambiguating storages that
    /// share an arrow type (e.g. a decimal chunk may be INT32, INT64, or
    /// FIXED_LEN_BYTE_ARRAY).
    pub physical_type: i32,
    /// The schema's `type_length` for a FIXED_LEN_BYTE_ARRAY leaf: the byte
    /// width of each value.
    pub fixed_len_byte_width: Option<i32>,
    /// True when this chunk has a dictionary page and every one of its data
    /// pages is dictionary-encoded (per the footer's `encoding_stats`). Only
    /// then is it sound to prune the whole row group when the dictionary does
    /// not contain a pushed-down equality constant — otherwise a non-dictionary
    /// data page could hold a matching value absent from the dictionary.
    pub data_pages_all_dictionary: bool,
    /// True for a leaf the file has no chunk for: a declared column the file
    /// predates (see [`ColumnResolution::ByFieldId`]). Nothing is read for it;
    /// every row decodes as NULL.
    ///
    /// [`ColumnResolution::ByFieldId`]: crate::ColumnResolution::ByFieldId
    pub absent: bool,
    /// Range in the file's page location array for this column chunk.
    /// Empty when the chunk has no offset index.
    pub pages: Range<u32>,
}

impl ColumnChunkMeta {
    /// The chunk of a leaf the file has no chunk for. Its layout fields are
    /// placeholders: no reader dereferences them, because the leaf is never
    /// fetched. `max_def_level` is one, the level of an optional leaf, since an
    /// absent column is nullable by construction.
    pub fn absent() -> Self {
        Self {
            codec: CompressionCodec::UNCOMPRESSED,
            dictionary_page_offset: None,
            data_page_offset: 0,
            total_compressed_size: 0,
            total_uncompressed_size: 0,
            max_def_level: 1,
            physical_type: 0,
            fixed_len_byte_width: None,
            data_pages_all_dictionary: false,
            absent: true,
            pages: 0..0,
        }
    }
}

/// Static, file-level metadata for a single Parquet row group.
///
/// One instance exists per row group across all files that make up a
/// [`ParquetTable`]. It is cheaply shared (`Arc`) because multiple concurrent
/// queries may reference the same row group.
#[derive(Clone)]
pub struct RowGroupMetadata {
    /// The open file holding this row group's bytes (local file or remote
    /// object) — what the fetcher reads from and the compressed cache keys on.
    pub open_file: OpenFile,
    /// Arrow schema describing the columns in this row group.
    pub schema: SchemaRef,
    /// Per-column-chunk byte layout (offsets and sizes).
    pub columns: Vec<ColumnChunkMeta>,
    /// The whole file's statistics, shared by every row group in it and read at
    /// this row group's `file_row_group_idx`.
    pub(crate) statistics: Arc<FileStatistics>,
    /// Data pages shared by all row groups in this file. Each column
    /// chunk stores its own range in this array.
    pub(crate) page_locations: Arc<[PageLocation]>,
    /// Total number of rows in this row group, deleted ones included.
    pub num_rows: i64,
    /// The position in the file of this row group's first row: how many rows
    /// the row groups before it hold.
    pub file_row_offset: u64,
    /// How many rows the file holds in all its row groups, deleted ones
    /// included.
    pub file_row_count: u64,
    /// Where the rows a table format's row-level deletes removed from the
    /// file are stored, shared by every row group of the file; `None` for a
    /// row group of a file with none. The file still holds the rows: a scan
    /// reads their positions when it reaches the file, decodes the rows and
    /// drops them before a batch leaves the decoder, and a bound read from
    /// the footer is no bound of a row group that may hold any.
    pub deletes: Option<Arc<DataFileDeletes>>,
    /// Index of this row group within its Parquet file. Note that this should
    /// not be conflated with the row group's *global* index, which is simply
    /// its position in the table's flat `row_groups` list.
    pub file_row_group_idx: usize,
    /// How many of this row group's pages are currently resident in the
    /// decompressed cache. The cache itself maintains it (a clone rides on every
    /// cached page, incremented on insert and decremented when the page leaves);
    /// the scan feed reads it to hand out cache-covered row groups first, so a
    /// repeated scan consumes what's already decompressed before its own churn
    /// can evict it.
    pub live_decompressed_pages: Arc<AtomicUsize>,
}

impl RowGroupMetadata {
    /// Pages in file order for this leaf. Missing chunks and chunks
    /// without an offset index return an empty slice.
    pub fn list_pages(&self, leaf: usize) -> &[PageLocation] {
        let pages = &self.columns[leaf].pages;
        &self.page_locations[pages.start as usize..pages.end as usize]
    }

    /// How a scan's custom stats name this row group in a query's live
    /// stats: where its file is (see
    /// [`OpenFile::location`](dispatch::io::OpenFile::location)) and its
    /// index within that file.
    pub fn describe_for_live_stats(&self) -> serde_json::Value {
        serde_json::json!({
            "file": self.open_file.location(),
            "row_group": self.file_row_group_idx,
        })
    }

    /// This row group's rows as positions in the file.
    pub fn file_positions(&self) -> Range<u64> {
        self.file_row_offset..self.file_row_offset + self.num_rows as u64
    }

    /// This row group's statistics for the top-level column `column`, if the
    /// file recorded any for it. Chunks are per leaf, so the column is resolved
    /// to its first leaf. Callers that need a nested field's statistics resolve
    /// that field to its own leaf instead.
    pub fn column_statistics(&self, column: usize) -> Option<ColumnStatistics<'_>> {
        self.leaf_statistics(super::leaves::first_leaf(self.schema.fields(), column))
    }

    /// Whether the top-level column `column` can hold a NULL in this row group.
    /// A `REQUIRED` column cannot; an `OPTIONAL` one (writers like DuckDB mark
    /// every column `OPTIONAL` even when no value is ever NULL) is refined by
    /// the chunk's `null_count` statistic when the schema is flat enough to map
    /// fields to leaves. Nested fields (a shredded variant) span several leaves,
    /// so the field-to-chunk mapping does not hold and the answer stays
    /// conservative.
    pub fn column_may_hold_nulls(&self, column: usize) -> bool {
        if !self.schema.field(column).is_nullable() {
            return false;
        }
        if self.columns.len() != self.schema.fields().len() {
            return true;
        }
        self.leaf_statistics(column)
            .and_then(|stats| stats.null_count)
            .is_none_or(|null_count| null_count > 0)
    }

    /// This row group's statistics for the chunk at `leaf`, a raw column-chunk
    /// index. For pruning by a leaf that isn't a column's first (a shredded
    /// variant path's typed leaf); resolve the index against this row group's
    /// own schema, since leaf positions differ per file.
    ///
    /// `None` means the file recorded nothing for that leaf in any of its row
    /// groups. A leaf the file records elsewhere but not here comes back with
    /// every field empty, which reads the same to every caller.
    pub fn leaf_statistics(&self, leaf: usize) -> Option<ColumnStatistics<'_>> {
        let leaf = self.statistics.get(leaf)?.as_ref()?;
        Some(ColumnStatistics {
            row_group: self.file_row_group_idx,
            min: leaf.min.as_ref(),
            max: leaf.max.as_ref(),
            min_is_exact: leaf.min_is_exact[self.file_row_group_idx],
            max_is_exact: leaf.max_is_exact[self.file_row_group_idx],
            null_count: leaf.null_counts[self.file_row_group_idx],
            distinct_count: leaf.distinct_counts[self.file_row_group_idx],
            nan_count: leaf
                .nan_counts
                .get(self.file_row_group_idx)
                .copied()
                .flatten(),
        })
    }
}

/// Which rows of a row group are read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowSelection {
    /// Every row of the row group.
    All,
    /// Contiguous input positions within the row group, excluding the end.
    Range(Range<u32>),
    /// The sorted row indices that survived predicate evaluation, shared
    /// by every page and range of the row group.
    Indices(Arc<[u32]>),
}

/// One allocation per read, shared by its pages and decode ranges.
/// A second read of the same row group gets independent state.
#[derive(Default)]
struct ReadRequest {
    /// A dictionary ruled out the request, so decompression can stop.
    pruned: AtomicBool,
    /// The cutter has emitted the last range or pruned the request.
    closed: AtomicBool,
}

/// What a read of a row group knows of the rows deleted from its file.
#[derive(Clone)]
enum DeletedRows {
    /// None of the rows read is deleted.
    None,
    /// The file's deleted positions are still to be read.
    Unread,
    /// The file's deleted positions, all read.
    Read(Arc<DeletionBitmap>),
    /// The file's deleted positions are still to be read and stay so: how
    /// many of the row group's rows count as live is known, and which rows
    /// they are is not.
    Counted { live_rows: u64 },
}

/// Row-group metadata augmented with per-query filtering state.
///
/// Wraps a shared [`RowGroupMetadata`] and the [`RowSelection`] describing
/// which of the row group's rows are read through it.
#[derive(Clone)]
pub struct QueryRowGroupMetadata {
    /// The underlying static row-group metadata.
    pub row_group_metadata: Arc<RowGroupMetadata>,
    /// The rows read through this metadata.
    selection: RowSelection,
    /// The table columns read through this metadata.
    projection: Arc<Projection>,
    /// The rows deleted from the file, held for as long as the row group is
    /// read.
    deleted_rows: DeletedRows,
    /// The row group's global index — its position in the table's flat
    /// `row_groups` list, which is how the materializer addresses it back.
    /// A row group of a delete file holds the delete file's id here, which
    /// the stage that collects its positions looks the delete file up by.
    pub row_group_index: usize,
    /// Position in the producer's request queue when reads share a release order.
    /// Ordinary scans have no release order and ignore this field.
    pub(crate) request_number: usize,
    request: Arc<ReadRequest>,
}

impl QueryRowGroupMetadata {
    /// Read the projected columns and selected rows of row group `index`.
    /// A read of every row or of a range of rows of a file with deletes
    /// [awaits its deleted positions](Self::awaits_deleted_rows). A
    /// selection of row indices is of rows that already passed a read of
    /// every row, so none of them is deleted.
    pub fn new(
        table: &ParquetTable,
        index: usize,
        selection: RowSelection,
        projection: Arc<Projection>,
    ) -> Self {
        let row_group_metadata = table.row_groups[index].clone();
        let deleted_rows = match (&row_group_metadata.deletes, &selection) {
            (None, _) | (_, RowSelection::Indices(_)) => DeletedRows::None,
            (Some(_), RowSelection::All | RowSelection::Range(_)) => DeletedRows::Unread,
        };
        Self {
            row_group_metadata,
            selection,
            projection,
            deleted_rows,
            row_group_index: index,
            request_number: 0,
            request: Arc::default(),
        }
    }

    /// Identifies a read while it is alive. All clones share the allocation.
    /// The cutter and decoder each hold a clone for as long as they use the
    /// ID, so a reused address can never match an earlier read.
    pub(crate) fn request_id(&self) -> usize {
        Arc::as_ptr(&self.request).addr()
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.request.closed.load(Ordering::Relaxed)
    }

    pub(crate) fn mark_closed(&self) {
        self.request.closed.store(true, Ordering::Relaxed);
    }

    /// Whether the positions deleted from this row group's file are still to
    /// be read before its rows are.
    pub fn awaits_deleted_rows(&self) -> bool {
        matches!(self.deleted_rows, DeletedRows::Unread)
    }

    /// This row group, which awaits its file's deleted positions, as one
    /// that emits `live_rows` rows with none of those positions read: for a
    /// scan that emits no column and is not asked which rows it emits.
    pub fn with_counted_live_rows(mut self, live_rows: u64) -> Self {
        assert!(
            self.awaits_deleted_rows(),
            "a row group's live rows are counted in place of reading its file's deleted positions"
        );
        self.deleted_rows = DeletedRows::Counted { live_rows };
        self
    }

    /// Hold `deleted`, every position deleted from this row group's file,
    /// for as long as the row group is read. A row group none of them falls
    /// in holds nothing.
    pub fn hold_deleted_rows(&mut self, deleted: &Arc<DeletionBitmap>) {
        self.deleted_rows = if deleted.any_deleted_in(self.row_group_metadata.file_positions()) {
            DeletedRows::Read(deleted.clone())
        } else {
            DeletedRows::None
        };
    }

    /// The deleted positions of the file, when any may fall in this row
    /// group.
    fn deleted_positions(&self) -> Option<&DeletionBitmap> {
        match &self.deleted_rows {
            DeletedRows::None => None,
            DeletedRows::Read(deleted) => Some(deleted),
            DeletedRows::Unread => {
                panic!("a row group's rows are read once its file's deleted positions are")
            }
            DeletedRows::Counted { .. } => {
                panic!("which rows of a row group are deleted is not known where they are counted")
            }
        }
    }

    /// Whether any of the file's deleted positions may fall in this row
    /// group.
    pub fn may_hold_deleted_rows(&self) -> bool {
        self.deleted_positions().is_some()
    }

    /// How many of this row group's rows a scan returns: those not deleted.
    pub fn live_rows(&self) -> i64 {
        if let DeletedRows::Counted { live_rows } = self.deleted_rows {
            return live_rows as i64;
        }
        self.num_rows() - self.count_deleted_in(0..self.num_rows() as u32) as i64
    }

    /// How many of this row group's `rows` are deleted.
    fn count_deleted_in(&self, rows: Range<u32>) -> u64 {
        self.deleted_positions().map_or(0, |deleted| {
            deleted.count_deleted_in(self.file_positions_of(rows))
        })
    }

    /// The deleted rows among this row group's `rows`, ascending.
    pub fn deleted_rows_in(&self, rows: Range<u32>) -> impl Iterator<Item = u32> + '_ {
        let file_row_offset = self.row_group_metadata.file_row_offset;
        let positions = self.file_positions_of(rows);
        self.deleted_positions()
            .into_iter()
            .flat_map(move |deleted| deleted.list_deleted_in(positions.clone()))
            .map(move |position| (position - file_row_offset) as u32)
    }

    /// One bit per row of this row group's `rows`, set for the rows left
    /// live, when any of them is deleted.
    pub fn live_rows_in(&self, rows: Range<u32>) -> Option<BooleanBuffer> {
        let positions = self.file_positions_of(rows);
        self.deleted_positions()
            .and_then(|deleted| deleted.live_rows_in(positions))
    }

    /// This row group's `rows` as positions in the file.
    fn file_positions_of(&self, rows: Range<u32>) -> Range<u64> {
        debug_assert!(rows.end as i64 <= self.num_rows());
        let file_row_offset = self.row_group_metadata.file_row_offset;
        file_row_offset + rows.start as u64..file_row_offset + rows.end as u64
    }

    /// The rows read through this metadata.
    pub fn selection(&self) -> &RowSelection {
        &self.selection
    }

    /// The table columns read through this metadata.
    pub fn projection(&self) -> &Arc<Projection> {
        &self.projection
    }

    /// Whether this row group has been pruned (no row can match a pushed-down
    /// predicate), so its remaining pages need not be decompressed or decoded.
    pub fn is_pruned(&self) -> bool {
        self.request.pruned.load(Ordering::Relaxed)
    }

    /// Mark this row group pruned. Visible (best-effort) to every page sharing
    /// this metadata — in particular to the decompressor handling later pages.
    pub fn mark_pruned(&self) {
        self.request.pruned.store(true, Ordering::Relaxed);
    }

    /// Get the corresponding RowGroupMetadata from the table
    pub fn get_metadata(&self) -> &RowGroupMetadata {
        &self.row_group_metadata
    }

    pub fn num_rows(&self) -> i64 {
        self.row_group_metadata.num_rows
    }

    pub fn columns(&self) -> &[ColumnChunkMeta] {
        &self.row_group_metadata.columns
    }

    pub fn index(&self) -> usize {
        self.row_group_index
    }

    /// Distinct file leaf indices in the order the reader fetches them.
    pub fn projected_leaves(&self) -> Vec<usize> {
        let fields = self.get_metadata().schema.fields();
        let reads = resolve_output_reads(fields, self, self.projection());
        plan_leaves(&reads).file_leaves
    }

    /// With an offset index a contiguous selection only needs the pages
    /// it overlaps. Otherwise read the full chunk and filter in the indexer.
    pub fn selected_pages(&self, leaf: usize) -> Option<LeafPages> {
        match self.selection() {
            RowSelection::Range(rows) => LeafPages::for_rows(self.get_metadata(), leaf, rows),
            _ => None,
        }
    }

    /// The compressed bytes of the chunks a read of the projection fetches.
    /// A nested column counts every leaf chunk under it, and a pushed
    /// extract counts the leaves it reads.
    pub fn compute_projected_bytes(&self) -> usize {
        self.projected_leaves()
            .iter()
            .map(|&leaf| match self.selected_pages(leaf) {
                Some(pages) => pages.file_ranges().map(|range| range.len).sum(),
                None => self.columns()[leaf].total_compressed_size as usize,
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::read_bitmap_of;
    use arrow_schema::{DataType, Field, Fields, Schema};

    fn chunk_of(total_compressed_size: i64) -> ColumnChunkMeta {
        ColumnChunkMeta {
            codec: CompressionCodec::SNAPPY,
            dictionary_page_offset: None,
            data_page_offset: 0,
            total_compressed_size,
            total_uncompressed_size: total_compressed_size,
            max_def_level: 0,
            physical_type: 0,
            fixed_len_byte_width: None,
            data_pages_all_dictionary: false,
            absent: false,
            pages: 0..0,
        }
    }

    #[test]
    fn projected_bytes_count_the_leaf_chunks_of_the_projected_columns() {
        let point = Fields::from(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, false),
        ]);
        let table = ParquetTable::new(vec![Arc::new(RowGroupMetadata {
            schema: Arc::new(Schema::new(vec![
                Field::new("point", DataType::Struct(point), false),
                Field::new("label", DataType::Int64, false),
            ])),
            columns: vec![chunk_of(10), chunk_of(20), chunk_of(300)],
            ..(*crate::test_utils::dummy_row_group()).clone()
        })]);
        let point = Arc::new(Projection::columns([0]));
        let label = Arc::new(Projection::columns([1]));
        let read_of_point = QueryRowGroupMetadata::new(&table, 0, RowSelection::All, point);
        let read_of_label = QueryRowGroupMetadata::new(&table, 0, RowSelection::All, label);

        let point_bytes = read_of_point.compute_projected_bytes();
        let label_bytes = read_of_label.compute_projected_bytes();

        assert_eq!(point_bytes, 30);
        assert_eq!(label_bytes, 300);
    }

    #[test]
    fn a_row_group_starting_inside_a_word_sees_only_its_own_deleted_rows() {
        let table = ParquetTable::new(vec![Arc::new(RowGroupMetadata {
            num_rows: 6,
            file_row_offset: 62,
            file_row_count: 68,
            ..(*crate::test_utils::dummy_row_group()).clone()
        })]);
        let mut row_group = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let deleted_from_file = read_bitmap_of(&[61, 63, 65, 68].into_iter().collect());
        row_group.hold_deleted_rows(&Arc::new(deleted_from_file));

        let deleted: Vec<u32> = row_group.deleted_rows_in(0..6).collect();
        let live = row_group.live_rows_in(0..6).unwrap();

        assert_eq!(deleted, vec![1, 3]);
        assert_eq!(row_group.live_rows(), 4);
        assert_eq!(row_group.count_deleted_in(2..6), 1);
        assert_eq!(
            (0..6).map(|row| live.value(row)).collect::<Vec<_>>(),
            [true, false, true, false, true, true]
        );
    }
}
