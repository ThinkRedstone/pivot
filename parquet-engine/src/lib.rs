//! The Parquet engine: two separate dataflow pipelines over the same files.
//!
//! - [`reading`] — the per-query scan: fetch a table's projected column chunks
//!   over the ring, index, decompress, and decode them into record batches.
//! - [`writing`] — the encode pipeline: partition record batches into files,
//!   encode each column chunk, and assemble the Parquet bytes (shared by
//!   compaction and SQL `INSERT`).
//! - [`metadata`] — the table load, run once at `CREATE`/`ATTACH`: read every
//!   file's *footer* into the [`ParquetTable`] whose row groups all later scans
//!   reuse.
//!
//! [`types`] (the table, row-group metadata, pages, requests), [`pushdown`]
//! (static filter pushdown shared by catalog and external bindings),
//! [`table_binding`] (the binding of a query to a catalog table kept in
//! Parquet files, shared by the datastores), and
//! [`row_group_stats`] (min/max elimination shared by static and dynamic
//! filters) are common to both.

#![allow(rustdoc::private_intra_doc_links)]

/// Map a Parquet-stage error (thrift parse / decompress / decode) onto
/// dispatch's generic operator error, so an operator's `?` converts into
/// `dispatch::UnaryResult` now that the pipeline lives outside dispatch.
pub fn op_err(e: impl std::error::Error + Send + Sync + 'static) -> dispatch::UnaryError {
    dispatch::UnaryError::Operator(Box::new(e))
}

/// How many HTTP reads the metadata fetcher keeps in flight per worker before
/// admitting the next file. The effective concurrency against object storage
/// is this times the worker count, so for a table of many small files
/// (round-trip bound) raising it can hide more latency. Tunable via
/// `PIVOT_HTTP_READAHEAD`; resolved once.
pub(crate) fn http_readahead() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| dispatch::env::get_env_var_with_default("PIVOT_HTTP_READAHEAD", 64))
}

/// The arrow field-metadata key under which a field declares the Parquet field
/// id its schema element is written with. The spelling arrow-rs and every other
/// Parquet writer use, so a schema built for one writer carries over to this
/// one. A table format that resolves columns by id (Iceberg) stamps it on
/// every field it writes.
pub const PARQUET_FIELD_ID_METADATA_KEY: &str = "PARQUET:field_id";

mod external;
/// One data file as a table's metadata tracks it, and the file-level pruning
/// a query's pushed predicates do before any footer is read.
pub mod file_entry;
pub use external::bind_read_parquet;

pub(crate) mod reading;
pub use reading::scan_live_stats;
pub use reading::{
    ColumnDecoderError, DecodeRange, DecoderFactory, DecompressorError, DecompressorFactory,
    InMemoryInjectorFactory, IndexerFactory, MaterializerFactory, RangeCutterFactory,
    RowGroupFetcherFactory, ScanEqualityPredicate, WorkerAllocator, materialize, table_input,
    table_input_with_filter, table_input_with_filter_and_eq_predicates,
};

pub mod writing;
pub use writing::aggregate_file_stats;

mod metadata;
pub use metadata::{FileRowGroups, create_load_and_stage_spec};
pub use metadata::{
    estimate_footer_heap_bytes, file_row_groups_from_metadata, load_file_row_groups,
    measure_allocation, measure_shared_allocation,
};

mod pushdown;
mod table_binding;
pub use pushdown::{PushedPredicate, equality_predicates};
pub use table_binding::{ParquetBackedTable, ParquetTableBinding, ScanSelection};

mod row_group_stats;
pub use row_group_stats::{
    RowGroupFilter, ScanOrder, bounds_eliminate, row_group_eliminated, scan_order_from,
};

pub mod thrift;

pub(crate) mod types;
pub use types::arrow_map::{
    DECIMAL_FIXED_LEN, DecimalWriteStorage, LeafAnnotation, arrow_to_annotation,
    arrow_to_parquet_physical, decimal_write_storage,
};
pub use types::columns::{ColumnResolution, TableColumns};
pub use types::deletes::{
    CheckDeletedPositions, CollectDeletedPositions, DataFileDeletes, DeleteError, DeleteFile,
    DeletedPositionsBlob,
};
pub use types::deletion_bitmap::{
    CheckedRoaringBitmap, DeletionBitmap, DeletionBitmapError, PositionOutsideFile,
};
pub use types::deletion_bitmap_builder::DeletionBitmapBuilder;
pub use types::leaves::{
    ShreddedScalarPath, first_leaf, leaf_count, leaf_fields, variant_shredded_leaves,
    variant_value_leaf_is_semantically_null,
};
pub use types::metadata::{
    ColumnStatistics, QueryRowGroupMetadata, RowGroupMetadata, RowSelection,
};
pub use types::page::{CompressedPage, DecompressedPage};
pub use types::page_locations::LeafPages;
pub use types::requests::RowGroupBuffer;
pub use types::table::{
    Error as ParquetTableError, ParquetTable, is_variant_field, variant_extension_metadata,
};

mod sort_value;
pub use sort_value::{BoundSide, SortValue, widen_single_precision};

mod values;
pub use values::{
    FileStats, PartitionValues, pivot_scalar, scalar_equal, scalar_values_equal,
    scalar_values_from_row,
};

#[cfg(test)]
pub(crate) mod test_utils {
    use crate::types::deletes::{DataFileDeletes, DeletedPositionsBlob};
    use crate::types::deletion_bitmap::{CheckedRoaringBitmap, DeletionBitmap};
    use crate::types::deletion_bitmap_builder::RoaringEncoding;
    use crate::types::metadata::{QueryRowGroupMetadata, RowGroupMetadata, RowSelection};
    use crate::types::table::ParquetTable;
    use arrow_schema::Schema;
    use bytes::Bytes;
    use dispatch::io::{FileRange, LocalFile, OpenFile};
    use object_storage::{DataFile, FileSlice};
    use roaring::RoaringTreemap;
    use std::sync::Arc;

    pub fn dummy_row_group() -> Arc<RowGroupMetadata> {
        Arc::new(RowGroupMetadata {
            open_file: OpenFile::Local(
                LocalFile::new(
                    std::fs::File::open("/dev/null").unwrap(),
                    std::path::Path::new("/dev/null"),
                )
                .unwrap(),
            ),
            schema: Arc::new(Schema::empty()),
            columns: vec![],
            statistics: Arc::default(),
            num_rows: 0,
            file_row_offset: 0,
            file_row_count: 0,
            deletes: None,
            file_row_group_idx: 0,
            page_locations: Arc::from([]),
            live_decompressed_pages: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    /// The bitmap that reads `bytes`, a roaring bitmap held in one piece.
    pub fn read_bitmap_bytes(bytes: Vec<u8>) -> DeletionBitmap {
        DeletionBitmap::from_laid_out_pieces(vec![Bytes::from(bytes)])
    }

    /// The bitmap of `positions`, read from the bytes they serialize to.
    pub fn read_bitmap_of(positions: &RoaringTreemap) -> DeletionBitmap {
        let mut bytes = Vec::new();
        positions.serialize_into(&mut bytes).unwrap();
        read_bitmap_bytes(bytes)
    }

    /// The bitmap `encoding` writes, read from its bytes held in one piece.
    pub fn read_encoding(encoding: &RoaringEncoding) -> DeletionBitmap {
        let mut bytes = Vec::with_capacity(encoding.count_bytes());
        encoding.write(|piece| bytes.extend_from_slice(piece));
        read_bitmap_bytes(bytes)
    }

    /// `row_group` holding `deleted`, rows by their position in it, as the
    /// rows deleted from its file: a row group as a scan hands it on once
    /// it has the file's deleted rows.
    pub fn hold_deleted_rows(
        mut row_group: QueryRowGroupMetadata,
        deleted: &[u32],
    ) -> QueryRowGroupMetadata {
        let file_row_offset = row_group.get_metadata().file_row_offset;
        let positions = deleted.iter().map(|row| file_row_offset + *row as u64);
        row_group.hold_deleted_rows(&Arc::new(read_bitmap_of(&positions.collect())));
        row_group
    }

    /// The deletes of a file whose deleted positions are stored in a blob
    /// that opens as no position.
    pub fn build_unread_deletes() -> Arc<DataFileDeletes> {
        let blob = DeletedPositionsBlob {
            slice: FileSlice {
                file: DataFile::local("deleted.bin".into(), 8),
                range: FileRange::new(0, 8),
            },
            check: Arc::new(|_, row_count| {
                let mut bytes = Vec::new();
                RoaringTreemap::new().serialize_into(&mut bytes).unwrap();
                let vector = 0..bytes.len();
                Ok(CheckedRoaringBitmap::check(
                    &[Bytes::from(bytes)],
                    vector,
                    row_count,
                )?)
            }),
            deleted_row_count: 0,
        };
        Arc::new(DataFileDeletes::Blob(blob))
    }

    pub fn dummy_metadata(selection: RowSelection) -> QueryRowGroupMetadata {
        let table = ParquetTable::new(vec![dummy_row_group()]);
        first_row_group_metadata(&table, selection)
    }

    /// The metadata for reading every column of the `selection` of the
    /// first row group of `table`.
    pub fn first_row_group_metadata(
        table: &ParquetTable,
        selection: RowSelection,
    ) -> QueryRowGroupMetadata {
        let every_column = Arc::new(dispatch::Projection::all_from_schema(table.schema()));
        QueryRowGroupMetadata::new(table, 0, selection, every_column)
    }
}
