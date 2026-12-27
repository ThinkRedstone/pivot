//! Rows a table format's row-level deletes removed from a file: marked on
//! the row groups read from its footer, read by the scan, kept for the
//! scans after it, and left out of what a scan returns.

use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt32Type};
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, RunArray, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use dispatch::memory::{RingCache, Segment};
use dispatch::{DataFlowDispatcher, Dispatch, Projection, RecordBatchOperatorSpec};
use object_storage::{DataFile, FileRef, FileSlice, ObjectPath};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet_engine::{
    CheckedRoaringBitmap, DataFileDeletes, DeleteFile, DeletedPositionsBlob, FileRowGroups,
    ParquetTable, RowGroupFilter, ScanOrder, TableColumns, table_input, table_input_with_filter,
    table_input_with_filter_and_eq_predicates,
};
use planner::catalog::Column;
use planner::types::Type;
use roaring::RoaringTreemap;
use tempfile::TempDir;

/// A one-worker dispatch pool shared by this file's tests, for the footer
/// reads and the scans they drive.
fn test_dispatcher() -> &'static DataFlowDispatcher {
    static DISPATCH: OnceLock<Dispatch> = OnceLock::new();
    DISPATCH
        .get_or_init(|| Dispatch::spin_up(1, 32, None))
        .dispatcher()
}

/// A four-worker dispatch pool, for the scans whose workers hand a file's
/// row groups to each other.
fn four_worker_dispatcher() -> &'static DataFlowDispatcher {
    static DISPATCH: OnceLock<Dispatch> = OnceLock::new();
    DISPATCH
        .get_or_init(|| Dispatch::spin_up(4, 128, None))
        .dispatcher()
}

/// Write `batches` to `path` as one Parquet file, a row group per batch. Its
/// pages are compressed, as the decompressed cache holds none that were
/// stored as they are.
fn write_parquet_file(path: &Path, batches: &[RecordBatch]) {
    let properties = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_compression(Compression::SNAPPY)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(path).unwrap(),
        batches[0].schema(),
        Some(properties),
    )
    .unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
}

/// Write `batches` as one Parquet file, a row group per batch, and read its
/// footer.
fn write_parquet(batches: &[RecordBatch]) -> (TempDir, ParquetTable) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("data.parquet");
    write_parquet_file(&path, batches);
    let table = ParquetTable::from_files(test_dispatcher(), &[path], &[]).unwrap();
    (dir, table)
}

/// A batch of one `v` column holding `values`.
fn batch_of(values: Vec<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values)) as ArrayRef]).unwrap()
}

/// The footer of a file of row groups holding `rows` rows each.
fn load_file_of_row_groups(rows: &[i64]) -> (TempDir, FileRowGroups) {
    let batches: Vec<RecordBatch> = rows
        .iter()
        .map(|row_count| batch_of(vec![0; *row_count as usize]))
        .collect();
    let (dir, table) = write_parquet(&batches);
    let file = FileRowGroups {
        file: FileRef {
            path: ObjectPath::new("data.parquet"),
            size: 0,
        },
        row_groups: table.row_groups().to_vec(),
    };
    (dir, file)
}

/// Write the data file `name` under `dir`, a row group per entry of
/// `row_groups` holding its values in `v`, and read its footer.
fn write_data_file(dir: &TempDir, name: &str, row_groups: &[Vec<i64>]) -> FileRowGroups {
    let path = dir.path().join(name);
    let batches: Vec<RecordBatch> = row_groups.iter().cloned().map(batch_of).collect();
    write_parquet_file(&path, &batches);
    let table = ParquetTable::from_files(test_dispatcher(), &[&path], &[]).unwrap();
    FileRowGroups {
        file: FileRef {
            path: ObjectPath::new(path.to_string_lossy().into_owned()),
            size: std::fs::metadata(&path).unwrap().len(),
        },
        row_groups: table.row_groups().to_vec(),
    }
}

/// The object at `path`, of `size` bytes, as a blob of deleted positions
/// stored as a roaring bitmap, which the table's metadata counts as
/// `deleted_row_count` rows.
fn blob_of_positions_at(path: PathBuf, size: u64, deleted_row_count: u64) -> DeletedPositionsBlob {
    DeletedPositionsBlob {
        slice: FileSlice {
            file: DataFile::local(path, size),
            range: dispatch::io::FileRange::new(0, size as usize),
        },
        check: Arc::new(|bytes: &[Bytes], row_count| {
            let len = bytes.iter().map(Bytes::len).sum();
            Ok(CheckedRoaringBitmap::check(bytes, 0..len, row_count)?)
        }),
        deleted_row_count,
    }
}

/// Write `positions` as the object `name` under `dir`, a roaring bitmap and
/// then the sum of its bytes. The blob handed back reads them, and refuses
/// bytes whose sum is another.
fn write_summed_blob_of_positions(
    dir: &TempDir,
    name: &str,
    positions: &[u64],
) -> DeletedPositionsBlob {
    let mut blob = write_blob_of_positions(dir, name, positions);
    let path = dir.path().join(name);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.push(sum_bytes(&bytes));
    std::fs::write(&path, &bytes).unwrap();
    blob.slice.file = DataFile::local(path, bytes.len() as u64);
    blob.slice.range = dispatch::io::FileRange::new(0, bytes.len());
    blob.check = Arc::new(|bytes: &[Bytes], row_count| {
        let read = bytes.concat();
        let bitmap = 0..read.len() - 1;
        if sum_bytes(&read[bitmap.clone()]) != read[bitmap.end] {
            return Err("the sum of the bytes is not the one stored".into());
        }
        Ok(CheckedRoaringBitmap::check(bytes, bitmap, row_count)?)
    });
    blob
}

/// Store `positions` in the object `name` under `dir`, which
/// [`write_summed_blob_of_positions`] wrote, in place of those it holds and
/// in as many bytes, under the sum it stores for those.
fn store_other_positions_under_the_same_sum(dir: &TempDir, name: &str, positions: &[u64]) {
    let path = dir.path().join(name);
    let stored = std::fs::read(&path).unwrap();
    write_blob_of_positions(dir, "other-positions.bin", positions);
    let mut bytes = std::fs::read(dir.path().join("other-positions.bin")).unwrap();
    bytes.push(*stored.last().unwrap());
    assert_eq!(bytes.len(), stored.len());
    std::fs::write(&path, bytes).unwrap();
}

/// The sum of `bytes`, as [`write_summed_blob_of_positions`] stores it.
fn sum_bytes(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0, |sum, byte| sum.wrapping_add(*byte))
}

/// Write `positions` as the object `name` under `dir`, a roaring bitmap,
/// and hand back the blob that reads them.
fn write_blob_of_positions(dir: &TempDir, name: &str, positions: &[u64]) -> DeletedPositionsBlob {
    let mut positions: RoaringTreemap = positions.iter().copied().collect();
    positions.optimize();
    let mut bytes = Vec::new();
    positions.serialize_into(&mut bytes).unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, &bytes).unwrap();
    blob_of_positions_at(path, bytes.len() as u64, positions.len())
}

/// Whether the cache of deleted rows of `dispatcher`'s pool keeps nothing.
fn is_cache_of_deleted_rows_empty(dispatcher: &DataFlowDispatcher) -> bool {
    dispatcher
        .run_on_worker(|| dispatch::memory_ctx().deleted_rows_cache().is_empty())
        .unwrap()
}

/// A blob of deleted positions whose object is not in the store: a scan
/// that reads it fails.
fn missing_blob_of_positions(dir: &TempDir) -> DeletedPositionsBlob {
    blob_of_positions_at(dir.path().join("missing.bin"), 8, 0)
}

/// The object at `path`, of `size` bytes, as deleted positions stored as a
/// Parquet file of a `file_path` and a `pos` column: the position of every
/// row counts, whichever data file the row names.
fn parquet_file_of_positions_at(path: PathBuf, size: u64) -> DeleteFile {
    DeleteFile {
        file: DataFile::local(path, size),
        columns: TableColumns::by_name(vec![
            Column {
                name: "file_path".to_string(),
                col_type: Type::Utf8,
            },
            Column {
                name: "pos".to_string(),
                col_type: Type::Int64,
            },
        ]),
        collect: Arc::new(|batch, deleted| {
            let positions = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            Ok(deleted.add_positions(positions.values())?)
        }),
    }
}

/// Write the Parquet file `name` under `dir`, a row group per entry of
/// `row_groups` with a row per position of it naming the data file
/// `data_file`, and hand back the file as a scan reads it.
fn write_parquet_file_of_positions(
    dir: &TempDir,
    name: &str,
    data_file: &str,
    row_groups: &[&[i64]],
) -> DeleteFile {
    let path = dir.path().join(name);
    let schema = Arc::new(Schema::new(vec![
        Field::new("file_path", DataType::Utf8, false),
        Field::new("pos", DataType::Int64, false),
    ]));
    let batches: Vec<RecordBatch> = row_groups
        .iter()
        .map(|positions| {
            let paths: ArrayRef = Arc::new(StringArray::from(vec![data_file; positions.len()]));
            let positions: ArrayRef = Arc::new(Int64Array::from(positions.to_vec()));
            RecordBatch::try_new(schema.clone(), vec![paths, positions]).unwrap()
        })
        .collect();
    write_parquet_file(&path, &batches);
    let size = std::fs::metadata(&path).unwrap().len();
    parquet_file_of_positions_at(path, size)
}

/// The table of `files`, each with the deletes paired with it marked on its
/// row groups.
fn table_of(files: Vec<(FileRowGroups, Option<DataFileDeletes>)>) -> Arc<ParquetTable> {
    let row_groups = files
        .into_iter()
        .flat_map(|(mut file, deletes)| {
            if let Some(deletes) = deletes {
                file.mark_deletes(deletes);
            }
            file.row_groups
        })
        .collect();
    Arc::new(ParquetTable::new(row_groups))
}

/// The deletes of a file whose deleted positions are all in `blob`.
fn deletes_in_a_blob(blob: DeletedPositionsBlob) -> Option<DataFileDeletes> {
    Some(DataFileDeletes::Blob(blob))
}

/// The deletes of a file whose deleted positions are all in `blob`, which
/// the table's metadata counts as `deleted_row_count` rows, whatever the
/// blob was built to count.
fn counted_deletes_in_a_blob(
    blob: DeletedPositionsBlob,
    deleted_row_count: u64,
) -> DataFileDeletes {
    DataFileDeletes::Blob(DeletedPositionsBlob {
        deleted_row_count,
        ..blob
    })
}

/// The deletes of a file whose deleted positions are all in `files`, Parquet
/// files a scan is left to read.
fn deletes_in_parquet_files(files: Vec<DeleteFile>) -> Option<DataFileDeletes> {
    Some(DataFileDeletes::DeleteFiles(files))
}

/// Have the cache of deleted rows of `dispatcher`'s pool let go of all it
/// keeps, so the next scan gathers the deleted rows of every file again.
fn drop_cached_deleted_rows(dispatcher: &DataFlowDispatcher) {
    dispatcher
        .run_on_worker(|| dispatch::memory_ctx().deleted_rows_cache().clear())
        .unwrap();
}

/// Leave nothing to read of the deleted positions stored under `dir`, in
/// the objects named `deleted-….{extension}`: each is removed, and the page
/// caches of `dispatcher`'s pool let go of what they hold. A scan that opens
/// one fails.
fn leave_no_deleted_positions_to_read(
    dir: &TempDir,
    extension: &str,
    dispatcher: &DataFlowDispatcher,
) {
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if name.starts_with("deleted-") && name.ends_with(extension) {
            std::fs::remove_file(path).unwrap();
        }
    }
    dispatcher
        .run_on_worker(|| {
            let page_caches = dispatch::memory_ctx().page_caches();
            page_caches.compressed.clear() + page_caches.decompressed.clear()
        })
        .unwrap();
}

/// How many pages of the file at `path` the decompressed cache of
/// `dispatcher`'s pool holds.
fn count_decompressed_pages_cached(dispatcher: &DataFlowDispatcher, path: &Path) -> usize {
    let size = std::fs::metadata(path).unwrap().len() as usize;
    let footer = ParquetTable::from_files(dispatcher, &[path], &[]).unwrap();
    let open_file = footer.row_groups()[0].open_file.clone();
    dispatcher
        .run_on_worker(move || {
            let decompressed = &dispatch::memory_ctx().page_caches().decompressed;
            let segments = decompressed.get_range(&open_file, 0, size);
            let cached = segments
                .iter()
                .filter(|segment| matches!(segment, Segment::Cached { .. }));
            cached.count()
        })
        .unwrap()
}

/// The values of the `v` column a scan of `table` on `dispatcher` returns,
/// ascending.
fn scan_sorted_values(dispatcher: &DataFlowDispatcher, table: &Arc<ParquetTable>) -> Vec<i64> {
    let scan = table_input(dispatcher, table, Projection::all(1), false);
    sorted_values(&scan.collect().unwrap())
}

/// The file `file` once more, for a second table to mark other deletes on.
fn share_file(file: &FileRowGroups) -> FileRowGroups {
    FileRowGroups {
        file: file.file.clone(),
        row_groups: file.row_groups.clone(),
    }
}

/// The row positions a scan asked for them appended to `batches`, ascending.
fn sorted_row_positions(batches: &[RecordBatch]) -> Vec<u32> {
    let mut positions: Vec<u32> = batches
        .iter()
        .flat_map(|batch| {
            let row_positions = batch.column(batch.num_columns() - 1);
            let row_positions = row_positions.as_any().downcast_ref::<UInt32Array>();
            row_positions.unwrap().values().to_vec()
        })
        .collect();
    positions.sort_unstable();
    positions
}

/// The values of the `v` column of `batches`, ascending.
fn sorted_values(batches: &[RecordBatch]) -> Vec<i64> {
    let mut values: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            let column = batch.column(0).as_any().downcast_ref::<Int64Array>();
            column.unwrap().values().to_vec()
        })
        .collect();
    values.sort_unstable();
    values
}

/// A table of one row group whose `doc` variant column holds `documents`
/// unshredded, with the rows `deleted` deleted in a blob beside it.
fn write_documents_with_deleted(
    documents: &[&str],
    deleted: &[u32],
) -> (TempDir, Arc<ParquetTable>) {
    let json: ArrayRef = Arc::new(StringArray::from(documents.to_vec()));
    let variant = parquet_variant_compute::json_to_variant(&json).unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![variant.field("doc")])),
        vec![Arc::new(variant.into_inner()) as ArrayRef],
    )
    .unwrap();
    let (dir, mut table) = write_parquet(&[batch]);
    let deleted: Vec<u64> = deleted.iter().map(|row| *row as u64).collect();
    let blob = write_blob_of_positions(&dir, "deleted.bin", &deleted);
    let row_group = Arc::get_mut(&mut table.row_groups_mut()[0]).unwrap();
    row_group.deletes = deletes_in_a_blob(blob).map(Arc::new);
    (dir, Arc::new(table))
}

#[test]
fn deletes_marked_on_shared_row_groups_stay_off_the_ones_shared() {
    let (dir, shared) = load_file_of_row_groups(&[2, 2]);
    let mut marked = FileRowGroups {
        file: shared.file.clone(),
        row_groups: shared.row_groups.clone(),
    };
    let deletes = deletes_in_a_blob(missing_blob_of_positions(&dir)).unwrap();

    marked.mark_deletes(deletes);

    let has_deletes = |file: &FileRowGroups| {
        let row_groups = file.row_groups.iter();
        row_groups
            .map(|row_group| row_group.deletes.is_some())
            .collect::<Vec<_>>()
    };
    assert_eq!(has_deletes(&marked), [true, true]);
    assert_eq!(has_deletes(&shared), [false, false]);
}

#[test]
fn an_extracted_sub_variant_is_read_for_the_rows_left_live() {
    let (_dir, table) = write_documents_with_deleted(
        &[r#"{"a":{"x":1}}"#, r#"{"a":{"x":2}}"#, r#"{"b":3}"#],
        &[1],
    );
    let projection = dispatch::Projection::columns_with_extracts(
        vec![0, 0],
        vec![
            Some(dispatch::VariantExtract {
                path: vec!["a".to_string()],
                as_type: None,
            }),
            Some(dispatch::VariantExtract {
                path: vec!["a".to_string(), "x".to_string()],
                as_type: Some(DataType::Int64),
            }),
        ],
    );

    let batches = parquet_engine::table_input(test_dispatcher(), &table, projection, false)
        .collect()
        .unwrap();

    let batch = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
    assert!(matches!(batch.column(0).data_type(), DataType::Struct(_)));
    assert!(batch.column(0).is_valid(0));
    assert_eq!(
        batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap(),
        &Int64Array::from(vec![Some(1), None])
    );
}

#[test]
fn a_scan_reads_the_deleted_positions_planning_left_unread() {
    let dir = TempDir::new().unwrap();
    let files = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let first = file * 100;
            let data = write_data_file(&dir, &name, &[vec![first, first + 1], vec![first + 2]]);
            let blob = write_blob_of_positions(&dir, &format!("deleted-{file}.bin"), &[1, 2]);
            (data, deletes_in_a_blob(blob))
        })
        .collect();
    let table = table_of(files);

    let batches = table_input(four_worker_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    let live: Vec<i64> = (0..8).map(|file| file * 100).collect();
    assert_eq!(sorted_values(&batches), live);
}

#[test]
fn every_scan_of_many_on_a_pool_of_workers_returns_each_live_row_once() {
    let dir = TempDir::new().unwrap();
    let files = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let first = file * 100;
            let data = write_data_file(&dir, &name, &[vec![first, first + 1], vec![first + 2]]);
            let blob = (file % 2 == 0)
                .then(|| write_blob_of_positions(&dir, &format!("deleted-{file}.bin"), &[1]));
            (data, blob.and_then(deletes_in_a_blob))
        })
        .collect();
    let table = table_of(files);

    let scans: Vec<Vec<i64>> = (0..200)
        .map(|_| {
            let scan = table_input(four_worker_dispatcher(), &table, Projection::all(1), false);
            sorted_values(&scan.collect().unwrap())
        })
        .collect();

    let live: Vec<i64> = (0..8)
        .flat_map(|file| {
            let first = file * 100;
            let second = (file % 2 == 1).then_some(first + 1);
            [Some(first), second, Some(first + 2)].into_iter().flatten()
        })
        .collect();
    assert!(scans.iter().all(|values| *values == live));
}

#[test]
fn a_file_loses_the_rows_each_of_its_parquet_files_of_positions_names() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13, 14]]);
    let first = write_parquet_file_of_positions(&dir, "first.parquet", "data.parquet", &[&[0]]);
    let second =
        write_parquet_file_of_positions(&dir, "second.parquet", "data.parquet", &[&[2, 4]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);

    let batches = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11, 13]);
}

/// Write under `dir` one Parquet file of positions for each of `positions`,
/// naming it alone as deleted from the data file `data_file`.
fn write_parquet_file_of_each_position(
    dir: &TempDir,
    data_file: &str,
    positions: Range<i64>,
) -> Vec<DeleteFile> {
    positions
        .map(|position| {
            let name = format!("position-{position}.parquet");
            write_parquet_file_of_positions(dir, &name, data_file, &[&[position]])
        })
        .collect()
}

#[test]
fn a_file_loses_the_row_each_of_a_hundred_parquet_files_of_positions_names() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[(0..200).collect()]);
    let files_of_positions = write_parquet_file_of_each_position(&dir, "data.parquet", 0..100);
    let table = table_of(vec![(data, deletes_in_parquet_files(files_of_positions))]);

    let live_values = scan_sorted_values(test_dispatcher(), &table);

    assert_eq!(live_values, (100..200).collect::<Vec<i64>>());
}

#[test]
fn a_scan_fails_on_the_last_of_a_hundred_parquet_files_of_positions_it_cannot_read() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[(0..200).collect()]);
    let mut files_of_positions = write_parquet_file_of_each_position(&dir, "data.parquet", 0..99);
    let missing = parquet_file_of_positions_at(dir.path().join("missing.parquet"), 8);
    files_of_positions.push(missing);
    let table = table_of(vec![(data, deletes_in_parquet_files(files_of_positions))]);

    let error = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap_err();

    assert!(error.to_string().contains("missing.parquet"), "{error}");
}

#[test]
fn a_parquet_file_of_positions_with_no_row_deletes_nothing() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11]]);
    let no_positions =
        write_parquet_file_of_positions(&dir, "deleted.parquet", "data.parquet", &[&[]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![no_positions]))]);

    let batches = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![10, 11]);
}

/// A table of twelve files of two rows each, `file * 10` and `file * 10 + 1`:
/// the first four with the second row deleted in a blob named
/// `deleted-….bin`, the next four with the first row deleted in a Parquet
/// file of positions named `deleted-….parquet`, the last four with nothing
/// deleted.
fn write_files_with_positions_stored_both_ways(dir: &TempDir) -> Arc<ParquetTable> {
    let files = (0..12)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let data = write_data_file(dir, &name, &[vec![file * 10, file * 10 + 1]]);
            let deletes = match file {
                0..4 => {
                    let blob = write_blob_of_positions(dir, &format!("deleted-{file}.bin"), &[1]);
                    deletes_in_a_blob(blob)
                }
                4..8 => {
                    let positions = format!("deleted-{file}.parquet");
                    let positions =
                        write_parquet_file_of_positions(dir, &positions, &name, &[&[0]]);
                    deletes_in_parquet_files(vec![positions])
                }
                _ => None,
            };
            (data, deletes)
        })
        .collect();
    table_of(files)
}

/// The values a scan of the table of
/// [`write_files_with_positions_stored_both_ways`] returns.
fn list_values_left_by_positions_stored_both_ways() -> Vec<i64> {
    let mut values: Vec<i64> = (0..12)
        .flat_map(|file| match file {
            0..4 => vec![file * 10],
            4..8 => vec![file * 10 + 1],
            _ => vec![file * 10, file * 10 + 1],
        })
        .collect();
    values.sort_unstable();
    values
}

#[test]
fn a_scan_of_files_with_positions_stored_both_ways_returns_the_rows_left_live() {
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);

    let batches = table_input(four_worker_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(
        sorted_values(&batches),
        list_values_left_by_positions_stored_both_ways()
    );
}

#[test]
fn a_scan_reads_no_parquet_file_of_positions_of_files_whose_deleted_rows_a_scan_before_it_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);
    table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());

    let batches = table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(
        sorted_values(&batches),
        list_values_left_by_positions_stored_both_ways()
    );
    pool.exit();
}

#[test]
fn a_scan_keeps_no_decompressed_page_of_a_parquet_file_of_positions() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13, 14]]);
    let positions =
        write_parquet_file_of_positions(&dir, "positions.parquet", "data.parquet", &[&[0, 3]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![positions]))]);
    table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    let batches = table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11, 12, 14]);
    let data_pages =
        count_decompressed_pages_cached(pool.dispatcher(), &dir.path().join("data.parquet"));
    let positions_pages =
        count_decompressed_pages_cached(pool.dispatcher(), &dir.path().join("positions.parquet"));
    assert!(data_pages > 0);
    assert_eq!(positions_pages, 0);
    pool.exit();
}

#[test]
fn a_scan_of_no_column_counts_live_rows_from_the_deleted_rows_a_scan_before_it_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);
    table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());

    let batches = table_input(pool.dispatcher(), &table, Projection::columns([]), false)
        .collect()
        .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, list_values_left_by_positions_stored_both_ways().len());
    pool.exit();
}

#[test]
fn a_file_loses_the_rows_of_a_parquet_file_of_positions_added_since_its_deleted_rows_were_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let first = write_parquet_file_of_positions(&dir, "first.parquet", "data.parquet", &[&[0]]);
    let second = write_parquet_file_of_positions(&dir, "second.parquet", "data.parquet", &[&[2]]);
    let earlier_deletes = deletes_in_parquet_files(vec![first.clone()]);
    let earlier_table = table_of(vec![(share_file(&data), earlier_deletes)]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);
    table_input(pool.dispatcher(), &earlier_table, Projection::all(1), false)
        .collect()
        .unwrap();

    let batches = table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11, 13]);
    pool.exit();
}

#[test]
fn a_file_loses_the_rows_of_the_blob_that_replaced_the_one_a_scan_before_it_read() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let earlier_blob = write_blob_of_positions(&dir, "earlier.bin", &[1]);
    let blob = write_blob_of_positions(&dir, "later.bin", &[0, 2]);
    let earlier_table = table_of(vec![(share_file(&data), deletes_in_a_blob(earlier_blob))]);
    let table = table_of(vec![(data, deletes_in_a_blob(blob))]);
    table_input(pool.dispatcher(), &earlier_table, Projection::all(1), false)
        .collect()
        .unwrap();

    let batches = table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11, 13]);
    pool.exit();
}

#[test]
fn deleted_rows_are_kept_for_a_files_parquet_files_of_positions_in_whichever_order() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let first =
        write_parquet_file_of_positions(&dir, "deleted-first.parquet", "data.parquet", &[&[0]]);
    let second =
        write_parquet_file_of_positions(&dir, "deleted-second.parquet", "data.parquet", &[&[2]]);
    let listed_one_way = deletes_in_parquet_files(vec![first.clone(), second.clone()]);
    let table_listed_one_way = table_of(vec![(share_file(&data), listed_one_way)]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![second, first]))]);
    let scan = table_input(
        pool.dispatcher(),
        &table_listed_one_way,
        Projection::all(1),
        false,
    );
    scan.collect().unwrap();
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());

    let batches = table_input(pool.dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11, 13]);
    pool.exit();
}

/// Two versions of a table of one data file of the values 10 to 13, written
/// under `dir`: the earlier one with the first row deleted in a Parquet file
/// of positions named `deleted-first.parquet`, and the later one with the
/// third row deleted too, in `deleted-second.parquet`.
fn write_table_before_and_after_a_delete(dir: &TempDir) -> (Arc<ParquetTable>, Arc<ParquetTable>) {
    let data = write_data_file(dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let first =
        write_parquet_file_of_positions(dir, "deleted-first.parquet", "data.parquet", &[&[0]]);
    let second =
        write_parquet_file_of_positions(dir, "deleted-second.parquet", "data.parquet", &[&[2]]);
    let earlier_deletes = deletes_in_parquet_files(vec![first.clone()]);
    let earlier_table = table_of(vec![(share_file(&data), earlier_deletes)]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);
    (earlier_table, table)
}

#[test]
fn a_scan_reads_only_the_parquet_file_of_positions_added_since_a_files_deleted_rows_were_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let first =
        write_parquet_file_of_positions(&dir, "deleted-first.parquet", "data.parquet", &[&[0]]);
    let earlier_deletes = deletes_in_parquet_files(vec![first.clone()]);
    let earlier_table = table_of(vec![(share_file(&data), earlier_deletes)]);
    scan_sorted_values(pool.dispatcher(), &earlier_table);
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());
    let second = write_parquet_file_of_positions(&dir, "added.parquet", "data.parquet", &[&[2]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, vec![11, 13]);
    pool.exit();
}

#[test]
fn a_scan_reads_no_deleted_positions_of_a_file_once_a_scan_added_an_objects_rows_to_those_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (earlier_table, table) = write_table_before_and_after_a_delete(&dir);
    scan_sorted_values(pool.dispatcher(), &earlier_table);
    scan_sorted_values(pool.dispatcher(), &table);
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, vec![11, 13]);
    pool.exit();
}

#[test]
fn a_file_gets_back_the_rows_of_a_parquet_file_of_positions_its_table_names_no_longer() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let earlier = write_parquet_file_of_positions(&dir, "earlier.parquet", "data.parquet", &[&[1]]);
    let later = write_parquet_file_of_positions(&dir, "later.parquet", "data.parquet", &[&[0, 2]]);
    let earlier_deletes = deletes_in_parquet_files(vec![earlier]);
    let earlier_table = table_of(vec![(share_file(&data), earlier_deletes)]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![later]))]);
    scan_sorted_values(pool.dispatcher(), &earlier_table);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, vec![11, 13]);
    pool.exit();
}

#[test]
fn a_file_loses_the_rows_of_a_blob_in_other_bytes_of_the_object_a_scan_before_it_read() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12, 13]]);
    let mut earlier_blob = write_blob_of_positions(&dir, "earlier.bin", &[1]);
    let mut blob = write_blob_of_positions(&dir, "later.bin", &[0, 2]);
    let earlier_bytes = std::fs::read(dir.path().join("earlier.bin")).unwrap();
    let later_bytes = std::fs::read(dir.path().join("later.bin")).unwrap();
    let both = [earlier_bytes.clone(), later_bytes.clone()].concat();
    std::fs::write(dir.path().join("blobs.bin"), &both).unwrap();
    let blobs = DataFile::local(dir.path().join("blobs.bin"), both.len() as u64);
    earlier_blob.slice = FileSlice {
        file: blobs.clone(),
        range: dispatch::io::FileRange::new(0, earlier_bytes.len()),
    };
    blob.slice = FileSlice {
        file: blobs,
        range: dispatch::io::FileRange::new(earlier_bytes.len(), later_bytes.len()),
    };
    let earlier_table = table_of(vec![(share_file(&data), deletes_in_a_blob(earlier_blob))]);
    let table = table_of(vec![(data, deletes_in_a_blob(blob))]);
    scan_sorted_values(pool.dispatcher(), &earlier_table);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, vec![11, 13]);
    pool.exit();
}

#[test]
fn scans_of_two_versions_of_a_table_in_turn_each_return_the_rows_their_version_leaves_live() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (earlier_table, table) = write_table_before_and_after_a_delete(&dir);

    let scans: Vec<[Vec<i64>; 2]> = (0..4)
        .map(|_| {
            let earlier = scan_sorted_values(pool.dispatcher(), &earlier_table);
            [earlier, scan_sorted_values(pool.dispatcher(), &table)]
        })
        .collect();

    assert_eq!(scans, vec![[vec![11, 12, 13], vec![11, 13]]; 4]);
    pool.exit();
}

#[test]
fn scans_at_once_that_add_an_objects_rows_to_those_kept_each_return_the_rows_left_live() {
    let pool = spin_up_four_workers();
    let dispatcher = pool.dispatcher();
    let dir = TempDir::new().unwrap();
    let (earlier_files, files) = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let data = write_data_file(
                &dir,
                &name,
                &[vec![file * 10, file * 10 + 1, file * 10 + 2]],
            );
            let first = format!("first-{file}.parquet");
            let first = write_parquet_file_of_positions(&dir, &first, &name, &[&[0]]);
            let second = format!("second-{file}.parquet");
            let second = write_parquet_file_of_positions(&dir, &second, &name, &[&[2]]);
            let earlier_deletes = deletes_in_parquet_files(vec![first.clone()]);
            let deletes = deletes_in_parquet_files(vec![first, second]);
            ((share_file(&data), earlier_deletes), (data, deletes))
        })
        .unzip();
    let (earlier_table, table) = (table_of(earlier_files), table_of(files));

    let rounds: Vec<Vec<Vec<i64>>> = (0..40)
        .map(|_| {
            drop_cached_deleted_rows(dispatcher);
            scan_sorted_values(dispatcher, &earlier_table);
            std::thread::scope(|scope| {
                let scans = [&table, &table, &earlier_table, &table];
                let scans =
                    scans.map(|table| scope.spawn(|| scan_sorted_values(dispatcher, table)));
                scans.map(|scan| scan.join().unwrap()).to_vec()
            })
        })
        .collect();

    let live: Vec<i64> = (0..8).map(|file| file * 10 + 1).collect();
    let earlier_live: Vec<i64> = (0..8)
        .flat_map(|file| [file * 10 + 1, file * 10 + 2])
        .collect();
    let round = vec![live.clone(), live.clone(), earlier_live, live];
    assert!(rounds.iter().all(|scans| *scans == round));
    pool.exit();
}

#[test]
fn a_scan_of_no_column_counts_the_rows_left_by_an_object_added_since_deleted_rows_were_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (earlier_table, table) = write_table_before_and_after_a_delete(&dir);
    scan_sorted_values(pool.dispatcher(), &earlier_table);

    let batches = table_input(pool.dispatcher(), &table, Projection::columns([]), false)
        .collect()
        .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, 2);
    pool.exit();
}

#[test]
fn a_position_parquet_files_name_more_than_once_is_deleted_once() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let first = write_parquet_file_of_positions(&dir, "first.parquet", "data.parquet", &[&[2, 2]]);
    let second = write_parquet_file_of_positions(&dir, "second.parquet", "data.parquet", &[&[2]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);

    let values = scan_sorted_values(four_worker_dispatcher(), &table);
    let counted = table_input(
        four_worker_dispatcher(),
        &table,
        Projection::columns([]),
        false,
    )
    .collect()
    .unwrap();

    let counted_rows: usize = counted.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(values, vec![1, 2, 4, 5]);
    assert_eq!(counted_rows, 4);
}

/// How many rows the caches of `dispatcher`'s pool count `table` to hold
/// live, with nothing read.
fn count_live_rows_without_reading(
    dispatcher: &DataFlowDispatcher,
    table: &Arc<ParquetTable>,
) -> Option<i64> {
    let table = table.clone();
    dispatcher
        .run_on_worker(move || table.count_live_rows_without_reading())
        .unwrap()
}

/// A table of one file of the row groups `[1, 2, 3]` and `[4, 5]`, with
/// two Parquet files of positions that name its third row three times
/// between them and its fourth once.
fn write_table_with_a_position_named_more_than_once(dir: &TempDir) -> Arc<ParquetTable> {
    let data = write_data_file(dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let first = write_parquet_file_of_positions(dir, "first.parquet", "data.parquet", &[&[2, 2]]);
    let second = write_parquet_file_of_positions(dir, "second.parquet", "data.parquet", &[&[2, 3]]);
    table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))])
}

#[test]
fn a_table_is_counted_from_the_deleted_rows_a_scan_kept_with_a_repeated_position_counted_once() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_table_with_a_position_named_more_than_once(&dir);
    let scanned = scan_sorted_values(pool.dispatcher(), &table);

    let counted = count_live_rows_without_reading(pool.dispatcher(), &table);

    assert_eq!(scanned, vec![1, 2, 5]);
    assert_eq!(counted, Some(3));
    pool.exit();
}

#[test]
fn a_table_with_positions_stored_both_ways_is_counted_from_the_deleted_rows_a_scan_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);
    let scanned = scan_sorted_values(pool.dispatcher(), &table);

    let counted = count_live_rows_without_reading(pool.dispatcher(), &table);

    assert_eq!(counted, Some(scanned.len() as i64));
    assert_eq!(scanned.len(), 16);
    pool.exit();
}

#[test]
fn a_table_whose_deleted_positions_no_scan_read_is_not_counted_from_the_caches() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_table_with_a_position_named_more_than_once(&dir);

    let counted = count_live_rows_without_reading(pool.dispatcher(), &table);

    assert_eq!(counted, None);
    pool.exit();
}

#[test]
fn a_table_is_not_counted_from_caches_that_let_go_of_its_deleted_rows() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_table_with_a_position_named_more_than_once(&dir);
    scan_sorted_values(pool.dispatcher(), &table);
    drop_cached_deleted_rows(pool.dispatcher());

    let counted = count_live_rows_without_reading(pool.dispatcher(), &table);

    assert_eq!(counted, None);
    pool.exit();
}

#[test]
fn some_row_groups_of_a_file_with_deletes_are_not_counted_without_reading() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let table = write_table_with_a_position_named_more_than_once(&dir);
    scan_sorted_values(pool.dispatcher(), &table);
    let last_row_group = Arc::new(ParquetTable::new(table.row_groups()[1..].to_vec()));

    let counted = count_live_rows_without_reading(pool.dispatcher(), &last_row_group);

    assert_eq!(counted, None);
    pool.exit();
}

#[test]
fn a_file_whose_deleted_rows_metadata_counts_is_counted_with_no_cache_holding_them() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let missing = missing_blob_of_positions(&dir);
    let counted_deletes = counted_deletes_in_a_blob(missing, 4);
    let table = table_of(vec![(data, Some(counted_deletes))]);

    let counted = count_live_rows_without_reading(test_dispatcher(), &table);

    assert_eq!(counted, Some(1));
}

#[test]
fn a_scan_of_no_column_counts_the_rows_left_by_positions_stored_both_ways() {
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);

    let batches = table_input(
        four_worker_dispatcher(),
        &table,
        Projection::columns([]),
        false,
    )
    .collect()
    .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, list_values_left_by_positions_stored_both_ways().len());
}

#[test]
fn a_file_loses_the_rows_every_row_group_of_a_parquet_file_of_positions_names() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![10, 11, 12], vec![13, 14]]);
    let position_file = write_parquet_file_of_positions(
        &dir,
        "deleted.parquet",
        "data.parquet",
        &[&[0], &[2, 4], &[3]],
    );
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![position_file]))]);

    let batches = table_input(four_worker_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap();

    assert_eq!(sorted_values(&batches), vec![11]);
}

#[test]
fn the_deleted_positions_of_a_file_whose_row_groups_are_all_pruned_are_never_read() {
    let dir = TempDir::new().unwrap();
    let kept = write_data_file(&dir, "kept.parquet", &[vec![1, 2]]);
    let pruned = write_data_file(&dir, "pruned.parquet", &[vec![3], vec![4]]);
    let missing = missing_blob_of_positions(&dir);
    let table = table_of(vec![(kept, None), (pruned, deletes_in_a_blob(missing))]);
    let prune_files_with_deletes: RowGroupFilter =
        Arc::new(|row_group| row_group.deletes.is_none());

    let batches = table_input_with_filter(
        test_dispatcher(),
        &table,
        Projection::all(1),
        false,
        Some(prune_files_with_deletes),
    )
    .collect()
    .unwrap();

    assert_eq!(sorted_values(&batches), vec![1, 2]);
}

#[test]
fn a_scan_fails_on_deleted_positions_it_cannot_read() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2]]);
    let missing = missing_blob_of_positions(&dir);
    let table = table_of(vec![(data, deletes_in_a_blob(missing))]);

    let error = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap_err();

    assert!(error.to_string().contains("missing.bin"), "{error}");
}

#[test]
fn a_scan_in_a_keys_order_reads_the_deleted_positions_of_the_files_it_claims() {
    let dir = TempDir::new().unwrap();
    let files = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let first = file * 100;
            let data = write_data_file(&dir, &name, &[vec![first, first + 1], vec![first + 2]]);
            let blob = write_blob_of_positions(&dir, &format!("deleted-{file}.bin"), &[0]);
            (data, deletes_in_a_blob(blob))
        })
        .collect();
    let table = table_of(files);
    let keep_values_below_300: RowGroupFilter = Arc::new(|row_group| {
        let bounds = row_group.column_statistics(0).unwrap();
        let min = bounds.min().unwrap().into_inner();
        min.as_any().downcast_ref::<Int64Array>().unwrap().value(0) < 300
    });

    let batches = table_input_with_filter_and_eq_predicates(
        four_worker_dispatcher(),
        &table,
        Projection::all(1),
        false,
        Some(keep_values_below_300),
        Some(ScanOrder {
            column_idx: 0,
            descending: false,
        }),
        Arc::default(),
    )
    .collect()
    .unwrap();

    assert_eq!(sorted_values(&batches), vec![1, 2, 101, 102, 201, 202]);
}

#[test]
fn a_scan_in_a_keys_order_decodes_the_parquet_files_of_positions_of_the_files_it_claims() {
    let dir = TempDir::new().unwrap();
    let files = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let first = file * 100;
            let data = write_data_file(&dir, &name, &[vec![first, first + 1], vec![first + 2]]);
            let position_file = write_parquet_file_of_positions(
                &dir,
                &format!("deleted-{file}.parquet"),
                &name,
                &[&[0], &[2]],
            );
            (data, deletes_in_parquet_files(vec![position_file]))
        })
        .collect();
    let table = table_of(files);
    let keep_values_below_300: RowGroupFilter = Arc::new(|row_group| {
        let bounds = row_group.column_statistics(0).unwrap();
        let min = bounds.min().unwrap().into_inner();
        min.as_any().downcast_ref::<Int64Array>().unwrap().value(0) < 300
    });

    let batches = table_input_with_filter_and_eq_predicates(
        four_worker_dispatcher(),
        &table,
        Projection::all(1),
        false,
        Some(keep_values_below_300),
        Some(ScanOrder {
            column_idx: 0,
            descending: false,
        }),
        Arc::default(),
    )
    .collect()
    .unwrap();

    assert_eq!(sorted_values(&batches), vec![1, 101, 201]);
}

#[test]
fn a_scan_fails_on_a_parquet_file_of_positions_it_cannot_decode() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2]]);
    let path = dir.path().join("garbled.parquet");
    std::fs::write(&path, b"no parquet file").unwrap();
    let garbled = parquet_file_of_positions_at(path, 15);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![garbled]))]);

    let error = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap_err();

    assert!(error.to_string().contains("garbled.parquet"), "{error}");
}

#[test]
fn a_scan_fails_on_a_parquet_file_of_positions_with_no_bytes() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2]]);
    let path = dir.path().join("empty.parquet");
    std::fs::write(&path, b"").unwrap();
    let empty = parquet_file_of_positions_at(path, 0);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![empty]))]);

    let error = table_input(test_dispatcher(), &table, Projection::all(1), false)
        .collect()
        .unwrap_err();

    assert!(error.to_string().contains("empty.parquet"), "{error}");
    assert!(error.to_string().contains("has no bytes"), "{error}");
}

#[test]
fn a_scan_of_no_column_counts_the_rows_a_parquet_file_of_positions_leaves() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let position_file =
        write_parquet_file_of_positions(&dir, "deleted.parquet", "data.parquet", &[&[0, 2], &[3]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![position_file]))]);

    let batches = table_input(
        four_worker_dispatcher(),
        &table,
        Projection::columns([]),
        false,
    )
    .collect()
    .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, 2);
}

#[test]
fn a_scan_of_no_column_asked_for_row_positions_decodes_a_parquet_file_of_positions() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let position_file =
        write_parquet_file_of_positions(&dir, "deleted.parquet", "data.parquet", &[&[0, 2], &[3]]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![position_file]))]);

    let batches = table_input(test_dispatcher(), &table, Projection::columns([]), true)
        .collect()
        .unwrap();

    assert_eq!(sorted_row_positions(&batches), vec![1, 1]);
}

#[test]
fn a_scan_of_no_column_counts_a_files_live_rows_without_reading_its_deleted_positions() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let missing = missing_blob_of_positions(&dir);
    let counted_deletes = counted_deletes_in_a_blob(missing, 4);
    let table = table_of(vec![(data, Some(counted_deletes))]);

    let batches = table_input(test_dispatcher(), &table, Projection::columns([]), false)
        .collect()
        .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, 1);
}

#[test]
fn a_scan_of_no_column_reads_the_deleted_positions_of_only_the_files_metadata_does_not_count() {
    let dir = TempDir::new().unwrap();
    let counted = write_data_file(&dir, "counted.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let missing = missing_blob_of_positions(&dir);
    let counted_deletes = counted_deletes_in_a_blob(missing, 4);
    let uncounted = write_data_file(&dir, "uncounted.parquet", &[vec![6, 7], vec![8, 9]]);
    let positions = write_parquet_file_of_positions(
        &dir,
        "deleted.parquet",
        "uncounted.parquet",
        &[&[1, 2, 3]],
    );
    let table = table_of(vec![
        (counted, Some(counted_deletes)),
        (uncounted, deletes_in_parquet_files(vec![positions])),
    ]);

    let batches = table_input(
        four_worker_dispatcher(),
        &table,
        Projection::columns([]),
        false,
    )
    .collect()
    .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, 2);
}

#[test]
fn a_scan_fails_on_deleted_positions_that_are_not_as_many_as_metadata_counts() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let blob = write_blob_of_positions(&dir, "deleted.bin", &[0, 2, 3]);
    let miscounted_deletes = counted_deletes_in_a_blob(blob, 2);
    let table = table_of(vec![(data, Some(miscounted_deletes))]);

    let scan = table_input(test_dispatcher(), &table, Projection::all(1), false).collect();

    let error = scan.unwrap_err().to_string();
    assert!(
        error.contains("deleted.bin") && error.contains("are 3") && error.contains("counts 2"),
        "{error}"
    );
}

#[test]
fn a_scan_of_no_column_asked_for_row_positions_reads_the_deleted_positions() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let blob = write_blob_of_positions(&dir, "deleted.bin", &[0, 2, 3]);
    let counted_deletes = counted_deletes_in_a_blob(blob, 3);
    let table = table_of(vec![(data, Some(counted_deletes))]);

    let batches = table_input(test_dispatcher(), &table, Projection::columns([]), true)
        .collect()
        .unwrap();

    assert_eq!(sorted_row_positions(&batches), vec![1, 1]);
}

/// A four-worker dispatch pool of one test's own: the order its workers
/// take a scan's work in is theirs alone, with no other test's scan running
/// on them.
fn spin_up_four_workers() -> Dispatch {
    Dispatch::spin_up(4, 128, None)
}

/// The row group of the scanned table every row of `batch` is of, which a
/// scan asked for row-group metadata appends before the row positions.
fn find_row_group(batch: &RecordBatch) -> usize {
    let row_groups = batch.column(batch.num_columns() - 2);
    let row_groups = row_groups.as_any().downcast_ref::<RunArray<Int32Type>>();
    let row_groups = row_groups.unwrap().values();
    row_groups.as_primitive::<UInt32Type>().value(0) as usize
}

/// What a test of the order a scan works in saw happen.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ScanEvent {
    /// Deleted positions of this file of the table were decoded.
    PositionsDecoded(usize),
    /// A batch of this row group of the table reached the stage after the
    /// scan.
    BatchArrived(usize),
}

/// The events of a scan, in the order they happened.
type ScanEvents = Arc<Mutex<Vec<ScanEvent>>>;

/// Run `scan` into a stage that takes two milliseconds over every batch,
/// noting in `events` the row group of each batch as it arrives.
fn collect_through_a_slow_stage(scan: RecordBatchOperatorSpec, events: &ScanEvents) {
    scan.project(|| {
        let events = events.clone();
        move |batch: RecordBatch| {
            let arrival = ScanEvent::BatchArrived(find_row_group(&batch));
            events.lock().unwrap().push(arrival);
            std::thread::sleep(Duration::from_millis(2));
            Ok(batch)
        }
    })
    .collect()
    .unwrap();
}

/// Writes under a directory the deletes of the data file named, the file of
/// the table at the index given: its first row, stored one of the ways a
/// scan is left to read, and noted in the events when it is decoded.
type WriteDeletes = fn(&TempDir, &str, usize, &ScanEvents) -> Option<DataFileDeletes>;

fn write_deletes_in_a_blob(
    dir: &TempDir,
    name: &str,
    file: usize,
    events: &ScanEvents,
) -> Option<DataFileDeletes> {
    let mut blob = write_blob_of_positions(dir, &format!("{name}.bin"), &[0]);
    let (check, events) = (blob.check.clone(), events.clone());
    blob.check = Arc::new(move |bytes, row_count| {
        let decoded = ScanEvent::PositionsDecoded(file);
        events.lock().unwrap().push(decoded);
        check(bytes, row_count)
    });
    deletes_in_a_blob(blob)
}

fn write_deletes_in_a_parquet_file(
    dir: &TempDir,
    name: &str,
    file: usize,
    events: &ScanEvents,
) -> Option<DataFileDeletes> {
    let positions = format!("{name}.positions.parquet");
    let mut positions = write_parquet_file_of_positions(dir, &positions, name, &[&[0]]);
    let (collect, events) = (positions.collect.clone(), events.clone());
    positions.collect = Arc::new(move |batch, deleted| {
        let decoded = ScanEvent::PositionsDecoded(file);
        events.lock().unwrap().push(decoded);
        collect(batch, deleted)
    });
    deletes_in_parquet_files(vec![positions])
}

/// How many files of the table of [`write_table_partly_in_memory`] have
/// deleted positions still to be read: its first ones.
const FILES_AWAITING_POSITIONS: usize = 8;

/// How many row groups of the table of [`write_table_partly_in_memory`] are
/// in memory: its first ones.
const ROW_GROUPS_IN_MEMORY: usize = 24;

/// Read the row groups of two rows of `table`, a table of
/// [`write_table_partly_in_memory`], which leaves their pages in memory and
/// keeps the deleted rows of their files.
fn read_row_groups_of_two_rows(dispatcher: &DataFlowDispatcher, table: &Arc<ParquetTable>) {
    let holds_two_rows: RowGroupFilter = Arc::new(|row_group| row_group.num_rows == 2);
    let scan = table_input_with_filter(
        dispatcher,
        table,
        Projection::all(1),
        false,
        Some(holds_two_rows),
    );
    scan.collect().unwrap();
}

/// A table whose first row groups a scan on `dispatcher` finds in memory and
/// whose last ones it has to read. In order: eight files of two row groups
/// each whose deleted positions, stored by `write_deletes`, are still to be
/// read, no scan having kept the rows they delete; eight files of one row
/// group with nothing deleted; and ten files of one row group with nothing
/// deleted that no scan has read. `events` holds nothing of the read that
/// left the first row groups in memory.
fn write_table_partly_in_memory(
    dir: &TempDir,
    dispatcher: &DataFlowDispatcher,
    write_deletes: WriteDeletes,
    events: &ScanEvents,
) -> Arc<ParquetTable> {
    let files = (0..26)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let value = file as i64 * 10;
            if file < FILES_AWAITING_POSITIONS {
                let row_groups = [vec![value, value + 1], vec![value + 2, value + 3]];
                let data = write_data_file(dir, &name, &row_groups);
                return (data, write_deletes(dir, &name, file, events));
            }
            let rows = if file < 16 { 2 } else { 3 };
            (write_data_file(dir, &name, &[vec![value; rows]]), None)
        })
        .collect();
    let table = table_of(files);
    read_row_groups_of_two_rows(dispatcher, &table);
    drop_cached_deleted_rows(dispatcher);
    events.lock().unwrap().clear();
    table
}

/// Where in `events` the first batch of a row group that had to be read
/// arrived.
fn find_first_arrival_of_a_row_group_read(events: &[ScanEvent]) -> usize {
    let is_read = |event: &ScanEvent| match event {
        ScanEvent::BatchArrived(row_group) => *row_group >= ROW_GROUPS_IN_MEMORY,
        ScanEvent::PositionsDecoded(_) => false,
    };
    let first_read = events.iter().position(is_read);
    first_read.expect("the scan reads the row groups not in memory")
}

/// How many batches of the row groups in memory arrived after the first
/// batch of a row group that had to be read.
fn count_in_memory_batches_overtaken(events: &ScanEvents) -> usize {
    let events = events.lock().unwrap();
    let first_read = find_first_arrival_of_a_row_group_read(&events);
    let overtaken = events[first_read..].iter().filter(|event| match event {
        ScanEvent::BatchArrived(row_group) => *row_group < ROW_GROUPS_IN_MEMORY,
        ScanEvent::PositionsDecoded(_) => false,
    });
    overtaken.count()
}

/// How many files had deleted positions decoded before the first batch of a
/// row group that had to be read arrived.
fn count_files_decoded_before_any_row_group_read(events: &ScanEvents) -> usize {
    let events = events.lock().unwrap();
    let first_read = find_first_arrival_of_a_row_group_read(&events);
    let mut decoded: Vec<usize> = events[..first_read]
        .iter()
        .filter_map(|event| match event {
            ScanEvent::PositionsDecoded(file) => Some(*file),
            ScanEvent::BatchArrived(_) => None,
        })
        .collect();
    decoded.sort_unstable();
    decoded.dedup();
    decoded.len()
}

#[test]
fn row_groups_in_memory_whose_files_deleted_rows_are_kept_arrive_before_any_row_group_read() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = Dispatch::spin_up(1, 32, None);
        let dispatcher = pool.dispatcher();
        let table = write_table_partly_in_memory(&dir, dispatcher, write_deletes, &events);
        read_row_groups_of_two_rows(dispatcher, &table);
        events.lock().unwrap().clear();

        let scan = table_input(dispatcher, &table, Projection::all(1), true);
        collect_through_a_slow_stage(scan, &events);

        assert_eq!(count_in_memory_batches_overtaken(&events), 0);
        assert_eq!(count_files_decoded_before_any_row_group_read(&events), 0);
        pool.exit();
    }
}

/// How many files had deleted positions decoded before the last batch
/// arrived of the row groups in memory whose files have nothing deleted.
fn count_files_decoded_before_the_last_in_memory_row_group_awaiting_none(
    events: &ScanEvents,
) -> usize {
    let events = events.lock().unwrap();
    let awaits_none = FILES_AWAITING_POSITIONS * 2..ROW_GROUPS_IN_MEMORY;
    let last_arrival = events.iter().rposition(|event| match event {
        ScanEvent::BatchArrived(row_group) => awaits_none.contains(row_group),
        ScanEvent::PositionsDecoded(_) => false,
    });
    let last_arrival = last_arrival.expect("the scan emits the row groups in memory");
    let decoded = events[..last_arrival].iter().filter(|event| match event {
        ScanEvent::PositionsDecoded(_) => true,
        ScanEvent::BatchArrived(_) => false,
    });
    decoded.count()
}

#[test]
fn positions_read_while_row_groups_in_memory_wait_are_decoded_after_those_row_groups() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = Dispatch::spin_up(1, 32, None);
        let dispatcher = pool.dispatcher();
        let table = write_table_partly_in_memory(&dir, dispatcher, write_deletes, &events);

        let scan = table_input(dispatcher, &table, Projection::all(1), true);
        collect_through_a_slow_stage(scan, &events);

        let decoded_early =
            count_files_decoded_before_the_last_in_memory_row_group_awaiting_none(&events);
        assert_eq!(decoded_early, 0);
        pool.exit();
    }
}

/// A table of `file_count` files of two row groups each, every one with
/// its first row deleted by positions stored by `write_deletes`, all read
/// once on `dispatcher`: a scan finds every row group in memory and the
/// cache of deleted rows keeping every file's deleted rows. `events` holds
/// nothing of that read.
fn write_table_read_once(
    dir: &TempDir,
    dispatcher: &DataFlowDispatcher,
    file_count: usize,
    write_deletes: WriteDeletes,
    events: &ScanEvents,
) -> Arc<ParquetTable> {
    let files = (0..file_count)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let value = file as i64 * 10;
            let row_groups = [vec![value, value + 1], vec![value + 2, value + 3]];
            let data = write_data_file(dir, &name, &row_groups);
            (data, write_deletes(dir, &name, file, events))
        })
        .collect();
    let table = table_of(files);
    let read_once = table_input(dispatcher, &table, Projection::all(1), false);
    read_once.collect().unwrap();
    events.lock().unwrap().clear();
    table
}

/// The values a scan of a table of [`write_table_read_once`] returns,
/// ascending.
fn list_values_left_of_files_read_once(file_count: i64) -> Vec<i64> {
    (0..file_count)
        .flat_map(|file| [file * 10 + 1, file * 10 + 2, file * 10 + 3])
        .collect()
}

/// A filter that keeps every row group and, each time one is offered to it,
/// has the caches of the worker's pool let go of every file's deleted rows
/// and of the bytes read of the objects that store them. A scan offers it a
/// row group as a worker claims it or its file, once the scan's queues are
/// filled and before the file's deleted rows are taken from the cache.
fn drop_cached_deletes_at_every_claim() -> RowGroupFilter {
    Arc::new(|_| {
        let memory = dispatch::memory_ctx();
        memory.deleted_rows_cache().clear();
        memory.page_caches().compressed.clear();
        true
    })
}

/// The ways a table stores the positions deleted from a file that a scan is
/// left to read.
const WAYS_TO_STORE_DELETES: [WriteDeletes; 2] =
    [write_deletes_in_a_blob, write_deletes_in_a_parquet_file];

#[test]
fn a_blob_read_again_once_the_cache_let_go_of_its_rows_is_checked_again() {
    let dir = TempDir::new().unwrap();
    let pool = Dispatch::spin_up(1, 32, None);
    let dispatcher = pool.dispatcher();
    let data = write_data_file(&dir, "data.parquet", &[vec![0, 1], vec![2, 3]]);
    let blob = write_summed_blob_of_positions(&dir, "deleted.bin", &[0]);
    let table = table_of(vec![(data, deletes_in_a_blob(blob))]);
    let read = scan_sorted_values(dispatcher, &table);
    store_other_positions_under_the_same_sum(&dir, "deleted.bin", &[1]);
    let kept = scan_sorted_values(dispatcher, &table);
    let let_go = || {
        let memory = dispatch::memory_ctx();
        memory.deleted_rows_cache().clear();
        memory.page_caches().compressed.clear();
    };
    dispatcher.run_on_worker(let_go).unwrap();

    let read_again = table_input(dispatcher, &table, Projection::all(1), false).collect();

    assert_eq!([read, kept], [[1, 2, 3]; 2]);
    let error = read_again.unwrap_err().to_string();
    assert!(error.contains("the sum of the bytes"), "{error}");
    pool.exit();
}

#[test]
fn a_file_has_the_deleted_positions_read_once_that_the_caches_let_go_of_before_its_claim() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = Dispatch::spin_up(1, 32, None);
        let dispatcher = pool.dispatcher();
        let table = write_table_read_once(&dir, dispatcher, 4, write_deletes, &events);

        let let_go = Some(drop_cached_deletes_at_every_claim());
        let scan = table_input_with_filter(dispatcher, &table, Projection::all(1), false, let_go);
        let batches = scan.collect().unwrap();

        assert_eq!(
            sorted_values(&batches),
            list_values_left_of_files_read_once(4)
        );
        // The positions are read once for each file, of two row groups.
        assert_eq!(events.lock().unwrap().len(), 4);
        pool.exit();
    }
}

/// A filter that prunes every row group. With `lets_go_of_cached_deletes`
/// it first has the caches let go of every file's deleted rows, as
/// [`drop_cached_deletes_at_every_claim`] does: a scan that asked the
/// caches for them after that would find none and have them read.
fn prune_every_row_group(lets_go_of_cached_deletes: bool) -> RowGroupFilter {
    let let_go = drop_cached_deletes_at_every_claim();
    Arc::new(move |row_group| {
        if lets_go_of_cached_deletes {
            let_go(row_group);
        }
        false
    })
}

#[test]
fn the_deleted_rows_of_a_file_in_memory_whose_row_groups_are_all_pruned_are_left_where_they_are() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        for lets_go_of_cached_deletes in [false, true] {
            let dir = TempDir::new().unwrap();
            let events = ScanEvents::default();
            let pool = Dispatch::spin_up(1, 32, None);
            let dispatcher = pool.dispatcher();
            let table = write_table_read_once(&dir, dispatcher, 4, write_deletes, &events);

            let prune = Some(prune_every_row_group(lets_go_of_cached_deletes));
            let scan =
                table_input_with_filter(dispatcher, &table, Projection::all(1), false, prune);
            let batches = scan.collect().unwrap();

            assert!(sorted_values(&batches).is_empty());
            assert!(events.lock().unwrap().is_empty());
            pool.exit();
        }
    }
}

#[test]
fn the_deleted_rows_of_a_file_to_read_whose_row_groups_are_all_pruned_are_left_where_they_are() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = Dispatch::spin_up(1, 32, None);
        let dispatcher = pool.dispatcher();
        let table = write_table_read_once(&dir, dispatcher, 4, write_deletes, &events);
        dispatcher
            .run_on_worker(|| dispatch::memory_ctx().page_caches().decompressed.clear())
            .unwrap();

        let prune = Some(prune_every_row_group(false));
        let scan = table_input_with_filter(dispatcher, &table, Projection::all(1), false, prune);
        let batches = scan.collect().unwrap();

        assert!(sorted_values(&batches).is_empty());
        assert!(events.lock().unwrap().is_empty());
        pool.exit();
    }
}

#[test]
fn a_scan_a_limit_abandons_reads_the_deleted_positions_of_no_file_it_has_left() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = Dispatch::spin_up(1, 32, None);
        let dispatcher = pool.dispatcher();
        let table = write_table_read_once(&dir, dispatcher, 8, write_deletes, &events);
        let offered = AtomicUsize::new(0);
        let let_go = drop_cached_deletes_at_every_claim();
        // The first file's two row groups are offered as it is claimed, and
        // its one live row in memory is all the limit takes.
        let let_go_after_the_first_file: RowGroupFilter = Arc::new(move |row_group| {
            offered.fetch_add(1, Ordering::Relaxed) < 2 || let_go(row_group)
        });

        let scan = table_input_with_filter(
            dispatcher,
            &table,
            Projection::all(1),
            false,
            Some(let_go_after_the_first_file),
        );
        let batches = scan.limit(1, 0).collect().unwrap();

        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        assert!(events.lock().unwrap().is_empty());
        pool.exit();
    }
}

#[test]
fn several_workers_have_the_deleted_positions_read_that_the_caches_let_go_of_before_their_claims() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = spin_up_four_workers();
        let dispatcher = pool.dispatcher();
        let row_groups: Vec<Vec<i64>> = (0..16).map(|value| vec![value, value + 100]).collect();
        let data = write_data_file(&dir, "data.parquet", &row_groups);
        let deletes = write_deletes(&dir, "data.parquet", 0, &events);
        let table = table_of(vec![(data, deletes)]);
        scan_sorted_values(dispatcher, &table);

        let let_go = Some(drop_cached_deletes_at_every_claim());
        let scan = table_input_with_filter(dispatcher, &table, Projection::all(1), false, let_go);
        let batches = scan.collect().unwrap();

        let live: Vec<i64> = (1..16).chain(100..116).collect();
        assert_eq!(sorted_values(&batches), live);
        pool.exit();
    }
}

#[test]
fn a_scan_finishes_whose_last_row_group_in_memory_waits_for_a_read_of_deleted_positions() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let pool = spin_up_four_workers();
        let dispatcher = pool.dispatcher();
        let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3]]);
        let deletes = write_deletes(&dir, "data.parquet", 0, &ScanEvents::default());
        let table = table_of(vec![(data, deletes)]);
        scan_sorted_values(dispatcher, &table);

        let let_go = Some(drop_cached_deletes_at_every_claim());
        let scan = table_input_with_filter(dispatcher, &table, Projection::all(1), false, let_go);
        let batches = scan.collect().unwrap();

        assert_eq!(sorted_values(&batches), vec![2, 3]);
        pool.exit();
    }
}

#[test]
fn a_scan_finishes_whose_last_row_group_to_read_waits_for_a_read_of_deleted_positions() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let pool = spin_up_four_workers();
        let dispatcher = pool.dispatcher();
        let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3]]);
        let deletes = write_deletes(&dir, "data.parquet", 0, &ScanEvents::default());
        let table = table_of(vec![(data, deletes)]);
        scan_sorted_values(dispatcher, &table);
        dispatcher
            .run_on_worker(|| dispatch::memory_ctx().page_caches().decompressed.clear())
            .unwrap();

        let let_go = Some(drop_cached_deletes_at_every_claim());
        let scan = table_input_with_filter(dispatcher, &table, Projection::all(1), false, let_go);
        let batches = scan.collect().unwrap();

        assert_eq!(sorted_values(&batches), vec![2, 3]);
        pool.exit();
    }
}

#[test]
fn a_scan_in_a_keys_order_has_the_deleted_positions_read_that_the_caches_let_go_of() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = spin_up_four_workers();
        let dispatcher = pool.dispatcher();
        let table = write_table_read_once(&dir, dispatcher, 24, write_deletes, &events);

        let batches = table_input_with_filter_and_eq_predicates(
            dispatcher,
            &table,
            Projection::all(1),
            false,
            Some(drop_cached_deletes_at_every_claim()),
            Some(ScanOrder {
                column_idx: 0,
                descending: false,
            }),
            Arc::default(),
        )
        .collect()
        .unwrap();

        assert_eq!(
            sorted_values(&batches),
            list_values_left_of_files_read_once(24)
        );
        pool.exit();
    }
}

#[test]
fn a_scan_reads_again_the_deleted_positions_whose_rows_the_cache_let_go_of() {
    for write_deletes in WAYS_TO_STORE_DELETES {
        let dir = TempDir::new().unwrap();
        let events = ScanEvents::default();
        let pool = spin_up_four_workers();
        let dispatcher = pool.dispatcher();
        let table = write_table_read_once(&dir, dispatcher, 4, write_deletes, &events);
        drop_cached_deleted_rows(dispatcher);

        let batches = table_input(dispatcher, &table, Projection::all(1), false)
            .collect()
            .unwrap();

        assert_eq!(
            sorted_values(&batches),
            list_values_left_of_files_read_once(4)
        );
        assert_eq!(events.lock().unwrap().len(), 4);
        pool.exit();
    }
}

#[test]
fn a_scan_a_limit_abandons_stops_with_deleted_positions_still_to_be_read() {
    let dir = TempDir::new().unwrap();
    let table = write_files_with_positions_stored_both_ways(&dir);

    let batches = table_input(four_worker_dispatcher(), &table, Projection::all(1), false)
        .limit(1, 0)
        .collect()
        .unwrap();

    let rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(rows, 1);
}

/// Eight data files of three rows in two row groups, every other one with
/// its second row deleted by a blob named `deleted-….bin`, and the
/// values a scan of them returns.
fn write_files_with_blobs(dir: &TempDir) -> (Arc<ParquetTable>, Vec<i64>) {
    let files = (0..8)
        .map(|file| {
            let name = format!("data-{file}.parquet");
            let first = file * 100;
            let data = write_data_file(dir, &name, &[vec![first, first + 1], vec![first + 2]]);
            let blob = (file % 2 == 0)
                .then(|| write_blob_of_positions(dir, &format!("deleted-{file}.bin"), &[1]));
            (data, blob.and_then(deletes_in_a_blob))
        })
        .collect();
    let live = (0..8)
        .flat_map(|file| {
            let first = file * 100;
            let second = (file % 2 == 1).then_some(first + 1);
            [Some(first), second, Some(first + 2)].into_iter().flatten()
        })
        .collect();
    (table_of(files), live)
}

#[test]
fn every_scan_of_many_of_files_with_blobs_returns_each_live_row_once() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (table, live) = write_files_with_blobs(&dir);

    let scans: Vec<Vec<i64>> = (0..200)
        .map(|_| scan_sorted_values(pool.dispatcher(), &table))
        .collect();

    assert!(scans.iter().all(|values| *values == live));
    pool.exit();
}

#[test]
fn a_scan_keeps_the_deleted_rows_of_files_whose_positions_are_in_blobs() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (table, live) = write_files_with_blobs(&dir);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, live);
    assert!(!is_cache_of_deleted_rows_empty(pool.dispatcher()));
    pool.exit();
}

#[test]
fn a_scan_fails_on_a_blob_that_is_no_roaring_bitmap() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let path = dir.path().join("deleted.bin");
    std::fs::write(&path, [0xFF; 40]).unwrap();
    let table = table_of(vec![(
        data,
        deletes_in_a_blob(blob_of_positions_at(path, 40, 0)),
    )]);

    let scan = table_input(test_dispatcher(), &table, Projection::all(1), false).collect();

    let error = scan.unwrap_err().to_string();
    assert!(error.contains("unknown bitmap cookie"), "{error}");
}

#[test]
fn a_scan_reads_no_blob_of_files_whose_deleted_rows_a_scan_before_it_kept() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (table, live) = write_files_with_blobs(&dir);
    scan_sorted_values(pool.dispatcher(), &table);
    leave_no_deleted_positions_to_read(&dir, "bin", pool.dispatcher());

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, live);
    pool.exit();
}

#[test]
fn a_scan_fails_on_a_blob_naming_a_position_past_the_files_last_row() {
    let dir = TempDir::new().unwrap();
    let data = write_data_file(&dir, "data.parquet", &[vec![1, 2, 3], vec![4, 5]]);
    let blob = write_blob_of_positions(&dir, "deleted.bin", &[0, 5]);
    let table = table_of(vec![(data, deletes_in_a_blob(blob))]);

    let scan = table_input(test_dispatcher(), &table, Projection::all(1), false).collect();

    let error = scan.unwrap_err().to_string();
    assert!(error.contains("position 5"), "{error}");
}

#[test]
fn a_scan_drops_the_rows_of_a_blob_of_many_positions_in_every_kind_of_container() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (data, rows) = write_data_file_of_many_rows(&dir);
    let deleted = list_positions_of_every_container_kind();
    let positions: Vec<u64> = deleted.iter().collect();
    let blob = write_blob_of_positions(&dir, "deleted.bin", &positions);
    let table = table_of(vec![(data, deletes_in_a_blob(blob))]);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(values, list_rows_left_live(&rows, &deleted));
    pool.exit();
}

/// A data file named `data.parquet` under `dir` of the rows 0 to 199999 in
/// row groups of 30000, which start and end inside the containers of its
/// deleted positions, and its rows.
fn write_data_file_of_many_rows(dir: &TempDir) -> (FileRowGroups, Vec<i64>) {
    let rows: Vec<i64> = (0..200_000).collect();
    let row_groups: Vec<Vec<i64>> = rows.chunks(30_000).map(<[i64]>::to_vec).collect();
    (write_data_file(dir, "data.parquet", &row_groups), rows)
}

/// Positions of the file of [`write_data_file_of_many_rows`] that a roaring
/// bitmap holds in a bitmap container, an array container and a run
/// container.
fn list_positions_of_every_container_kind() -> RoaringTreemap {
    let mut deleted: RoaringTreemap = (0..70_000u64).filter(|row| row % 3 == 0).collect();
    deleted.extend([100_000, 100_017]);
    deleted.insert_range(150_000..150_500);
    deleted
}

/// The `rows`, each its own position in its file, that `deleted` leaves.
fn list_rows_left_live(rows: &[i64], deleted: &RoaringTreemap) -> Vec<i64> {
    let is_live = |row: &&i64| !deleted.contains(**row as u64);
    rows.iter().filter(is_live).copied().collect()
}

#[test]
fn a_scan_drops_the_rows_parquet_files_of_many_positions_name_in_every_kind_of_container() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (data, rows) = write_data_file_of_many_rows(&dir);
    let deleted = list_positions_of_every_container_kind();
    let positions: Vec<i64> = deleted.iter().map(|position| position as i64).collect();
    let positions =
        write_parquet_file_of_positions(&dir, "positions.parquet", "data.parquet", &[&positions]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![positions]))]);

    let gathered = scan_sorted_values(pool.dispatcher(), &table);
    let kept = scan_sorted_values(pool.dispatcher(), &table);

    assert_eq!(gathered, list_rows_left_live(&rows, &deleted));
    assert_eq!(kept, gathered);
    pool.exit();
}

#[test]
fn a_scan_adds_a_parquet_file_of_positions_to_kept_rows_of_every_kind_of_container() {
    let pool = spin_up_four_workers();
    let dir = TempDir::new().unwrap();
    let (data, rows) = write_data_file_of_many_rows(&dir);
    let mut deleted = list_positions_of_every_container_kind();
    let positions: Vec<i64> = deleted.iter().map(|position| position as i64).collect();
    let first = write_parquet_file_of_positions(
        &dir,
        "deleted-first.parquet",
        "data.parquet",
        &[&positions],
    );
    let earlier_deletes = deletes_in_parquet_files(vec![first.clone()]);
    let earlier_table = table_of(vec![(share_file(&data), earlier_deletes)]);
    scan_sorted_values(pool.dispatcher(), &earlier_table);
    leave_no_deleted_positions_to_read(&dir, "parquet", pool.dispatcher());
    let added: Vec<i64> = vec![1, 69_999, 100_001, 149_999, 150_500, 199_999];
    let second = write_parquet_file_of_positions(&dir, "added.parquet", "data.parquet", &[&added]);
    let table = table_of(vec![(data, deletes_in_parquet_files(vec![first, second]))]);

    let values = scan_sorted_values(pool.dispatcher(), &table);

    deleted.extend(added.iter().map(|position| *position as u64));
    assert_eq!(values, list_rows_left_live(&rows, &deleted));
    pool.exit();
}
