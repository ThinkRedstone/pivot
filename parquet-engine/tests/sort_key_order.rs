//! Read back compacted Parquet pages to check the merge and the values it gathered.

#[path = "sort_key_order/fallback.rs"]
mod fallback;

use std::fs::File;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StructArray};
use arrow_schema::{DataType, Field, Schema};
use dispatch::io::FileRange;
use dispatch::{DataFlowDispatcher, Dispatch, Projection};
use object_storage::DataFile;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::page_index::offset_index::PageLocation;
use parquet::file::properties::WriterProperties;
use parquet_engine::writing::ROW_GROUP_ROWS;
#[path = "sort_key_order/upload.rs"]
mod upload;
use parquet_engine::writing::compactions::{MultipartError, SortKeyOrderError};
use parquet_engine::{
    CheckedRoaringBitmap, DataFileDeletes, DeletedPositionsBlob, ParquetTable,
    QueryRowGroupMetadata, RowSelection, TableColumns, load_file_row_groups,
};
use tempfile::TempDir;
use upload::compact;

const OUTPUT_ROW_GROUP_ROWS: usize = 8;
const ROWS_IN_FIRST_FETCH: usize = 16 * OUTPUT_ROW_GROUP_ROWS;
const ROWS_IN_LATER_FETCHES: usize = 64 * OUTPUT_ROW_GROUP_ROWS;

/// Most tests share four workers. Allow enough buffers for simultaneous
/// compactions on hosts where the test harness runs the whole suite at once.
fn test_dispatcher() -> &'static DataFlowDispatcher {
    const SHARED_TEST_BUFFERS: usize = 1024;
    static DISPATCH: OnceLock<Dispatch> = OnceLock::new();
    DISPATCH
        .get_or_init(|| Dispatch::spin_up(4, SHARED_TEST_BUFFERS, None))
        .dispatcher()
}

/// Read footers in a separate cache. For small fixtures the footer probe
/// covers the entire file, which would make even cold scans hit the cache.
fn footer_dispatcher() -> &'static DataFlowDispatcher {
    const FOOTER_BUFFERS: usize = 64;
    static DISPATCH: OnceLock<Dispatch> = OnceLock::new();
    DISPATCH
        .get_or_init(|| Dispatch::spin_up(1, FOOTER_BUFFERS, None))
        .dispatcher()
}

/// A row group with the columns `key` and `second_key`. Each entry of
/// `keys` is one row.
fn row_group(keys: &[(Option<i64>, i64)]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("second_key", DataType::Int64, false),
    ]));
    let first_keys: ArrayRef = Arc::new(Int64Array::from_iter(keys.iter().map(|key| key.0)));
    let second_keys: ArrayRef =
        Arc::new(Int64Array::from_iter_values(keys.iter().map(|key| key.1)));
    RecordBatch::try_new(schema, vec![first_keys, second_keys]).unwrap()
}

/// Store the key as a payload too so tests can check the gathered values.
fn row_group_of_keys(keys: impl IntoIterator<Item = i64>) -> RecordBatch {
    let keys: Vec<(Option<i64>, i64)> = keys.into_iter().map(|key| (Some(key), key)).collect();
    row_group(&keys)
}

/// Write each entry of `files` as one Parquet file with those row groups,
/// as `properties` says, and open all the files as one table.
fn write_table_with(
    files: &[Vec<RecordBatch>],
    properties: WriterProperties,
) -> (TempDir, Arc<ParquetTable>) {
    let directory = TempDir::new().unwrap();
    let mut paths = Vec::new();
    for (file, row_groups) in files.iter().enumerate() {
        let path = directory.path().join(format!("input-{file}.parquet"));
        let schema = row_groups[0].schema();
        let properties = Some(properties.clone());
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), schema, properties).unwrap();
        for row_group in row_groups {
            writer.write(row_group).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        paths.push(path);
    }
    let table = ParquetTable::from_files(footer_dispatcher(), &paths, &[]).unwrap();
    (directory, Arc::new(table))
}

/// Write each entry of `files` as one Parquet file with those row groups,
/// and open all the files as one table.
fn write_table(files: &[Vec<RecordBatch>]) -> (TempDir, Arc<ParquetTable>) {
    write_table_with(files, WriterProperties::default())
}

/// Read the nullable key and required payload in output row group order.
fn ordered_rows(table: &Arc<ParquetTable>, sort_keys: &[&str]) -> (Vec<Option<i64>>, Vec<i64>) {
    use parquet::data_type::Int64Type;
    let columns = encode_by(table, sort_keys, None);
    let mut keys = Vec::new();
    let mut payload = Vec::new();
    for ((_, column), leaves) in columns {
        if column == 0 {
            let (levels, values) = read_leaf::<Int64Type>(&leaves[0], 1);
            let mut values = values.into_iter();
            keys.extend(
                levels
                    .into_iter()
                    .map(|level| (level == 1).then(|| values.next().unwrap())),
            );
        } else {
            payload.extend(read_leaf::<Int64Type>(&leaves[0], 0).1);
        }
    }
    (keys, payload)
}

#[test]
fn overlapping_files_keep_values_with_their_keys() {
    let left = row_group(&[(Some(1), 40), (Some(4), 30)]);
    let right = row_group(&[(Some(2), 20), (Some(3), 10)]);
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let (keys, values) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, [1, 2, 3, 4].map(Some));
    assert_eq!(values, [40, 20, 10, 30]);
}

#[test]
fn overlap_can_start_in_a_later_row_group() {
    let (_directory, table) = write_table(&[
        vec![row_group_of_keys([1, 2]), row_group_of_keys([3, 6])],
        vec![row_group_of_keys([4, 5])],
    ]);

    let (keys, values) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, [1, 2, 3, 4, 5, 6].map(Some));
    assert_eq!(values, [1, 2, 3, 4, 5, 6]);
}

#[test]
fn merges_overlapping_files_across_prefetch_refills() {
    // More than two rounds of prefetching at 20 groups per file.
    let total_groups = 86;
    let even = (0..total_groups)
        .step_by(2)
        .map(|key| row_group_of_keys([key]))
        .collect();
    let odd = (1..total_groups)
        .step_by(2)
        .map(|key| row_group_of_keys([key]))
        .collect();
    let (_directory, table) = write_table(&[even, odd]);

    let (keys, _) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, (0..total_groups).map(Some).collect::<Vec<_>>());
}

#[test]
fn merges_many_overlapping_files_across_prefetch_refills() {
    // With more than 20 files, each starts with just two groups.
    let file_count = 21;
    let files: Vec<_> = (0..file_count)
        .map(|key| {
            (0..3)
                .map(|group| row_group_of_keys([key + group * file_count]))
                .collect()
        })
        .collect();
    let (_directory, table) = write_table(&files);

    let (keys, _) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, (0..3 * file_count).map(Some).collect::<Vec<_>>());
}

#[test]
fn disjoint_files_follow_key_order() {
    let (_directory, table) = write_table(&[
        vec![row_group_of_keys([7, 8]), row_group_of_keys([9])],
        vec![row_group_of_keys([1, 2]), row_group_of_keys([3])],
    ]);

    let (keys, _) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, [1, 2, 3, 7, 8, 9].map(Some));
}

#[test]
fn null_keys_sort_first() {
    let (_directory, table) = write_table(&[
        vec![row_group(&[(None, 0), (Some(5), 0)])],
        vec![row_group(&[(Some(1), 0), (Some(2), 0)])],
    ]);

    let (keys, _) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, [None, Some(1), Some(2), Some(5)]);
}

#[test]
fn a_column_that_is_null_in_every_file_stays_null() {
    let (_directory, table) = write_table(&[
        vec![row_group(&[(None, 1), (None, 3)])],
        vec![row_group(&[(None, 2), (None, 4)])],
    ]);

    let (values, second_keys) = ordered_rows(&table, &["second_key"]);

    assert_eq!(values, [None; 4]);
    assert_eq!(second_keys, [1, 2, 3, 4]);
}

#[test]
fn a_file_of_nulls_interleaves_with_a_file_of_values() {
    let (_directory, table) = write_table(&[
        vec![row_group(&[(None, 1), (None, 3)])],
        vec![row_group(&[(Some(20), 2), (Some(40), 4)])],
    ]);

    let (values, second_keys) = ordered_rows(&table, &["second_key"]);

    assert_eq!(values, [None, Some(20), None, Some(40)]);
    assert_eq!(second_keys, [1, 2, 3, 4]);
}

#[test]
fn nulls_and_values_of_one_file_keep_their_rows() {
    let (_directory, table) = write_table(&[
        vec![row_group(&[(Some(10), 1), (None, 3), (Some(50), 5)])],
        vec![row_group(&[(None, 2), (Some(40), 4)])],
    ]);

    let (values, second_keys) = ordered_rows(&table, &["second_key"]);

    assert_eq!(values, [Some(10), None, None, Some(40), Some(50)]);
    assert_eq!(second_keys, [1, 2, 3, 4, 5]);
}

#[test]
fn second_key_breaks_ties() {
    let (_directory, table) = write_table(&[
        vec![row_group(&[(Some(1), 2), (Some(1), 5), (Some(2), 1)])],
        vec![row_group(&[(Some(1), 3), (Some(1), 4), (Some(2), 0)])],
    ]);

    let (keys, second_keys) = ordered_rows(&table, &["key", "second_key"]);

    assert_eq!(keys, [1, 1, 1, 1, 2, 2].map(Some));
    assert_eq!(second_keys, [2, 3, 4, 5, 0, 1]);
}

#[test]
fn equal_keys_preserve_row_positions_within_each_input_group() {
    let left = row_group(&[(Some(1), 10), (Some(1), 11), (Some(2), 12)]);
    let right = row_group(&[(Some(1), 20), (Some(1), 21), (Some(2), 22)]);
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let (_, values) = ordered_rows(&table, &["key"]);

    assert!(
        values
            .iter()
            .copied()
            .filter(|&value| value < 20)
            .eq(10..13)
    );
    assert!(
        values
            .iter()
            .copied()
            .filter(|&value| value >= 20)
            .eq(20..23)
    );
}

fn interleaved_files(file_count: i64, rows_per_file: i64) -> Vec<Vec<RecordBatch>> {
    (0..file_count)
        .map(|file| {
            let keys: Vec<_> = (0..rows_per_file)
                .map(|row| row * file_count + file)
                .collect();
            keys.chunks(7_000)
                .map(|chunk| row_group_of_keys(chunk.iter().copied()))
                .collect()
        })
        .collect()
}

#[test]
fn large_merge_preserves_key_order_across_batches() {
    let (_directory, table) = write_table(&interleaved_files(7, 30_000));
    let expected: Vec<_> = (0..210_000).map(Some).collect();

    let (keys, _) = ordered_rows(&table, &["key"]);

    assert_eq!(keys, expected);
}

fn payload_values(table: &Arc<ParquetTable>) -> Vec<i64> {
    encoded_columns(table, Some(OUTPUT_ROW_GROUP_ROWS))
        .into_iter()
        .filter(|((_, column), _)| *column == 1)
        .flat_map(|(_, leaves)| read_leaf::<parquet::data_type::Int64Type>(&leaves[0], 0).1)
        .collect()
}

#[test]
fn gathers_across_files_when_the_second_file_contributes_first() {
    let (_directory, table) = write_table(&[
        vec![row_group_of_keys([2, 4]), row_group_of_keys([6])],
        vec![row_group_of_keys([1, 3]), row_group_of_keys([5])],
    ]);

    let values = payload_values(&table);

    assert_eq!(values, [1, 2, 3, 4, 5, 6]);
}

#[test]
fn gathers_interleaved_inputs_across_the_fetch_boundary() {
    // Leave room for eight rows from each file before the first fetch ends.
    let prefix = row_group_of_keys(std::iter::repeat_n(-1, ROWS_IN_FIRST_FETCH - 16));
    let first_file = vec![prefix, row_group_of_keys((0..40).step_by(2))];
    let second_file = vec![row_group_of_keys((1..40).step_by(2))];
    let (_directory, table) = write_table(&[first_file, second_file]);

    let values = payload_values(&table);

    assert!(values[ROWS_IN_FIRST_FETCH - 16..].iter().copied().eq(0..40));
}

/// The first fetch takes four rows of the final input group, ending inside its second page.
fn table_with_split_last_group(non_key_columns: &[&str]) -> (TempDir, Arc<ParquetTable>) {
    let group = |range: Range<i64>| {
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values(range));
        let columns = std::iter::once("key").chain(non_key_columns.iter().copied());
        RecordBatch::try_from_iter(columns.map(|name| (name, values.clone()))).unwrap()
    };
    let properties = WriterProperties::builder()
        .set_write_batch_size(1)
        .set_data_page_row_count_limit(3)
        .build();
    let split = ROWS_IN_FIRST_FETCH as i64 - 4;
    write_table_with(
        &[vec![group(0..split), group(split..split + 8)]],
        properties,
    )
}

#[test]
fn gathers_the_remainder_of_a_split_input_group() {
    let (_directory, table) = table_with_split_last_group(&["price"]);

    let values = payload_values(&table);

    assert!(values.into_iter().eq(0..ROWS_IN_FIRST_FETCH as i64 + 4));
}

fn page_span(pages: &[PageLocation]) -> FileRange {
    let first = pages.first().unwrap();
    let last = pages.last().unwrap();
    let end = last.offset + last.compressed_page_size as i64;
    FileRange::new(first.offset as usize, (end - first.offset) as usize)
}

fn last_group_page_locations(directory: &TempDir, leaf_index: usize) -> Vec<PageLocation> {
    let file = File::open(directory.path().join("input-0.parquet")).unwrap();
    let options = ArrowReaderOptions::new().with_offset_index_policy(PageIndexPolicy::Required);
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(file, options).unwrap();
    reader.metadata().offset_index().unwrap().last().unwrap()[leaf_index]
        .page_locations()
        .to_vec()
}

fn requested_spans(table: &ParquetTable, group: usize, rows: Range<u32>) -> Vec<FileRange> {
    let request = QueryRowGroupMetadata::new(
        table,
        group,
        RowSelection::Range(rows),
        Arc::new(Projection::columns([1])),
    );
    request
        .projected_leaves()
        .into_iter()
        .map(|leaf| request.selected_pages(leaf).unwrap().data_pages)
        .collect()
}

#[test]
fn requests_include_whole_pages_covering_the_range() {
    let (directory, table) = table_with_split_last_group(&["price"]);
    let pages = last_group_page_locations(&directory, 1);

    let first = requested_spans(&table, 1, 0..4);
    let second = requested_spans(&table, 1, 4..8);

    assert_eq!(first, [page_span(&pages[..2])]);
    assert_eq!(second, [page_span(&pages[1..])]);
}

#[test]
fn without_sort_keys_compaction_preserves_input_order_across_files() {
    let left = row_group(&[(Some(5), 10), (None, 20)]);
    let right = row_group(&[(Some(1), 30)]);
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let (keys, values) = ordered_rows(&table, &[]);

    assert_eq!(keys, [Some(5), None, Some(1)]);
    assert_eq!(values, [10, 20, 30]);
}

#[test]
fn rejects_repeated_sort_columns() {
    let (_directory, table) = write_table(&[vec![row_group_of_keys([1])]]);
    let keys = ["key".into(), "key".into()];

    let result = compact(&table, &keys, None);

    assert!(
        matches!(result, Err(MultipartError::Plan(SortKeyOrderError::DuplicateSortColumn(name))) if name == "key")
    );
}

#[test]
fn without_sort_keys_a_fetch_can_split_an_input_group() {
    let (_directory, table) = table_with_split_last_group(&["price"]);

    let columns = encode_by(&table, &[], Some(OUTPUT_ROW_GROUP_ROWS));

    let values = columns
        .into_iter()
        .filter(|((_, column), _)| *column == 1)
        .flat_map(|(_, leaves)| read_leaf::<parquet::data_type::Int64Type>(&leaves[0], 0).1);
    assert!(values.eq(0..ROWS_IN_FIRST_FETCH as i64 + 4));
}

#[test]
fn a_missing_dictionary_fails_the_read() {
    let (_directory, table) = write_table(&[vec![row_group_of_keys([1, 1, 1])]]);
    let mut group = table.row_groups()[0].as_ref().clone();
    group.columns[1].dictionary_page_offset = None;
    let input = Arc::new(ParquetTable::new(vec![Arc::new(group)]));

    let result = compact(&input, &["key".into()], None);

    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("without a dictionary page")
    );
}

fn change_page_index(
    directory: &TempDir,
    change: impl FnOnce(&mut parquet_engine::thrift::footer::OffsetIndex),
) -> std::path::PathBuf {
    use parquet_engine::thrift::footer::OffsetIndex;
    use parquet_engine::thrift::parquet_thrift::{
        ReadThrift, ThriftCompactOutputProtocol, ThriftSliceInputProtocol, WriteThrift,
    };

    let path = directory.path().join("input-0.parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap()).unwrap();
    let column = reader.metadata().row_group(1).column(1);
    let start = column.offset_index_offset().unwrap() as usize;
    let mut bytes = std::fs::read(path).unwrap();
    let mut index =
        OffsetIndex::read_thrift(&mut ThriftSliceInputProtocol::new(&bytes[start..])).unwrap();
    change(&mut index);
    index
        .write_thrift(&mut ThriftCompactOutputProtocol::new(&mut bytes[start..]))
        .unwrap();
    let corrupted = directory.path().join("bad-offsets.parquet");
    std::fs::write(&corrupted, bytes).unwrap();
    corrupted
}

#[test]
fn rejects_backwards_page_offsets_when_opening_the_file() {
    let (directory, _) = table_with_split_last_group(&["price"]);
    let corrupted = change_page_index(&directory, |index| {
        index.page_locations.reverse();
    });

    let result = ParquetTable::from_files(test_dispatcher(), &[corrupted], &[]);

    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("invalid offset index page")
    );
}

fn compact_with_incorrect_page_boundary(group_rows: usize) -> String {
    let (directory, _) = table_with_split_last_group(&["price"]);
    let path = change_page_index(&directory, |index| {
        index.page_locations[1].first_row_index += 1;
    });
    let table = ParquetTable::from_files(test_dispatcher(), &[path], &[]).unwrap();
    compact(&Arc::new(table), &[], Some(group_rows))
        .unwrap_err()
        .to_string()
}

#[test]
fn rejects_a_page_that_ends_before_the_fetch_boundary() {
    let group_rows = OUTPUT_ROW_GROUP_ROWS;

    let error = compact_with_incorrect_page_boundary(group_rows);

    assert!(
        error.contains("offset index expects page to end at row"),
        "{error}"
    );
}

#[test]
fn rejects_a_shifted_page_inside_a_fetch() {
    let group_rows = OUTPUT_ROW_GROUP_ROWS + 1;

    let error = compact_with_incorrect_page_boundary(group_rows);

    assert!(
        error.contains("offset index expects page to end at row"),
        "{error}"
    );
}

#[test]
fn rejects_unknown_sort_columns() {
    let (_directory, table) = write_table(&[vec![row_group_of_keys([1])]]);

    let result = compact(&table, &["missing".into()], None);

    assert!(matches!(
        result,
        Err(MultipartError::Plan(SortKeyOrderError::SortColumn(_)))
    ));
}

#[test]
fn rejects_invalid_output_row_group_sizes() {
    let (_directory, table) = write_table(&[vec![row_group_of_keys([1])]]);
    let sizes = [0, ROW_GROUP_ROWS + 1];
    let keys = ["key".into()];

    let results = sizes.map(|size| compact(&table, &keys, Some(size)));

    for (size, result) in sizes.into_iter().zip(results) {
        assert!(
            matches!(result, Err(MultipartError::Plan(SortKeyOrderError::InvalidOutputRowGroupRows(rows))) if rows == size)
        );
    }
}

#[test]
fn rejects_deleted_rows() {
    let (directory, _) = write_table(&[vec![row_group_of_keys([1, 2, 3])]]);
    let path = directory.path().join("input-0.parquet");
    let file = DataFile::local(path.clone(), path.metadata().unwrap().len());
    let mut files =
        load_file_row_groups(test_dispatcher(), &[file], TableColumns::by_name([])).unwrap();
    let mut input = files.pop().unwrap();
    let deleted_positions = DataFileDeletes::Blob(DeletedPositionsBlob {
        slice: object_storage::FileSlice {
            file: DataFile::local(directory.path().join("deleted.bin"), 8),
            range: FileRange::new(0, 8),
        },
        check: Arc::new(|bytes: &[bytes::Bytes], row_count| {
            let len = bytes.iter().map(bytes::Bytes::len).sum();
            Ok(CheckedRoaringBitmap::check(bytes, 0..len, row_count)?)
        }),
        deleted_row_count: 0,
    });
    input.mark_deletes(deleted_positions);
    let table = Arc::new(ParquetTable::new(input.row_groups));

    let outcomes = [vec![], vec!["key".into()]].map(|keys| compact(&table, &keys, None));

    for outcome in outcomes {
        assert!(matches!(
            outcome,
            Err(MultipartError::Plan(SortKeyOrderError::DeletedRows))
        ));
    }
}

#[test]
fn adopted_files_gain_the_declared_field_ids_and_missing_columns() {
    use planner::catalog::Column;
    use planner::types::Type;
    let (directory, _) = write_table(&[vec![row_group_of_keys([1, 2])]]);
    let path = directory.path().join("input-0.parquet");
    let file = DataFile::local(path.clone(), path.metadata().unwrap().len());
    let columns = TableColumns::by_field_id(
        ["added", "key"].map(|name| Column {
            name: name.into(),
            col_type: Type::Int64,
        }),
        [17, 23],
    );
    let mut files = load_file_row_groups(test_dispatcher(), &[file], columns.clone()).unwrap();
    let table = Arc::new(ParquetTable::new(files.remove(0).row_groups));

    let bytes =
        upload::compact_with_columns(test_dispatcher(), &table, &["key".into()], None, &columns)
            .unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();
    let ids: Vec<_> = reader
        .parquet_schema()
        .root_schema()
        .get_fields()
        .iter()
        .map(|field| field.get_basic_info().id())
        .collect();
    let rows = reader.build().unwrap().next().unwrap().unwrap();

    assert_eq!(ids, [17, 23]);
    assert_eq!(rows.column(0).null_count(), 2);
    assert_eq!(rows.column(1).as_ref(), &Int64Array::from(vec![1, 2]));
}

#[test]
fn missing_offset_indexes_use_whole_chunks() {
    let properties = WriterProperties::builder()
        .set_offset_index_disabled(true)
        .build();
    let (_directory, table) = write_table_with(&[vec![row_group_of_keys([1, 2, 3])]], properties);

    let rows = ordered_rows(&table, &["key"]);

    assert_eq!(rows, (vec![Some(1), Some(2), Some(3)], vec![1, 2, 3]));
}

fn nested_rows() -> RecordBatch {
    let keys = row_group_of_keys(0..19);
    let pair = StructArray::from(keys.clone());
    RecordBatch::try_from_iter([
        ("key", keys.column(0).clone()),
        ("pair", Arc::new(pair) as ArrayRef),
    ])
    .unwrap()
}

fn declared_pair(fields: [&str; 2]) -> TableColumns {
    use planner::catalog::Column;
    use planner::types::{StructField, Type};
    let children = fields.map(|name| StructField {
        name: name.into(),
        field_type: Type::Int64,
    });
    TableColumns::by_field_id(
        [
            Column {
                name: "key".into(),
                col_type: Type::Int64,
            },
            Column {
                name: "pair".into(),
                col_type: Type::Struct(children.into()),
            },
        ],
        [1, 2],
    )
}

#[test]
fn refuses_to_assign_a_dropped_struct_field_to_its_neighbor() {
    let (_directory, table) = write_table(&[vec![nested_rows()]]);
    let columns = declared_pair(["second_key", "added"]);

    let result = upload::compact_with_columns(test_dispatcher(), &table, &[], None, &columns);

    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("incompatible fields in column pair")
    );
}

#[test]
fn allows_required_struct_fields_to_become_nullable() {
    let (_directory, table) = write_table(&[vec![nested_rows()]]);
    let columns = declared_pair(["key", "second_key"]);

    let bytes =
        upload::compact_with_columns(test_dispatcher(), &table, &[], None, &columns).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();

    assert_eq!(reader.parquet_schema().column(2).max_def_level(), 2);
}

#[test]
fn partial_fetch_requests_both_leaves_of_a_nested_column() {
    let (directory, table) = write_table(&[vec![nested_rows()]]);
    let expected =
        [1, 2].map(|leaf_index| page_span(&last_group_page_locations(&directory, leaf_index)));

    let spans = requested_spans(&table, 0, 0..19);

    assert_eq!(spans, expected);
}

fn rows_with_seven_non_key_columns() -> RecordBatch {
    let values: ArrayRef = Arc::new(Int64Array::from_iter_values(0..16));
    let names = [
        "city", "region", "key", "price", "quantity", "tax", "discount", "total",
    ];
    RecordBatch::try_from_iter(names.map(|name| (name, values.clone()))).unwrap()
}

#[test]
fn encodes_every_column_without_waiting_for_flushes() {
    let (_directory, table) = write_table(&[vec![rows_with_seven_non_key_columns()]]);

    let columns = encode_by(&table, &["key"], None);

    assert_eq!(columns.len(), 8);
}

#[test]
fn row_groups_store_columns_in_schema_order_even_when_the_sort_key_is_third() {
    let (_directory, table) = write_table(&[vec![rows_with_seven_non_key_columns()]]);

    let bytes = compact(&table, &["key".into()], Some(OUTPUT_ROW_GROUP_ROWS)).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();

    let mut next_offset = b"PAR1".len() as u64;
    for group in reader.metadata().row_groups() {
        for column in group.columns() {
            let (offset, length) = column.byte_range();
            assert_eq!(offset, next_offset);
            next_offset += length;
        }
    }
}

fn warm_columns(table: &Arc<ParquetTable>, columns: &[usize]) {
    parquet_engine::table_input(
        test_dispatcher(),
        table,
        Projection::columns(columns.iter().copied()),
        false,
    )
    .collect()
    .unwrap();
}

#[test]
fn compaction_reuses_warm_sort_keys_and_payload_pages() {
    let properties = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::SNAPPY)
        .build();
    let (directory, table) = write_table_with(&[vec![row_group_of_keys(0..1000)]], properties);
    warm_columns(&table, &[0, 1]);
    File::create(directory.path().join("input-0.parquet")).unwrap();

    let (_, values) = ordered_rows(&table, &["key"]);

    assert_eq!(values, (0..1000).collect::<Vec<_>>());
}

#[test]
fn compaction_joins_a_cached_page_prefix_to_a_direct_read() {
    use std::io::Write;
    let properties = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let (directory, table) = write_table_with(&[vec![row_group_of_keys(0..2000)]], properties);
    warm_columns(&table, &[0]);
    // The last block of the key column includes the start of the payload.
    // Erase its page header on disk so only the cached prefix is usable.
    let payload_start = table.row_groups()[0].columns[1].data_page_offset as usize;
    let mut file = File::options()
        .write(true)
        .open(directory.path().join("input-0.parquet"))
        .unwrap();
    file.write_all(&vec![0; payload_start + 1]).unwrap();

    let (_, values) = ordered_rows(&table, &["key"]);

    assert_eq!(values, (0..2000).collect::<Vec<_>>());
}

#[test]
fn compaction_does_not_warm_either_query_cache() {
    let properties = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::SNAPPY)
        .build();
    let (directory, table) = write_table_with(&[vec![row_group_of_keys(0..1000)]], properties);
    compact(&table, &["key".into()], None).unwrap();
    File::create(directory.path().join("input-0.parquet")).unwrap();

    let result = parquet_engine::table_input(
        test_dispatcher(),
        &table,
        Projection::columns([0, 1]),
        false,
    )
    .collect();

    assert!(result.is_err());
}

#[test]
fn compaction_decodes_successive_non_key_columns_across_files() {
    let rows = rows_with_seven_non_key_columns();
    let files = [vec![rows.clone()], vec![rows]];
    let properties = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::SNAPPY)
        .build();
    let (_directory, table) = write_table_with(&files, properties);

    let columns = encode_by(&table, &["key"], None);

    assert_eq!(columns.len(), 8);
}

#[test]
fn compaction_decodes_both_leaves_of_a_nested_column() {
    let (_directory, table) = write_table(&[vec![nested_rows()]]);

    let columns = encode_by(&table, &["key"], None);

    assert_eq!(columns.len(), 2);
    assert_eq!(columns[&(0, 1)].len(), 2);
}

#[test]
fn compaction_completes_each_column_in_both_fetches() {
    let (_directory, table) = table_with_split_last_group(&["price", "quantity", "tax"]);
    let groups = (table.total_rows() as usize).div_ceil(OUTPUT_ROW_GROUP_ROWS);

    let columns = encoded_columns(&table, Some(OUTPUT_ROW_GROUP_ROWS));

    for group in 0..groups {
        assert!((0..4).all(|column| columns.contains_key(&(group, column))));
    }
}

#[test]
fn compaction_finishes_when_every_column_is_a_sort_key() {
    let (_directory, table) = write_table(&[vec![row_group_of_keys([1, 2, 3])]]);

    let columns = encode_by(&table, &["second_key", "key"], None);

    assert_eq!(columns.len(), 2);
}

/// Encoded page streams for each leaf, addressed by output group and column.
fn encoded_columns(
    table: &Arc<ParquetTable>,
    output_row_group_rows: Option<usize>,
) -> std::collections::BTreeMap<(usize, usize), Vec<bytes::Bytes>> {
    encode_by(table, &["key"], output_row_group_rows)
}

fn encode_by(
    table: &Arc<ParquetTable>,
    sort_keys: &[&str],
    output_row_group_rows: Option<usize>,
) -> std::collections::BTreeMap<(usize, usize), Vec<bytes::Bytes>> {
    let names = sort_keys
        .iter()
        .map(|name| name.to_string())
        .collect::<Vec<_>>();
    let bytes = compact(table, &names, output_row_group_rows).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();
    let schema = reader.parquet_schema();
    let mut columns = std::collections::BTreeMap::new();
    for (group_index, group) in reader.metadata().row_groups().iter().enumerate() {
        for (leaf_index, chunk) in group.columns().iter().enumerate() {
            let column_index = schema.get_column_root_idx(leaf_index);
            let (offset, length) = chunk.byte_range();
            columns
                .entry((group_index, column_index))
                .or_insert_with(Vec::new)
                .push(bytes.slice(offset as usize..(offset + length) as usize));
        }
    }
    columns
}

/// Read the emitted pages independently using parquet-rs.
fn page_reader<T: parquet::data_type::DataType>(
    bytes: &bytes::Bytes,
    max_level: i16,
) -> (
    parquet::schema::types::ColumnDescPtr,
    parquet::file::serialized_reader::SerializedPageReader<bytes::Bytes>,
) {
    use parquet::basic::Compression;
    use parquet::file::metadata::ColumnChunkMetaData;
    use parquet::file::serialized_reader::SerializedPageReader;
    use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type};

    let primitive = Type::primitive_type_builder("value", T::get_physical_type())
        .build()
        .unwrap();
    let descriptor = Arc::new(ColumnDescriptor::new(
        Arc::new(primitive),
        max_level,
        0,
        ColumnPath::from("value"),
    ));
    let compression = match std::env::var("PIVOT_PAGE_CODEC").as_deref() {
        Ok("lz4") => Compression::LZ4_RAW,
        Ok("zstd") => Compression::ZSTD(Default::default()),
        _ => Compression::SNAPPY,
    };
    let metadata = ColumnChunkMetaData::builder(descriptor.clone())
        .set_total_compressed_size(bytes.len() as i64)
        .set_compression(compression)
        .build()
        .unwrap();
    let pages = SerializedPageReader::new(Arc::new(bytes.clone()), &metadata, ROW_GROUP_ROWS, None)
        .unwrap();
    (descriptor, pages)
}

fn read_leaf<T: parquet::data_type::DataType>(
    bytes: &bytes::Bytes,
    max_level: i16,
) -> (Vec<i16>, Vec<T::T>) {
    use parquet::column::reader::ColumnReaderImpl;
    let (descriptor, pages) = page_reader::<T>(bytes, max_level);
    let mut reader = ColumnReaderImpl::<T>::new(descriptor, Box::new(pages));
    let mut levels = Vec::new();
    let mut values = Vec::new();
    reader
        .read_records(ROW_GROUP_ROWS, Some(&mut levels), None, &mut values)
        .unwrap();
    (levels, values)
}

fn labelled_rows(keys: [i64; 2], labels: [Option<&str>; 2]) -> RecordBatch {
    let keys: ArrayRef = Arc::new(Int64Array::from(keys.to_vec()));
    let labels: ArrayRef = Arc::new(arrow_array::StringArray::from(labels.to_vec()));
    let pair = StructArray::from(
        RecordBatch::try_from_iter([("number", keys.clone()), ("label", labels.clone())]).unwrap(),
    );
    RecordBatch::try_from_iter([
        ("key", keys),
        ("label", labels),
        ("pair", Arc::new(pair) as ArrayRef),
    ])
    .unwrap()
}

#[test]
fn encodes_nullable_strings_and_structs_in_key_order() {
    use parquet::data_type::{ByteArrayType, Int64Type};
    let first = labelled_rows([1, 3], [Some("one"), None]);
    let second = labelled_rows([2, 4], [Some("two"), Some("a longer fourth label")]);
    let (_directory, table) = write_table(&[vec![second], vec![first]]);

    let columns = encoded_columns(&table, None);
    let (levels, labels) = read_leaf::<ByteArrayType>(&columns[&(0, 1)][0], 1);
    let pair = &columns[&(0, 2)];

    assert_eq!(levels, [1, 1, 0, 1]);
    assert_eq!(
        labels
            .iter()
            .map(|value| value.as_utf8().unwrap())
            .collect::<Vec<_>>(),
        ["one", "two", "a longer fourth label"]
    );
    assert_eq!(read_leaf::<Int64Type>(&pair[0], 0).1, [1, 2, 3, 4]);
    assert_eq!(read_leaf::<ByteArrayType>(&pair[1], 1), (levels, labels));
}

fn alternating_rows(start: i64) -> RecordBatch {
    let keys = (start..ROW_GROUP_ROWS as i64 + 3).step_by(2);
    row_group(&keys.map(|key| (Some(key), -key)).collect::<Vec<_>>())
}

#[test]
fn encodes_interleaved_files_across_an_output_group_boundary() {
    let files = [vec![alternating_rows(0)], vec![alternating_rows(1)]];
    let (_directory, table) = write_table(&files);

    let columns = encoded_columns(&table, None);

    assert_eq!(columns.len(), 4);
    for ((group, column), leaves) in columns {
        let start = group * ROW_GROUP_ROWS;
        let keys = (start as i64..ROW_GROUP_ROWS as i64 + 3).take(ROW_GROUP_ROWS);
        let expected = keys.map(|key| if column == 0 { key } else { -key });
        let (_, values) =
            read_leaf::<parquet::data_type::Int64Type>(&leaves[0], i16::from(column == 0));
        assert!(values.into_iter().eq(expected));
    }
}

#[test]
fn splits_decoded_columns_across_multiple_output_groups() {
    use parquet::data_type::Int64Type;
    let first = row_group(&[(Some(1), 10), (Some(6), 60)]);
    let second = row_group(&[
        (Some(2), 20),
        (Some(3), 30),
        (Some(4), 40),
        (Some(5), 50),
        (Some(7), 70),
    ]);
    let (_directory, table) = write_table(&[vec![first], vec![second]]);

    let columns = encoded_columns(&table, Some(2));

    let values = |group| read_leaf::<Int64Type>(&columns[&(group, 1)][0], 0).1;
    assert_eq!(values(0), [10, 20]);
    assert_eq!(values(1), [30, 40]);
    assert_eq!(values(2), [50, 60]);
    assert_eq!(values(3), [70]);
}

#[test]
fn gathers_one_input_group_across_three_fetches() {
    let rows = row_group_of_keys(0..(ROWS_IN_FIRST_FETCH + ROWS_IN_LATER_FETCHES + 1) as i64);
    let (_directory, table) = write_table(&[vec![rows]]);

    let values = payload_values(&table);

    assert!(
        values
            .into_iter()
            .eq(0..(ROWS_IN_FIRST_FETCH + ROWS_IN_LATER_FETCHES + 1) as i64)
    );
}

#[test]
fn compaction_completes_three_fetches() {
    let rows = row_group_of_keys(0..(ROWS_IN_FIRST_FETCH + ROWS_IN_LATER_FETCHES + 1) as i64);
    let (_directory, table) = write_table(&[vec![rows]]);
    let groups = (table.total_rows() as usize).div_ceil(OUTPUT_ROW_GROUP_ROWS);

    let columns = encoded_columns(&table, Some(OUTPUT_ROW_GROUP_ROWS));

    for group in 0..groups {
        assert!((0..2).all(|column| columns.contains_key(&(group, column))));
    }
}

fn rows_with_long_labels(start: i64) -> RecordBatch {
    let keys = (start..12_000).step_by(2);
    let labels =
        arrow_array::StringArray::from_iter_values(keys.clone().map(|key| format!("{key:0100}")));
    let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(keys));
    RecordBatch::try_from_iter([("key", numbers), ("label", Arc::new(labels) as ArrayRef)]).unwrap()
}

#[test]
fn encoding_resumes_in_merge_order_across_data_pages() {
    let files = [
        vec![rows_with_long_labels(0)],
        vec![rows_with_long_labels(1)],
    ];
    let (_directory, table) = write_table(&files);

    let columns = encoded_columns(&table, None);
    let (_, labels) = read_leaf::<parquet::data_type::ByteArrayType>(&columns[&(0, 1)][0], 0);

    assert_eq!(labels.len(), 12_000);
    for (key, label) in labels.iter().enumerate() {
        assert_eq!(label.as_utf8().unwrap(), format!("{key:0100}"));
    }
}

fn repeated_labels(start: i64, label: &str) -> RecordBatch {
    let keys = Int64Array::from_iter_values((start..32).step_by(2));
    let labels = arrow_array::StringArray::from(vec![label; 16]);
    RecordBatch::try_from_iter([
        ("key", Arc::new(keys) as ArrayRef),
        ("label", Arc::new(labels) as ArrayRef),
    ])
    .unwrap()
}

#[test]
fn repeated_labels_round_trip_in_merged_order() {
    let files = [
        vec![repeated_labels(0, "left")],
        vec![repeated_labels(1, "right")],
    ];
    let (_directory, table) = write_table(&files);

    let columns = encoded_columns(&table, None);
    let (_, labels) = read_leaf::<parquet::data_type::ByteArrayType>(&columns[&(0, 1)][0], 0);

    let labels: Vec<_> = labels
        .iter()
        .map(|label| label.as_utf8().unwrap())
        .collect();
    assert_eq!(labels, ["left", "right"].repeat(16));
}

#[test]
fn compaction_uses_dictionary_and_delta_pages() {
    use parquet::basic::Encoding;
    use parquet::data_type::{ByteArrayType, Int64Type};
    let files = [
        vec![repeated_labels(0, "left")],
        vec![repeated_labels(1, "right")],
    ];
    let (_directory, table) = write_table(&files);

    let columns = encoded_columns(&table, None);
    let (_, mut keys) = page_reader::<Int64Type>(&columns[&(0, 0)][0], 0);
    let (_, mut labels) = page_reader::<ByteArrayType>(&columns[&(0, 1)][0], 0);

    assert_eq!(
        keys.next().unwrap().unwrap().encoding(),
        Encoding::DELTA_BINARY_PACKED
    );
    assert!(labels.next().unwrap().unwrap().is_dictionary_page());
    assert_eq!(
        labels.next().unwrap().unwrap().encoding(),
        Encoding::RLE_DICTIONARY
    );
}

fn rows_with_mixed_leaves(start: i64, side: &str) -> RecordBatch {
    let rows = rows_with_long_labels(start);
    let repeated: ArrayRef = Arc::new(arrow_array::StringArray::from(vec![side; rows.num_rows()]));
    let pair = RecordBatch::try_from_iter([("side", repeated), ("label", rows.column(1).clone())])
        .unwrap();
    let pair: ArrayRef = Arc::new(StructArray::from(pair));
    RecordBatch::try_from_iter([("key", rows.column(0).clone()), ("pair", pair)]).unwrap()
}

#[test]
fn assembles_dictionary_and_multi_page_leaves_in_schema_order() {
    use parquet::data_type::ByteArrayType;
    let left = rows_with_mixed_leaves(0, "left");
    let right = rows_with_mixed_leaves(1, "right");
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let columns = encoded_columns(&table, None);
    let pair = &columns[&(0, 1)];
    let (_, sides) = read_leaf::<ByteArrayType>(&pair[0], 0);
    let (_, labels) = read_leaf::<ByteArrayType>(&pair[1], 0);

    assert_eq!((sides.len(), labels.len()), (12_000, 12_000));
    for (key, (side, label)) in sides.iter().zip(labels).enumerate() {
        assert_eq!(side.as_utf8().unwrap(), ["left", "right"][key % 2]);
        assert_eq!(label.as_utf8().unwrap(), format!("{key:0100}"));
    }
}

#[test]
fn slices_nullable_leaves_at_output_group_boundaries() {
    use parquet::data_type::ByteArrayType;
    let left = labelled_rows([1, 3], [None, Some("third")]);
    let right = labelled_rows([2, 4], [None, Some("fourth")]);
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let columns = encoded_columns(&table, Some(2));
    let first = read_leaf::<ByteArrayType>(&columns[&(0, 2)][1], 1);
    let (levels, labels) = read_leaf::<ByteArrayType>(&columns[&(1, 2)][1], 1);

    assert_eq!(first, (vec![0, 0], vec![]));
    assert_eq!(levels, [1, 1]);
    assert_eq!(labels[0].as_utf8().unwrap(), "third");
    assert_eq!(labels[1].as_utf8().unwrap(), "fourth");
}

/// Encode each input separately so its documents determine its typed paths.
fn variant_table(files: &[&[&str]]) -> (TempDir, Arc<ParquetTable>) {
    use parquet_engine::writing::{Partitioning, encode_record_batches_spec};
    let directory = TempDir::new().unwrap();
    let mut paths = Vec::new();
    for (file, documents) in files.iter().enumerate() {
        let json: ArrayRef = Arc::new(arrow_array::StringArray::from_iter_values(
            documents.iter().copied(),
        ));
        let variants = parquet_variant_compute::json_to_variant(&json).unwrap();
        let keys = Int64Array::from_iter_values(
            (0..documents.len()).map(|row| (row * files.len() + file) as i64),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            variants.field("attrs"),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(keys), Arc::new(variants.into_inner())],
        )
        .unwrap();
        let input = dispatch::values_input(test_dispatcher(), vec![batch]).record_batches();
        let encoded = encode_record_batches_spec(
            input,
            schema,
            Partitioning::by_columns(&[]),
            Arc::from([]),
            ROW_GROUP_ROWS,
            usize::MAX,
        )
        .map_each(|file| Ok(file.bytes.runs().flatten().copied().collect::<Vec<u8>>()))
        .collect()
        .unwrap();
        let path = directory.path().join(format!("variants-{file}.parquet"));
        std::fs::write(&path, &encoded[0]).unwrap();
        paths.push(path);
    }
    let table = ParquetTable::from_files(footer_dispatcher(), &paths, &[]).unwrap();
    (directory, Arc::new(table))
}

#[test]
fn variant_sampling_and_compaction_share_one_worker() {
    let (_directory, table) = variant_table(&[&[r#"{"id":1}"#]]);
    let dispatch = Dispatch::spin_up(1, 64, None);

    let result = upload::compact_with_columns(
        dispatch.dispatcher(),
        &table,
        &["key".into()],
        None,
        &TableColumns::by_name([]),
    );
    dispatch.exit();

    let reader = ParquetRecordBatchReaderBuilder::try_new(result.unwrap()).unwrap();
    assert_eq!(reader.metadata().file_metadata().num_rows(), 1);
}

#[test]
fn variant_compaction_keeps_the_last_row_after_the_first_fetch() {
    let rows_per_file = ROWS_IN_FIRST_FETCH / 2 + 1;
    let even = vec![r#"{"id":10}"#; rows_per_file];
    let odd = vec![r#"{"id":20}"#; rows_per_file];
    let (_directory, table) = variant_table(&[&even, &odd]);

    let columns = encoded_columns(&table, Some(OUTPUT_ROW_GROUP_ROWS));

    let last_group = ROWS_IN_FIRST_FETCH / OUTPUT_ROW_GROUP_ROWS;
    let typed = columns[&(last_group, 1)].last().unwrap();
    assert_eq!(
        read_leaf::<parquet::data_type::Int64Type>(typed, 2).1,
        [10, 20]
    );
}

#[test]
fn failed_variant_sampling_returns_the_scan_error() {
    let (directory, table) = variant_table(&[&[r#"{"id":1}"#]]);
    std::fs::write(directory.path().join("variants-0.parquet"), []).unwrap();

    let result = compact(&table, &["key".into()], None);

    assert!(matches!(
        result,
        Err(MultipartError::Plan(SortKeyOrderError::SampleVariants(_)))
    ));
}

#[test]
fn conflicting_variant_types_keep_the_outlier_in_the_fallback() {
    use parquet::data_type::{ByteArrayType, Int64Type};
    let integers = [r#"{"id":1}"#, r#"{"id":3}"#];
    let strings = [r#"{"id":"two"}"#];
    let (_directory, table) = variant_table(&[&integers, &strings]);

    let columns = encoded_columns(&table, None);
    let [metadata, _, fallback, typed] = columns[&(0, 1)].as_slice() else {
        panic!("expected one typed path")
    };
    let metadata = read_leaf::<ByteArrayType>(metadata, 0).1;
    let (levels, values) = read_leaf::<Int64Type>(typed, 2);
    let fallback = read_leaf::<ByteArrayType>(fallback, 2).1;

    assert_eq!(levels, [2, 1, 2]);
    assert_eq!(values, [1, 3]);
    assert_eq!(
        parquet_variant::Variant::try_new(metadata[1].data(), fallback[0].data())
            .unwrap()
            .as_string(),
        Some("two")
    );
}

#[test]
fn reshreds_interleaved_documents_across_record_batches() {
    use parquet::data_type::Int64Type;
    let rows = dispatch::RECORD_BATCH_SIZE + 1;
    let left = vec![r#"{"left":1}"#; rows];
    let right = vec![r#"{"right":2}"#; rows];
    let (_directory, table) = variant_table(&[&left, &right]);

    let columns = encoded_columns(&table, None);
    let [_, _, _, left, _, right] = columns[&(0, 1)].as_slice() else {
        panic!("expected two typed paths")
    };
    let (left_levels, left_values) = read_leaf::<Int64Type>(left, 2);
    let (right_levels, right_values) = read_leaf::<Int64Type>(right, 2);

    assert_eq!(left_levels, [2, 1].repeat(rows));
    assert_eq!(right_levels, [1, 2].repeat(rows));
    assert_eq!(left_values, vec![1; rows]);
    assert_eq!(right_values, vec![2; rows]);
}

#[test]
fn rare_typed_path_returns_to_the_plain_document() {
    use parquet::data_type::ByteArrayType;
    let (_directory, table) = variant_table(&[&[r#"{"id":"rare"}"#], &["{}"; 20]]);

    let columns = encoded_columns(&table, None);
    let [metadata, documents] = columns[&(0, 1)].as_slice() else {
        panic!("expected plain variant documents")
    };
    let metadata = read_leaf::<ByteArrayType>(metadata, 0).1;
    let documents = read_leaf::<ByteArrayType>(documents, 1).1;
    let first = parquet_variant::Variant::try_new(metadata[0].data(), documents[0].data()).unwrap();

    assert_eq!(
        first.as_object().unwrap().get("id").unwrap().as_string(),
        Some("rare")
    );
}

#[test]
fn keeps_shared_nested_fields_when_a_sibling_returns_to_the_fallback() {
    use parquet::data_type::{ByteArrayType, Int64Type};
    let first = [r#"{"user":{"id":1,"old":7}}"#];
    let others = [r#"{"user":{"id":2,"new":9}}"#; 20];
    let (_directory, table) = variant_table(&[&first, &others]);

    let columns = encoded_columns(&table, None);
    let [metadata, _, fallback, _, ids, _, added] = columns[&(0, 1)].as_slice() else {
        panic!("expected two typed fields inside user")
    };
    let metadata = read_leaf::<ByteArrayType>(metadata, 0).1;
    let objects = read_leaf::<ByteArrayType>(fallback, 2).1;
    let first_user =
        parquet_variant::Variant::try_new(metadata[0].data(), objects[0].data()).unwrap();

    assert_eq!(
        first_user
            .as_object()
            .unwrap()
            .get("old")
            .unwrap()
            .as_int64(),
        Some(7)
    );
    assert_eq!(
        read_leaf::<Int64Type>(ids, 3).1,
        [&[1][..], &[2; 20]].concat()
    );
    assert_eq!(read_leaf::<Int64Type>(added, 3).1, [9; 20]);
}

#[test]
fn promotes_a_field_from_the_fallback_beside_a_shared_field() {
    use parquet::data_type::Int64Type;
    let mut first = vec![r#"{"id":1}"#; 20];
    first.push(r#"{"id":2,"score":7}"#);
    let second = [r#"{"id":3,"score":9}"#];
    let (_directory, table) = variant_table(&[&first, &second]);

    let columns = encoded_columns(&table, None);
    let [_, _, _, _, _, scores] = columns[&(0, 1)].as_slice() else {
        panic!("expected id and score")
    };

    assert_eq!(read_leaf::<Int64Type>(scores, 2).1, [9, 7]);
}

#[test]
fn preserves_the_depth_of_empty_objects_in_shredded_variants() {
    use parquet::data_type::Int64Type;
    let rows = [
        r#"{"a":{"b":{"c":1}}}"#,
        r#"{"a":{"b":{}}}"#,
        r#"{"a":{}}"#,
        "{}",
    ];
    let (_directory, table) = variant_table(&[&rows]);

    let columns = encoded_columns(&table, None);
    let deepest = columns[&(0, 1)].last().unwrap();

    // Each present object adds one definition level, even when empty.
    assert_eq!(read_leaf::<Int64Type>(deepest, 4).0, [4, 3, 2, 1]);
}

#[test]
fn nested_siblings_with_different_nulls_share_row_order() {
    use parquet::data_type::{ByteArrayType, Int64Type};
    let left = labelled_rows([1, 4], [None, Some("four")]);
    let right = labelled_rows([2, 3], [Some("two"), None]);
    let (_directory, table) = write_table(&[vec![left], vec![right]]);

    let columns = encoded_columns(&table, None);
    let pair = &columns[&(0, 2)];
    let (levels, labels) = read_leaf::<ByteArrayType>(&pair[1], 1);

    assert_eq!(read_leaf::<Int64Type>(&pair[0], 0).1, [1, 2, 3, 4]);
    assert_eq!(levels, [0, 1, 0, 1]);
    assert_eq!(labels[0].as_utf8().unwrap(), "two");
    assert_eq!(labels[1].as_utf8().unwrap(), "four");
}

#[test]
fn a_scan_releases_more_than_one_window_of_input_groups() {
    let groups = (0..67).map(|key| row_group_of_keys([key])).collect();
    let (_directory, table) = write_table(&[groups]);

    let (_, values) = ordered_rows(&table, &[]);

    assert!(values.into_iter().eq(0..67));
}

#[test]
fn equal_string_view_offsets_in_different_files_keep_distinct_values() {
    let left = "shared prefix, left!";
    let right = "shared prefix, right";
    let files = [
        vec![repeated_labels(0, left)],
        vec![repeated_labels(1, right)],
    ];
    let (_directory, table) = write_table(&files);

    let columns = encoded_columns(&table, None);
    let (_, labels) = read_leaf::<parquet::data_type::ByteArrayType>(&columns[&(0, 1)][0], 0);

    assert!(
        labels
            .iter()
            .map(|label| label.as_utf8().unwrap())
            .eq([left, right].repeat(16))
    );
}

#[test]
fn a_single_nullable_run_resumes_mid_fragment_on_the_next_page() {
    use parquet::data_type::ByteArrayType;
    let keys = row_group_of_keys(0..1500);
    let labels: Vec<_> = (0..1500)
        .map(|key| (key % 4 != 0).then(|| format!("{key:01024}")))
        .collect();
    let strings: ArrayRef = Arc::new(arrow_array::StringArray::from_iter(
        labels.iter().map(Option::as_deref),
    ));
    let rows =
        RecordBatch::try_from_iter([("key", keys.column(0).clone()), ("label", strings)]).unwrap();
    let (_directory, table) = write_table(&[vec![rows]]);

    let columns = encoded_columns(&table, None);
    let (levels, stored) = read_leaf::<ByteArrayType>(&columns[&(0, 1)][0], 1);

    assert!(
        levels
            .into_iter()
            .eq(labels.iter().map(|label| i16::from(label.is_some())))
    );
    assert!(
        stored
            .iter()
            .map(|value| value.as_utf8().unwrap())
            .eq(labels.iter().filter_map(Option::as_deref))
    );
}

/// Assign sorted rows to five files reproducibly, with runs of different
/// lengths and nulls at different positions in each file.
fn irregular_input_files(values: &[Option<i64>]) -> Vec<Vec<RecordBatch>> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut files = vec![Vec::new(); 5];
    for (key, &value) in values.iter().enumerate() {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        let source = hasher.finish() as usize % files.len();
        files[source].push((value, key as i64));
    }
    files
        .iter()
        .map(|rows| rows.chunks(47).map(row_group).collect())
        .collect()
}

#[test]
fn irregular_source_runs_keep_nullable_values_through_fetch_boundaries() {
    let row_count = ROWS_IN_FIRST_FETCH + ROWS_IN_LATER_FETCHES + 19;
    let expected: Vec<_> = (0..row_count as i64)
        .map(|key| (key % 7 != 0).then_some(key))
        .collect();
    let (_directory, table) = write_table(&irregular_input_files(&expected));

    let columns = encode_by(&table, &["second_key"], Some(OUTPUT_ROW_GROUP_ROWS));

    for (group, rows) in expected.chunks(OUTPUT_ROW_GROUP_ROWS).enumerate() {
        let (levels, values) =
            read_leaf::<parquet::data_type::Int64Type>(&columns[&(group, 0)][0], 1);
        assert!(
            levels
                .into_iter()
                .eq(rows.iter().map(|value| i16::from(value.is_some())))
        );
        assert!(values.into_iter().eq(rows.iter().flatten().copied()));
    }
}

#[test]
fn nullable_labels_keep_every_definition_level_across_pages() {
    let nullable_labels = |start| {
        let rows = rows_with_long_labels(start);
        RecordBatch::try_from_iter_with_nullable([
            ("key", rows.column(0).clone(), false),
            ("label", rows.column(1).clone(), true),
        ])
        .unwrap()
    };
    let (_directory, table) = write_table(&[vec![nullable_labels(0)], vec![nullable_labels(1)]]);

    let columns = encoded_columns(&table, None);
    let (levels, labels) = read_leaf::<parquet::data_type::ByteArrayType>(&columns[&(0, 1)][0], 1);

    assert_eq!(levels, vec![1; 12_000]);
    assert_eq!(labels.len(), levels.len());
}

fn compacted_outlier(majority: &str, outlier: &str) -> String {
    use parquet::data_type::ByteArrayType;
    let (_directory, table) = variant_table(&[&[majority; 2], &[outlier]]);
    let columns = encoded_columns(&table, None);
    let [metadata, _, fallback, _] = columns[&(0, 1)].as_slice() else {
        panic!("expected one typed path")
    };
    let metadata = read_leaf::<ByteArrayType>(metadata, 0).1;
    let fallback = read_leaf::<ByteArrayType>(fallback, 2).1;
    let value = parquet_variant::Variant::try_new(metadata[1].data(), fallback[0].data()).unwrap();
    use parquet_variant_json::VariantToJson;
    value.to_json_string().unwrap()
}

#[test]
fn integer_variant_paths_preserve_other_types() {
    let majority = r#"{"id":1}"#;

    let float = compacted_outlier(majority, r#"{"id":1.75}"#);
    let boolean = compacted_outlier(majority, r#"{"id":true}"#);

    assert_eq!(float, "1.75");
    assert_eq!(boolean, "true");
}

#[test]
fn floating_variant_paths_preserve_large_integers() {
    let integer = r#"{"id":9007199254740993}"#;

    let result = compacted_outlier(r#"{"id":1.75}"#, integer);

    assert_eq!(result, "9007199254740993");
}

#[test]
fn overlapping_float_keys_include_nan_outside_footer_bounds() {
    let rows = |keys| {
        let keys: ArrayRef = Arc::new(arrow_array::Float64Array::from_iter_values(keys));
        RecordBatch::try_from_iter([("key", keys)]).unwrap()
    };
    let (_directory, table) = write_table(&[vec![rows(vec![1., f64::NAN])], vec![rows(vec![2.])]]);

    let columns = encoded_columns(&table, None);
    let (_, keys) = read_leaf::<parquet::data_type::DoubleType>(&columns[&(0, 0)][0], 0);

    assert_eq!(&keys[..2], &[1., 2.]);
    assert!(keys[2].is_nan());
}

#[test]
fn overlapping_files_may_disagree_on_sort_key_nullability() {
    let rows = |keys: Vec<Option<i64>>, nullable| {
        let keys: ArrayRef = Arc::new(Int64Array::from(keys));
        RecordBatch::try_from_iter_with_nullable([("key", keys, nullable)]).unwrap()
    };
    let required = rows(vec![Some(1), Some(3)], false);
    let optional = rows(vec![None, Some(2)], true);
    let (_directory, table) = write_table(&[vec![required], vec![optional]]);

    let columns = encoded_columns(&table, None);
    let (levels, keys) = read_leaf::<parquet::data_type::Int64Type>(&columns[&(0, 0)][0], 1);

    assert_eq!(keys, [1, 2, 3]);
    assert_eq!(levels, [0, 1, 1, 1]);
}

fn files_with_reordered_columns() -> (TempDir, Arc<ParquetTable>) {
    let column = |name, values: Vec<i64>| (name, Arc::new(Int64Array::from(values)) as ArrayRef);
    let first =
        RecordBatch::try_from_iter([column("key", vec![1, 5]), column("tag", vec![20, 40])])
            .unwrap();
    let second =
        RecordBatch::try_from_iter([column("tag", vec![2, 4]), column("key", vec![3, 6])]).unwrap();
    write_table(&[vec![first], vec![second]])
}

#[test]
fn reordered_columns_use_the_correct_sort_keys_and_payloads() {
    let (_directory, table) = files_with_reordered_columns();

    let columns = encoded_columns(&table, None);
    let (_, keys) = read_leaf::<parquet::data_type::Int64Type>(&columns[&(0, 0)][0], 0);
    let (_, tags) = read_leaf::<parquet::data_type::Int64Type>(&columns[&(0, 1)][0], 0);

    assert_eq!(keys, [1, 3, 5, 6]);
    assert_eq!(tags, [20, 2, 40, 4]);
}

#[test]
fn reordered_sort_columns_follow_the_declared_key_order() {
    let (_directory, table) = files_with_reordered_columns();

    let columns = encode_by(&table, &["key", "tag"], None);
    let (_, keys) = read_leaf::<parquet::data_type::Int64Type>(&columns[&(0, 0)][0], 0);

    assert_eq!(keys, [1, 3, 5, 6]);
}

/// Move the first index beyond the others and outside their footer probe.
fn file_with_separated_indexes(directory: &TempDir) -> std::path::PathBuf {
    use parquet_engine::thrift::footer::FileMetaData;
    use parquet_engine::thrift::parquet_thrift::{
        ReadThrift, ThriftCompactOutputProtocol, ThriftSliceInputProtocol, WriteThrift,
    };

    const INDEX_GAP: usize = 128 * 1024;
    let mut file = std::fs::read(directory.path().join("input-0.parquet")).unwrap();
    let footer_end = file.len() - b"PAR1".len() - size_of::<u32>();
    let length = u32::from_le_bytes(file[footer_end..].first_chunk().copied().unwrap());
    let footer_start = footer_end - length as usize;
    let mut footer =
        FileMetaData::read_thrift(&mut ThriftSliceInputProtocol::new(&file[footer_start..]))
            .unwrap();
    let column = &mut footer.row_groups[0].columns[0];
    let index = column.find_offset_index().unwrap();
    file.resize(footer_start + INDEX_GAP, 0);
    column.offset_index_offset = Some(file.len() as i64);
    file.extend_from_within(index.offset..index.offset + index.len);
    let start = file.len();
    footer
        .write_thrift(&mut ThriftCompactOutputProtocol::new(&mut file))
        .unwrap();
    file.extend_from_slice(&((file.len() - start) as u32).to_le_bytes());
    file.extend_from_slice(b"PAR1");
    let path = directory.path().join("separated.parquet");
    std::fs::write(&path, file).unwrap();
    path
}

#[test]
fn reads_separated_offset_indexes_in_column_order() {
    let (directory, original) = write_table(&[vec![row_group_of_keys(0..30)]]);
    let path = file_with_separated_indexes(&directory);

    let table = ParquetTable::from_files(test_dispatcher(), &[path], &[]).unwrap();

    for column in 0..2 {
        assert_eq!(
            table.row_groups()[0].list_pages(column),
            original.row_groups()[0].list_pages(column)
        );
    }
}
