//! Scan-side dynamic-filter pruning: a [`RowGroupFilter`] passed to
//! `table_input_with_filter` is consulted as each row group is stolen, and a
//! row group it rejects is never read. We make pruning observable by writing
//! one row group per three rows and asserting a rejected group's values are
//! absent from the scan output.

mod common;

use std::fs::File;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

use common::*;
use dispatch::Projection;
use parquet_engine::{
    RowGroupFilter, RowGroupMetadata, ScanOrder, table_input_with_filter,
    table_input_with_filter_and_eq_predicates,
};

/// Write a single Int64 column with one row group per three rows, so each row
/// group carries distinct min/max statistics.
fn row_group_per_three(
    dispatch: &DispatchGuard,
    rows: &[i64],
) -> (TempDir, Arc<parquet_engine::ParquetTable>) {
    files_of_a_row_group_per_three(dispatch, &[rows.to_vec()])
}

/// A table of one file per element of `files`, each a single Int64 column
/// holding that element's rows, one row group per three of them.
fn files_of_a_row_group_per_three(
    dispatch: &DispatchGuard,
    files: &[Vec<i64>],
) -> (TempDir, Arc<parquet_engine::ParquetTable>) {
    let dir = TempDir::new().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Int64,
        false,
    )]));
    for (file_index, rows) in files.iter().enumerate() {
        let path = dir.path().join(format!("data-{file_index}.parquet"));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(rows.clone()))],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(3))
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), schema.clone(), Some(props))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    let table = parquet_table_from_dir(dispatch, dir.path());
    (dir, table)
}

/// Four files of 150 rows each, 50 row groups a file, whose values repeat
/// across row groups and files.
fn files_of_repeating_values() -> Vec<Vec<i64>> {
    (0..4)
        .map(|file| (0..150).map(|row| (file * 31 + row * 7919) % 97).collect())
        .collect()
}

/// The values of column 0 a scan of `table` returns, sorted.
fn scan_sorted_values(
    dispatch: &DispatchGuard,
    table: &Arc<parquet_engine::ParquetTable>,
    filter: Option<RowGroupFilter>,
    scan_order: Option<ScanOrder>,
) -> Vec<i64> {
    let batches = table_input_with_filter_and_eq_predicates(
        dispatch,
        table,
        Projection::all(1),
        false,
        filter,
        scan_order,
        Arc::new(Vec::new()),
    )
    .collect()
    .unwrap();
    let mut values = collect_i64s(&batches, 0);
    values.sort_unstable();
    values
}

/// Read column 0's min statistic, if present.
fn min_i64(rg: &RowGroupMetadata, col: usize) -> Option<i64> {
    let min = rg.column_statistics(col)?.min()?;
    let (arr, _) = arrow_array::Datum::get(&min);
    let arr = arr.as_any().downcast_ref::<Int64Array>()?;
    (!arr.is_null(0)).then(|| arr.value(0))
}

#[test]
fn row_group_filter_skips_rejected_groups() {
    let dispatch = dispatch(1);
    // Three row groups: [100,101,102], [1,2,3], [200,201,202].
    let (_dir, table) = row_group_per_three(&dispatch, &[100, 101, 102, 1, 2, 3, 200, 201, 202]);

    // Keep only groups whose min is >= 100 — i.e. prune the middle [1,2,3] group.
    let filter: RowGroupFilter =
        Arc::new(|rg: &RowGroupMetadata| min_i64(rg, 0).unwrap_or(0) >= 100);

    let results =
        table_input_with_filter(&dispatch, &table, Projection::all(1), false, Some(filter))
            .collect()
            .unwrap();
    let mut vals = collect_i64s(&results, 0);
    vals.sort_unstable();

    assert_eq!(vals, vec![100, 101, 102, 200, 201, 202]);
}

#[test]
fn no_filter_reads_every_group() {
    let dispatch = dispatch(1);
    let (_dir, table) = row_group_per_three(&dispatch, &[100, 101, 102, 1, 2, 3, 200, 201, 202]);

    // Control: same scan with no filter reads all nine rows.
    let results = table_input_with_filter(&dispatch, &table, Projection::all(1), false, None)
        .collect()
        .unwrap();

    assert_eq!(results.iter().map(|b| b.num_rows()).sum::<usize>(), 9);
}

#[test]
fn plain_and_ordered_scans_over_many_workers_read_every_row_once() {
    let dispatch = dispatch(8);
    let files = files_of_repeating_values();
    let (_dir, table) = files_of_a_row_group_per_three(&dispatch, &files);

    let scans = [
        None,
        Some(ScanOrder {
            column_idx: 0,
            descending: false,
        }),
        Some(ScanOrder {
            column_idx: 0,
            descending: true,
        }),
    ]
    .map(|scan_order| scan_sorted_values(&dispatch, &table, None, scan_order));

    let mut written: Vec<i64> = files.concat();
    written.sort_unstable();
    assert_eq!(scans, [written.clone(), written.clone(), written]);
}

#[test]
fn plain_and_ordered_scans_over_many_workers_skip_the_same_rejected_groups() {
    let dispatch = dispatch(8);
    let files = files_of_repeating_values();
    let (_dir, table) = files_of_a_row_group_per_three(&dispatch, &files);
    let keeps_a_min_of_at_least_20: RowGroupFilter =
        Arc::new(|row_group: &RowGroupMetadata| min_i64(row_group, 0).unwrap() >= 20);

    let scans = [
        None,
        Some(ScanOrder {
            column_idx: 0,
            descending: false,
        }),
        Some(ScanOrder {
            column_idx: 0,
            descending: true,
        }),
    ]
    .map(|scan_order| {
        scan_sorted_values(
            &dispatch,
            &table,
            Some(keeps_a_min_of_at_least_20.clone()),
            scan_order,
        )
    });

    let mut kept: Vec<i64> = files
        .iter()
        .flat_map(|rows| rows.chunks(3))
        .filter(|row_group| row_group.iter().min().unwrap() >= &20)
        .flatten()
        .copied()
        .collect();
    kept.sort_unstable();
    assert_eq!(scans, [kept.clone(), kept.clone(), kept]);
}
