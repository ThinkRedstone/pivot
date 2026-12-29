//! Several clients INSERTing into one table at once. Each statement runs in its
//! own transaction, and each transaction froze the table at whatever version it
//! began at. INSERTs waiting together share a log version.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use dispatch::DataFlowDispatcher;
use tempfile::TempDir;

use catalog::datastore::DatastoreTransaction;
use common::{commit_datastore_transaction, insert_batches, shared_dispatcher};
use datastore_pivotlake::PivotlakeDatastore;
use datastore_pivotlake::test_support::{hold_commit_lock, wait_for_queued_commits};
use planner::catalog::{Column, CreateTableRequest, SchemaQualifiedTableName};
use planner::types::Type;

const TABLE: &str = "events";

/// The tests of this file share one pool and run at the same time, so up to 17
/// INSERT dataflows are active at once: eight in each of two tests and one in
/// the third. Each pins about four ring slots for the file it writes, and all
/// of them can land on one NUMA node, which has only its share of the buffers.
fn dispatcher() -> DataFlowDispatcher {
    shared_dispatcher(4, 256)
}

/// A datastore holding one empty `events (id Int64)` table, created the way the
/// server runs `CREATE TABLE`. The table sits at Delta version 0, so a later
/// version number counts the commits made since.
fn open_datastore_with_empty_table() -> (TempDir, Arc<PivotlakeDatastore>) {
    let database = TempDir::new().unwrap();
    let datastore = PivotlakeDatastore::open_with_format(
        &database.path().to_string_lossy(),
        &dispatcher(),
        Some(datastore_pivotlake::TableFormat::Delta),
    )
    .unwrap();
    let transaction = datastore.clone().begin_transaction();
    transaction
        .bind_create_table(CreateTableRequest {
            datastore_name: None,
            schema_name: None,
            name: TABLE.to_string(),
            columns: vec![Column {
                name: "id".to_string(),
                col_type: Type::Int64,
            }],
            partitioned_by: Vec::new(),
            sorted_by: Vec::new(),
            options: HashMap::new(),
            if_not_exists: false,
        })
        .unwrap()
        .compile(&dispatcher())
        .unwrap()
        .collect()
        .unwrap();
    commit_datastore_transaction(transaction).unwrap();
    (database, datastore)
}

/// INSERT one row through `transaction` and commit it.
fn insert_row_in(transaction: Arc<dyn DatastoreTransaction>, id: i64) {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![id]))],
    )
    .unwrap();
    insert_batches(&dispatcher(), transaction, TABLE, vec![batch]);
}

/// INSERT one row in a transaction of its own, opened right now.
fn insert_row(datastore: &Arc<PivotlakeDatastore>, id: i64) {
    insert_row_in(datastore.clone().begin_transaction(), id);
}

/// The version the datastore's live copy of the table sits at, without
/// refreshing it: every commit publishes its result, so this is the version of
/// the last commit made.
fn published_version(datastore: &PivotlakeDatastore) -> u64 {
    datastore
        .table_handle(&SchemaQualifiedTableName::in_default_schema(TABLE))
        .expect("table exists")
        .version()
}

fn count_committed_rows(datastore: &PivotlakeDatastore) -> i64 {
    common::current_parquet(datastore, TABLE)
        .row_groups()
        .iter()
        .map(|group| group.num_rows)
        .sum()
}

/// Let the writers race through successive groups without fixing which
/// INSERTs land together. Each client must see its own commits published.
#[test]
fn parallel_inserts_into_one_table_all_land() {
    let (_database, datastore) = open_datastore_with_empty_table();

    std::thread::scope(|scope| {
        for id in 0..8 {
            let datastore = &datastore;
            scope.spawn(move || {
                for round in 0..3 {
                    let before = published_version(datastore);
                    insert_row(datastore, round * 8 + id);
                    assert!(published_version(datastore) > before);
                }
            });
        }
    });

    assert_eq!(count_committed_rows(&datastore), 24);
}

#[test]
fn waiting_inserts_share_one_delta_version() {
    let (_database, datastore) = open_datastore_with_empty_table();
    let table = datastore
        .table_handle(&SchemaQualifiedTableName::in_default_schema(TABLE))
        .unwrap();

    std::thread::scope(|scope| {
        let _paused = common::test_runtime().block_on(hold_commit_lock(&table));
        for id in 0..8 {
            let datastore = &datastore;
            scope.spawn(move || insert_row(datastore, id));
        }
        wait_for_queued_commits(&table, 8);
    });

    assert_eq!(published_version(&datastore), 1);
    assert_eq!(count_committed_rows(&datastore), 8);
}

/// A transaction froze the table before another statement committed into it.
/// Its own commit appends onto the version that statement produced rather than
/// competing for the version it froze.
#[test]
fn an_insert_appends_onto_a_commit_made_after_its_transaction_began() {
    let (_database, datastore) = open_datastore_with_empty_table();
    let began_first = datastore.clone().begin_transaction();

    insert_row(&datastore, 1);
    insert_row_in(began_first, 2);

    assert_eq!(published_version(&datastore), 2);
    assert_eq!(
        count_committed_rows(&datastore),
        2,
        "neither INSERT was lost"
    );
}
