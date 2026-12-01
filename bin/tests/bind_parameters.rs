//! Bind parameters over the extended query protocol, end to end.

mod common;

use chrono::NaiveDate;
use common::{Conn, conn};
use rstest::rstest;
use std::error::Error;
use tokio_postgres::types::Type;

/// Create `table` holding `(id BIGINT, name VARCHAR)` rows for ids 1 to 3.
async fn create_people(conn: &Conn, table: &str) {
    conn.simple_query(&format!("CREATE TABLE {table} (id BIGINT, name VARCHAR)"))
        .await
        .unwrap();
    conn.simple_query(&format!(
        "INSERT INTO {table} VALUES (1, 'alice'), (2, 'bob'), (3, 'carol')"
    ))
    .await
    .unwrap();
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn query_binds_parameter(#[future] conn: Conn) {
    create_people(&conn, "bind_filter").await;

    let rows = conn
        .query(
            "SELECT name FROM bind_filter WHERE id > $1 ORDER BY id",
            &[&1i64],
        )
        .await
        .unwrap();

    let names: Vec<String> = rows.iter().map(|row| row.get(0)).collect();
    assert_eq!(names, vec!["bob".to_string(), "carol".to_string()]);
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn prepared_statement_reruns_with_new_values(#[future] conn: Conn) {
    create_people(&conn, "bind_rerun").await;
    let statement = conn
        .prepare("SELECT count(*) FROM bind_rerun WHERE id > $1")
        .await
        .unwrap();

    let after_one: i64 = conn.query_one(&statement, &[&1i64]).await.unwrap().get(0);
    let after_two: i64 = conn.query_one(&statement, &[&2i64]).await.unwrap().get(0);

    assert_eq!((after_one, after_two), (2, 1));
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn prepare_reports_inferred_parameter_type(#[future] conn: Conn) {
    create_people(&conn, "bind_describe").await;

    let statement = conn
        .prepare("SELECT name FROM bind_describe WHERE id = $1 AND name = $2")
        .await
        .unwrap();

    assert_eq!(statement.params(), &[Type::INT8, Type::VARCHAR]);
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn prepare_typed_keeps_client_type(#[future] conn: Conn) {
    create_people(&conn, "bind_typed").await;

    let statement = conn
        .prepare_typed("SELECT $1 + id FROM bind_typed", &[Type::INT4])
        .await
        .unwrap();

    assert_eq!(statement.params(), &[Type::INT4]);
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn untyped_parameter_binds_as_text(#[future] conn: Conn) {
    let row = conn.query_one("SELECT $1", &[&"hi"]).await.unwrap();

    let value: String = row.get(0);
    assert_eq!(value, "hi");
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "EMPTY_RESULT is not supported yet"]
async fn null_parameter_binds_as_null(#[future] conn: Conn) {
    create_people(&conn, "bind_null").await;

    let row = conn
        .query_one(
            // here the planner produces EMPTY_RESULT, because id is never null- empty result
            // isn't supported, so we skip this test
            "SELECT count(*) FROM bind_null WHERE id = $1",
            &[&None::<i64>],
        )
        .await
        .unwrap();

    let count: i64 = row.get(0);
    assert_eq!(count, 0);
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn array_parameter_binds_as_list(#[future] conn: Conn) {
    let rows = conn
        .query(
            "SELECT unnest($1::BIGINT[]) AS element ORDER BY element",
            &[&vec![2i64, 1]],
        )
        .await
        .unwrap();

    let elements: Vec<i64> = rows.iter().map(|row| row.get(0)).collect();
    assert_eq!(elements, vec![1, 2]);
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn unsupported_parameter_type_is_rejected(#[future] conn: Conn) {
    let result = conn.query("SELECT $1::INTERVAL", &[&"1 day"]).await;

    let message = result
        .unwrap_err()
        .as_db_error()
        .unwrap()
        .message()
        .to_string();
    assert!(message.contains("INTERVAL"), "{message}");
}

#[rstest]
#[awt]
#[tokio::test(flavor = "multi_thread")]
async fn parameter_of_wrong_type_is_rejected(#[future] conn: Conn) {
    let date = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();

    let result = conn.query("SELECT lower($1)", &[&date]).await;

    let message = result.unwrap_err().source().unwrap().to_string();
    assert!(message.contains("NaiveDate"), "{message}");
}
