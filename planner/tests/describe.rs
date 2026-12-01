#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use common::*;
use planner::catalog::Column;
use planner::types::Type;
use planner::{BoundLogicalType, LogicalTypeId, StatementDescription};
use rstest::rstest;

fn describe(testing_planner: &mut TestingPlanner, sql: &str) -> StatementDescription {
    let transaction = testing_planner.transaction();
    testing_planner
        .planner
        .describe(sql, Vec::new(), transaction)
        .unwrap()
}

fn column(name: &str, col_type: Type) -> Column {
    Column {
        name: name.to_string(),
        col_type,
    }
}

#[rstest]
fn describe_reports_columns_of_filtered_select(mut testing_planner: TestingPlanner) {
    let description = describe(
        &mut testing_planner,
        "SELECT a FROM example_table WHERE a > $1",
    );

    let expected = StatementDescription {
        parameter_types: vec![BoundLogicalType::plain(LogicalTypeId::INTEGER)],
        columns: Some(vec![column("a", Type::Int32)]),
    };
    assert_eq!(description, expected);
}

#[rstest]
fn describe_keeps_repeated_column_names(mut testing_planner: TestingPlanner) {
    let description = describe(&mut testing_planner, "SELECT a, a FROM example_table");

    let expected = vec![column("a", Type::Int32), column("a", Type::Int32)];
    assert_eq!(description.columns, Some(expected));
}

#[rstest]
fn describe_types_untyped_placeholder_as_varchar(mut testing_planner: TestingPlanner) {
    let description = describe(&mut testing_planner, "SELECT $1 AS value");

    let expected = StatementDescription {
        parameter_types: vec![BoundLogicalType::plain(LogicalTypeId::VARCHAR)],
        columns: Some(vec![column("value", Type::Utf8)]),
    };
    assert_eq!(description, expected);
}

#[rstest]
fn describe_of_insert_reports_no_columns(mut testing_planner: TestingPlanner) {
    let description = describe(
        &mut testing_planner,
        "INSERT INTO example_table VALUES ($1, $2, $3, $4)",
    );

    assert_eq!(description.columns, None);
}

#[rstest]
#[case("SELECT count(*) FROM example_table")]
#[case("SELECT sum(a), avg(b) FROM example_table")]
#[case("SELECT name, count(*) AS n FROM example_table GROUP BY name")]
#[case("SELECT a + b, a / b, a::BIGINT AS wide FROM example_table")]
#[case("SELECT l.a, r.name FROM example_table l JOIN example_table r ON l.a = r.a")]
#[case("SELECT unnest([1, 2]) AS element")]
#[case("EXPLAIN SELECT a FROM example_table")]
fn describe_matches_planned_output(mut testing_planner: TestingPlanner, #[case] sql: &str) {
    let plan = testing_planner.plan(sql).unwrap();

    let description = describe(&mut testing_planner, sql);

    let planned: Vec<Column> = plan
        .output_names
        .iter()
        .zip(plan.root.output_types().unwrap())
        .map(|(name, col_type)| column(name, col_type))
        .collect();
    assert_eq!(description.columns, Some(planned));
}
