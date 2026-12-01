//! Bind parameters through the executor: statements whose `$1..$n`
//! placeholders take values, and the types those placeholders infer.

use arrow::array::{AsArray, RecordBatch};
use arrow_schema::DataType;
use bin::execution::{
    BoundLogicalType, ExecuteOptions, Executor, LogicalTypeId, ResultColumn, ScalarValue,
    StatementDescription, StatementOutput,
};
use bin::shell::{ShellInstance, ShellTarget};
use datastore_pivotlake::DEFAULT_REFRESH_INTERVAL;
use tempfile::TempDir;
use tokio::runtime::Runtime;

#[test]
fn execute_binds_parameter_value() {
    let (runtime, instance, _directory) = open_people();

    let selected = runtime.block_on(select_names_after(instance.executor(), 1));

    assert_eq!(selected, names(&["bob", "carol"]));
}

#[test]
fn execute_same_statement_with_new_value_replans() {
    let (runtime, instance, _directory) = open_people();

    let (first, second) = runtime.block_on(async {
        (
            select_names_after(instance.executor(), 1).await,
            select_names_after(instance.executor(), 2).await,
        )
    });

    assert_eq!(
        (first, second),
        (names(&["bob", "carol"]), names(&["carol"]))
    );
}

#[test]
fn describe_reports_parameter_types_and_columns() {
    let (runtime, instance, _directory) = open_people();

    let description = runtime
        .block_on(instance.executor().describe(
            "SELECT name FROM people WHERE id = $1 AND name = $2",
            Vec::new(),
        ))
        .unwrap();

    let expected = StatementDescription {
        parameter_types: vec![
            BoundLogicalType::plain(LogicalTypeId::BIGINT),
            BoundLogicalType::plain(LogicalTypeId::VARCHAR),
        ],
        columns: Some(vec![ResultColumn {
            name: "name".to_string(),
            data_type: DataType::Utf8View,
        }]),
    };
    assert_eq!(description, expected);
}

#[test]
fn describe_of_insert_reports_no_columns() {
    let (runtime, instance, _directory) = open_people();

    let description = runtime
        .block_on(
            instance
                .executor()
                .describe("INSERT INTO people VALUES ($1, $2)", Vec::new()),
        )
        .unwrap();

    assert_eq!(description.columns, None);
}

#[test]
fn execute_without_value_for_placeholder_fails() {
    let (runtime, instance, _directory) = open_people();

    let result = runtime.block_on(
        instance
            .executor()
            .execute("SELECT $1".to_string(), ExecuteOptions::default()),
    );

    assert!(result.is_err());
}

/// An instance holding `people(id, name)` with ids 1 to 3.
fn open_people() -> (Runtime, ShellInstance, TempDir) {
    let directory = tempfile::tempdir().unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let instance = runtime
        .block_on(ShellInstance::open_with_resources(
            &ShellTarget::pivot(directory.path().to_str().unwrap()),
            1,
            32,
            None,
            DEFAULT_REFRESH_INTERVAL,
        ))
        .unwrap();
    runtime.block_on(async {
        for statement in [
            "CREATE TABLE people (id BIGINT, name VARCHAR)",
            "INSERT INTO people VALUES (1, 'alice'), (2, 'bob'), (3, 'carol')",
        ] {
            instance
                .executor()
                .execute(statement.to_string(), ExecuteOptions::default())
                .await
                .unwrap();
        }
    });
    (runtime, instance, directory)
}

async fn select_names_after(executor: &Executor, id: i64) -> Vec<String> {
    let execution = executor
        .execute_with_output(
            "SELECT name FROM people WHERE id > $1 ORDER BY id".to_string(),
            vec![ScalarValue::Int64(id)],
            ExecuteOptions::default(),
            dispatch::copy_out,
        )
        .await
        .unwrap();
    let StatementOutput::Rows { batches, .. } = execution.output else {
        panic!("expected rows");
    };
    batches.iter().flat_map(column_strings).collect()
}

fn column_strings(batch: &RecordBatch) -> Vec<String> {
    let column = arrow::compute::cast(batch.column(0), &DataType::Utf8).unwrap();
    column
        .as_string::<i32>()
        .iter()
        .map(|name| name.unwrap().to_string())
        .collect()
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}
