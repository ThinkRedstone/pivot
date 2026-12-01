//! duckdb-planner: a thin FFI wrapper around DuckDB's C++ query planner.
//!
//! This crate sends SQL strings to an embedded DuckDB instance and exposes the
//! resolved logical plan as safe borrowed handles ([`LogicalOp`] / [`Expr`]).
//! It does *not* materialize the plan into owned Rust structs: walking the
//! handles and building whatever IR a caller needs is the caller's job.
//!
//! The main entry point is [`PlannerContext`], which owns the DuckDB state and
//! exposes [`plan`](PlannerContext::plan) (returns a [`Plan`] handle).
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use duckdb_planner::{
//!     DuckDBColumn, DuckDBTable, DuckDBTransaction, LogicalTypeId, PlannerContext,
//! };
//! use duckdb_planner::duckdb_bridge::duckdb_types::LogicalOperatorType;
//!
//! struct UsersTable;
//!
//! impl DuckDBTable for UsersTable {
//!     fn clone_box(&self) -> Box<dyn DuckDBTable> { Box::new(UsersTable) }
//!     fn duckdb_typed_columns(&self) -> Vec<DuckDBColumn> {
//!         vec![DuckDBColumn {
//!             name: "name".to_string(),
//!             duckdb_logical_type_id: LogicalTypeId::VARCHAR as u8,
//!             decimal_width: 0,
//!             decimal_scale: 0,
//!             nested_type: Vec::new(),
//!         }]
//!     }
//! }
//!
//! // BoundTable names resolve through a per-plan transaction (a snapshot of the
//! // catalog).
//! struct MyTransaction;
//!
//! impl DuckDBTransaction for MyTransaction {
//!     fn does_schema_exist(&self, _datastore: &str, schema: &str) -> duckdb_planner::catalog_provider::Result<bool> {
//!         Ok(schema == "main")
//!     }
//!     fn bind_table(&self, _datastore: &str, _schema: &str, name: &str) -> duckdb_planner::catalog_provider::Result<Option<Box<dyn DuckDBTable>>> {
//!         Ok(match name {
//!             "users" => Some(Box::new(UsersTable)),
//!             _ => None,
//!         })
//!     }
//! }
//!
//! let mut ctx = PlannerContext::new(Vec::new(), vec!["db".to_string()], "db".to_string())
//!     .unwrap();
//!
//! // Plan a query inside a transaction; walk the root handle.
//! let plan = ctx.plan("SELECT name FROM users", Vec::new(), Arc::new(MyTransaction)).unwrap();
//! let root = plan.root().unwrap();
//! assert_eq!(root.op_type().unwrap(), LogicalOperatorType::LOGICAL_PROJECTION);
//! ```

#![allow(clippy::upper_case_acronyms)]

pub mod catalog_provider;
pub mod duckdb_bridge;
pub mod handle;
mod types;

use std::sync::Arc;

use duckdb_bridge::ffi;
// The bridge's C++ allocation operators call into this allocator, so it is
// linked into every binary that links the bridge.
use thiserror::Error;
use tikv_jemalloc_sys as _;

pub use catalog_provider::{DuckDBTable, DuckDBTransaction};
use duckdb_bridge::duckdb_types::LogicalOperatorType;
pub use duckdb_bridge::duckdb_types::LogicalTypeId;
pub use duckdb_bridge::ffi::DuckDBColumn;
pub use handle::{BridgeError, Expr, LogicalOp, Plan};
pub use types::{BoundLogicalType, ExtraTypeInfo, ScalarValue};

/// Top-level error type for the planner.
#[derive(Error, Debug)]
pub enum Error {
    #[error(transparent)]
    DuckDBPlanning(#[from] PlanningError),
    #[error("{0}")]
    UnsupportedPlan(String),
    #[error("Bridge error: {0}")]
    Bridge(String),
    #[error("a parameter of type {0:?} cannot be bound")]
    UnsupportedParameterType(LogicalTypeId),
    #[error("a parameter of type {0:?} is missing its element or field types")]
    IncompleteParameterType(LogicalTypeId),
}

impl From<cxx::Exception> for Error {
    fn from(exception: cxx::Exception) -> Self {
        Error::Bridge(exception.what().to_string())
    }
}

impl From<BridgeError> for Error {
    fn from(error: BridgeError) -> Self {
        Error::Bridge(error.0)
    }
}

/// Error returned by DuckDB when it cannot produce a plan for a query.
#[derive(Debug, Error)]
pub struct PlanningError {
    pub exception_message: String,
    pub position: Option<String>,
}

impl std::fmt::Display for PlanningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.exception_message)
    }
}

/// Translate the error fields the bridge reports into a typed [`enum@Error`].
fn bridge_error(error: &ffi::BridgeErrorInfo) -> Error {
    let position = error.has_position.then(|| error.position.clone());
    match error.kind.as_str() {
        "duckdb_planning" => Error::DuckDBPlanning(PlanningError {
            exception_message: error.message.clone(),
            position,
        }),
        "unsupported_plan" => Error::UnsupportedPlan(error.message.clone()),
        "bridge_error" => Error::Bridge(error.message.clone()),
        other => Error::Bridge(format!(
            "Unknown bridge error kind `{other}`: {}",
            error.message
        )),
    }
}

/// Owns an in-process DuckDB instance and exposes SQL planning.
pub struct PlannerContext {
    cxx_context: cxx::UniquePtr<ffi::DuckPlannerContext>,
}

impl PlannerContext {
    /// Create a planner context with the given static table-function overloads,
    /// attaching one DuckDB database per name in `database_names` and making
    /// `default_name` the current database. Function invocations and per-query
    /// catalog lookups are routed through the transaction handed to
    /// [`plan`](Self::plan).
    /// Creating the context attaches every datastore as a DuckDB database, and
    /// any of those steps can fail inside DuckDB; the C++ exception comes back
    /// as [`Error::Bridge`].
    pub fn new(
        table_functions: Vec<catalog_provider::TableFunctionDef>,
        database_names: Vec<String>,
        default_name: String,
    ) -> Result<Self, Error> {
        let ctx = Box::new(catalog_provider::CatalogContext::new(
            table_functions,
            database_names,
            default_name,
        ));
        Ok(Self {
            cxx_context: ffi::new_context(ctx)?,
        })
    }

    /// Plan a SQL query inside `transaction`: sends the query to DuckDB and
    /// returns a [`Plan`] handle owning the resolved logical plan. The caller
    /// walks it through [`Plan::root`] and the [`LogicalOp`]/[`Expr`] accessors.
    ///
    /// Every table the query references is bound through `transaction`, so one
    /// plan sees one consistent snapshot of the catalog. The transaction is
    /// published to the bridge only for the duration of this call.
    ///
    /// `parameters` are the values of the statement's `$1..$n` placeholders, in
    /// placeholder order. DuckDB binds each as a constant of the value's type,
    /// so the plan holds no placeholders; a statement whose placeholder count
    /// differs from `parameters.len()` is an error.
    pub fn plan(
        &mut self,
        query: &str,
        parameters: Vec<ScalarValue>,
        transaction: Arc<dyn DuckDBTransaction>,
    ) -> Result<Plan, Error> {
        let mut parameter_values = ffi::new_value_list()?;
        for parameter in parameters {
            ffi::push_value(parameter_values.pin_mut(), parameter.into_duckdb_value()?)?;
        }
        let transaction_ctx = catalog_provider::TransactionContext::new(transaction);
        let result = ffi::extract_plan(
            self.cxx_context.pin_mut(),
            query,
            &parameter_values,
            &transaction_ctx,
        )?;
        if !result.error.kind.is_empty() {
            return Err(bridge_error(&result.error));
        }

        let ffi::ExtractPlanResult {
            plan,
            output_names,
            requires_rebind,
            ..
        } = result;
        Ok(Plan::new(plan, output_names, requires_rebind))
    }

    /// Bind `query` without planning it further, and report the type of each
    /// of its `$1..$n` placeholders, in placeholder order, and the columns it
    /// returns.
    ///
    /// `hints` gives the type of some placeholders up front, by position; a
    /// `None` entry, or a placeholder past the end of `hints`, takes the type
    /// DuckDB infers from the context it appears in, with the hinted ones
    /// already typed. A placeholder no context gives a type to (e.g.
    /// `SELECT $1`) is described as VARCHAR. The statement is bound with the
    /// hinted types, so a hint no function accepts (e.g. `lower($1)` with a
    /// DATE) is an error, as is more hints than placeholders; a comparison
    /// accepts any hint, casting it when the statement runs.
    pub fn describe(
        &mut self,
        query: &str,
        hints: Vec<Option<BoundLogicalType>>,
        transaction: Arc<dyn DuckDBTransaction>,
    ) -> Result<StatementDescription, Error> {
        let raw_description = self.describe_statement(query, hints, transaction.clone())?;
        if raw_description.has_plan() {
            return raw_description.into_description();
        }
        // In order for duckDB to produce a valid plan (which we need to know the result columns)
        // we need every param to be typed. Because of this, we make a second pass after the first,
        // and provide the first's pass's resolved param types as hints to the second. If a type
        // wasn't resolved by the first pass, we use VARCHAR as the default (which lines up with
        // how postgres does it).
        let hints = raw_description
            .parameter_types
            .into_iter()
            .map(|parameter_type| match parameter_type.id {
                LogicalTypeId::UNKNOWN => Some(BoundLogicalType::plain(LogicalTypeId::VARCHAR)),
                _ => Some(parameter_type),
            })
            .collect();
        self.describe_statement(query, hints, transaction)?
            .into_description()
    }

    fn describe_statement(
        &mut self,
        query: &str,
        hints: Vec<Option<BoundLogicalType>>,
        transaction: Arc<dyn DuckDBTransaction>,
    ) -> Result<RawStatementDescription, Error> {
        // The bridge reads a NULL of UNKNOWN type as a placeholder to infer.
        let mut hint_values = ffi::new_value_list()?;
        for hint in hints {
            let hint_type = hint.unwrap_or_else(|| BoundLogicalType::plain(LogicalTypeId::UNKNOWN));
            ffi::push_value(
                hint_values.pin_mut(),
                ScalarValue::Null(hint_type).into_duckdb_value()?,
            )?;
        }
        let transaction_ctx = catalog_provider::TransactionContext::new(transaction);
        let result = ffi::describe_statement(
            self.cxx_context.pin_mut(),
            query,
            &hint_values,
            &transaction_ctx,
        )?;
        if !result.error.kind.is_empty() {
            return Err(bridge_error(&result.error));
        }
        Ok(RawStatementDescription {
            parameter_types: read_logical_types(&result.parameter_types)?,
            result_names: result.result_names,
            result_types: read_logical_types(&result.result_types)?,
            root_operator_type: LogicalOperatorType::from_u8(result.root_operator_type),
        })
    }
}

/// One column a statement returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescribedColumn {
    pub name: String,
    pub column_type: BoundLogicalType,
}

/// What a statement takes and returns, known from binding it alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatementDescription {
    /// The type of each `$1..$n` placeholder, in placeholder order.
    pub parameter_types: Vec<BoundLogicalType>,
    /// The columns the statement returns, in result order; names can repeat
    /// (`SELECT a, a`). `None` for a statement that returns no rows.
    pub columns: Option<Vec<DescribedColumn>>,
}

/// `describe_statement`'s result, before it is turned into a
/// [`StatementDescription`].
struct RawStatementDescription {
    parameter_types: Vec<BoundLogicalType>,
    result_names: Vec<String>,
    result_types: Vec<BoundLogicalType>,
    root_operator_type: LogicalOperatorType,
}

impl RawStatementDescription {
    fn has_plan(&self) -> bool {
        !matches!(
            self.root_operator_type,
            LogicalOperatorType::LOGICAL_INVALID
        )
    }

    fn into_description(self) -> Result<StatementDescription, Error> {
        use LogicalOperatorType as L;
        let returns_rows = match self.root_operator_type {
            L::LOGICAL_INVALID => {
                return Err(Error::Bridge(
                    "binding a statement with every placeholder typed produced no plan".to_string(),
                ));
            }
            L::LOGICAL_INSERT
            | L::LOGICAL_CREATE_TABLE
            | L::LOGICAL_CREATE_SCHEMA
            | L::LOGICAL_DROP
            | L::LOGICAL_SET
            | L::LOGICAL_RESET
            | L::LOGICAL_TRANSACTION
            | L::LOGICAL_COMPACT
            | L::LOGICAL_VACUUM
            | L::LOGICAL_COPY_FROM_STDIN
            | L::LOGICAL_CREATE_USER => false,
            _ => true,
        };
        // DuckDB declares EXPLAIN's key and value columns, but Pivot renders
        // the plan as a single text column, one line per row.
        let column_count = match self.root_operator_type {
            L::LOGICAL_EXPLAIN => 1,
            _ => self.result_names.len(),
        };
        let columns = returns_rows.then(|| {
            self.result_names
                .into_iter()
                .zip(self.result_types)
                .take(column_count)
                .map(|(name, column_type)| DescribedColumn { name, column_type })
                .collect()
        });
        Ok(StatementDescription {
            parameter_types: self.parameter_types,
            columns,
        })
    }
}

fn read_logical_types(
    types: &cxx::CxxVector<ffi::LogicalType>,
) -> Result<Vec<BoundLogicalType>, Error> {
    let logical_types = types
        .iter()
        .map(handle::bound_type_from_logical_type)
        .collect::<Result<Vec<_>, BridgeError>>()?;
    Ok(logical_types)
}
