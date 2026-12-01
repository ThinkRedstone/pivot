//! Bind parameters over the extended query protocol: the type each `$n`
//! takes, resolved once at Parse, and the Bind values read as those types.

use std::sync::Arc;

use crate::execution::{
    BoundLogicalType, Executor, ExtraTypeInfo, LogicalTypeId, ResultColumn, ScalarValue,
};
use crate::server::query_handler::{into_pgwire_error, user_error};
use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime};
use pgwire::api::portal::{Format, Portal};
use pgwire::api::results::FieldInfo;
use pgwire::api::stmt::QueryParser;
use pgwire::api::{ClientInfo, Type};
use pgwire::error::PgWireResult;
use pgwire::types::FromSqlText;
use postgres_types::FromSqlOwned;

/// A statement as Parse leaves it: its SQL, the full type of each of its
/// `$1..$n` placeholders, and the columns it returns (`None` for a statement
/// that returns no rows).
#[derive(Clone, Debug)]
pub struct PreparedStatement {
    pub sql: String,
    pub parameter_types: Vec<BoundLogicalType>,
    pub columns: Option<Vec<ResultColumn>>,
}

/// Describes each statement at Parse, so Describe and Bind read its
/// parameter types and columns off the statement.
pub struct PivotQueryParser {
    executor: Arc<Executor>,
}

impl PivotQueryParser {
    pub fn new(executor: Arc<Executor>) -> Self {
        Self { executor }
    }
}

#[async_trait]
impl QueryParser for PivotQueryParser {
    type Statement = PreparedStatement;

    async fn parse_sql<C>(
        &self,
        _client: &C,
        sql: &str,
        types: &[Option<Type>],
    ) -> PgWireResult<PreparedStatement>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        let hints = types
            .iter()
            .map(|pg_type| pg_type.as_ref().map(logical_type_for_pg).transpose())
            .collect::<PgWireResult<Vec<_>>>()?;
        let description = self
            .executor
            .describe(sql, hints)
            .await
            .map_err(into_pgwire_error)?;
        Ok(PreparedStatement {
            sql: sql.to_string(),
            parameter_types: description.parameter_types,
            columns: description.columns,
        })
    }

    fn get_parameter_types(&self, statement: &PreparedStatement) -> PgWireResult<Vec<Type>> {
        pg_types_for_parameters(statement)
    }

    fn get_result_schema(
        &self,
        _statement: &PreparedStatement,
        _column_format: Option<&Format>,
    ) -> PgWireResult<Vec<FieldInfo>> {
        unreachable!("the query handler describes statements and portals itself")
    }
}

/// The PG type each of the statement's parameters is described as.
pub(super) fn pg_types_for_parameters(statement: &PreparedStatement) -> PgWireResult<Vec<Type>> {
    statement
        .parameter_types
        .iter()
        .map(pg_type_for_logical)
        .collect()
}

/// Read the portal's Bind values as the types its statement was parsed with.
pub(super) fn decode_parameters(
    portal: &Portal<PreparedStatement>,
) -> PgWireResult<Vec<ScalarValue>> {
    let parameter_types = &portal.statement.statement.parameter_types;
    if portal.parameters.len() != parameter_types.len() {
        return Err(user_error(format!(
            "statement takes {} parameters, {} were bound",
            parameter_types.len(),
            portal.parameters.len()
        )));
    }
    parameter_types
        .iter()
        .enumerate()
        .map(|(idx, parameter_type)| decode_parameter(portal, idx, parameter_type))
        .collect()
}

fn decode_parameter(
    portal: &Portal<PreparedStatement>,
    idx: usize,
    parameter_type: &BoundLogicalType,
) -> PgWireResult<ScalarValue> {
    let pg_type = pg_type_for_logical(parameter_type)?;
    let null = || ScalarValue::Null(parameter_type.clone());
    Ok(match &parameter_type.extra {
        ExtraTypeInfo::List(element_type) => {
            let elements = match element_type.id {
                LogicalTypeId::INTEGER => {
                    read_list(portal, idx, &pg_type, element_type, ScalarValue::Int32)?
                }
                LogicalTypeId::BIGINT => {
                    read_list(portal, idx, &pg_type, element_type, ScalarValue::Int64)?
                }
                LogicalTypeId::VARCHAR => {
                    read_list(portal, idx, &pg_type, element_type, ScalarValue::Utf8)?
                }
                _ => return Err(unsupported_type(idx, parameter_type)),
            };
            match elements {
                Some(elements) => ScalarValue::List {
                    element_type: (**element_type).clone(),
                    elements,
                },
                None => null(),
            }
        }
        _ => match parameter_type.id {
            LogicalTypeId::BOOLEAN => read(portal, idx, &pg_type, ScalarValue::Boolean)?,
            LogicalTypeId::SMALLINT => read(portal, idx, &pg_type, ScalarValue::Int16)?,
            LogicalTypeId::INTEGER => read(portal, idx, &pg_type, ScalarValue::Int32)?,
            LogicalTypeId::BIGINT => read(portal, idx, &pg_type, ScalarValue::Int64)?,
            LogicalTypeId::FLOAT => read(portal, idx, &pg_type, ScalarValue::Float32)?,
            LogicalTypeId::DOUBLE => read(portal, idx, &pg_type, ScalarValue::Float64)?,
            LogicalTypeId::VARCHAR => read(portal, idx, &pg_type, ScalarValue::Utf8)?,
            LogicalTypeId::DATE => read(portal, idx, &pg_type, |date: NaiveDate| {
                ScalarValue::Date(days_since_epoch(date))
            })?,
            LogicalTypeId::TIMESTAMP => read(portal, idx, &pg_type, |timestamp: NaiveDateTime| {
                ScalarValue::Timestamp(timestamp.and_utc().timestamp_micros())
            })?,
            LogicalTypeId::TIMESTAMP_TZ => {
                read(portal, idx, &pg_type, |timestamp: DateTime<FixedOffset>| {
                    ScalarValue::TimestampTz(timestamp.timestamp_micros())
                })?
            }
            _ => return Err(unsupported_type(idx, parameter_type)),
        }
        .unwrap_or_else(null),
    })
}

/// Read parameter `idx` as `T` and wrap it with `build`; `None` for a NULL.
fn read<T>(
    portal: &Portal<PreparedStatement>,
    idx: usize,
    pg_type: &Type,
    build: impl FnOnce(T) -> ScalarValue,
) -> PgWireResult<Option<ScalarValue>>
where
    T: FromSqlOwned + for<'a> FromSqlText<'a>,
{
    Ok(portal.parameter::<T>(idx, pg_type)?.map(build))
}

/// Read array parameter `idx` as elements of `T`, each wrapped with `build`;
/// `None` for a NULL array.
fn read_list<T>(
    portal: &Portal<PreparedStatement>,
    idx: usize,
    pg_type: &Type,
    element_type: &BoundLogicalType,
    build: impl Fn(T) -> ScalarValue,
) -> PgWireResult<Option<Vec<ScalarValue>>>
where
    T: FromSqlOwned + for<'a> FromSqlText<'a>,
{
    let elements = portal.parameter::<Vec<Option<T>>>(idx, pg_type)?;
    Ok(elements.map(|elements| {
        elements
            .into_iter()
            .map(|element| match element {
                Some(element) => build(element),
                None => ScalarValue::Null(element_type.clone()),
            })
            .collect()
    }))
}

fn days_since_epoch(date: NaiveDate) -> i32 {
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("the Unix epoch is a valid date");
    (date - epoch).num_days() as i32
}

/// The DuckDB type a Parse type hint names.
fn logical_type_for_pg(pg_type: &Type) -> PgWireResult<BoundLogicalType> {
    let list_of = |element_id| BoundLogicalType {
        id: LogicalTypeId::LIST,
        extra: ExtraTypeInfo::List(Box::new(BoundLogicalType::plain(element_id))),
    };
    Ok(match *pg_type {
        Type::BOOL => BoundLogicalType::plain(LogicalTypeId::BOOLEAN),
        Type::INT2 => BoundLogicalType::plain(LogicalTypeId::SMALLINT),
        Type::INT4 => BoundLogicalType::plain(LogicalTypeId::INTEGER),
        Type::INT8 => BoundLogicalType::plain(LogicalTypeId::BIGINT),
        Type::FLOAT4 => BoundLogicalType::plain(LogicalTypeId::FLOAT),
        Type::FLOAT8 => BoundLogicalType::plain(LogicalTypeId::DOUBLE),
        Type::TEXT | Type::VARCHAR => BoundLogicalType::plain(LogicalTypeId::VARCHAR),
        Type::DATE => BoundLogicalType::plain(LogicalTypeId::DATE),
        Type::TIMESTAMP => BoundLogicalType::plain(LogicalTypeId::TIMESTAMP),
        Type::TIMESTAMPTZ => BoundLogicalType::plain(LogicalTypeId::TIMESTAMP_TZ),
        Type::INT4_ARRAY => list_of(LogicalTypeId::INTEGER),
        Type::INT8_ARRAY => list_of(LogicalTypeId::BIGINT),
        Type::TEXT_ARRAY | Type::VARCHAR_ARRAY => list_of(LogicalTypeId::VARCHAR),
        _ => {
            return Err(user_error(format!(
                "parameter type {} is not supported",
                pg_type.name()
            )));
        }
    })
}

/// The PG type a parameter of `logical_type` is described and read as.
fn pg_type_for_logical(logical_type: &BoundLogicalType) -> PgWireResult<Type> {
    let unsupported = || {
        user_error(format!(
            "parameter type {:?} is not supported",
            logical_type.id
        ))
    };
    if let ExtraTypeInfo::List(element_type) = &logical_type.extra {
        return match element_type.id {
            LogicalTypeId::INTEGER => Ok(Type::INT4_ARRAY),
            LogicalTypeId::BIGINT => Ok(Type::INT8_ARRAY),
            LogicalTypeId::VARCHAR => Ok(Type::VARCHAR_ARRAY),
            _ => Err(unsupported()),
        };
    }
    match logical_type.id {
        LogicalTypeId::BOOLEAN => Ok(Type::BOOL),
        LogicalTypeId::SMALLINT => Ok(Type::INT2),
        LogicalTypeId::INTEGER => Ok(Type::INT4),
        LogicalTypeId::BIGINT => Ok(Type::INT8),
        LogicalTypeId::FLOAT => Ok(Type::FLOAT4),
        LogicalTypeId::DOUBLE => Ok(Type::FLOAT8),
        LogicalTypeId::VARCHAR => Ok(Type::VARCHAR),
        LogicalTypeId::DATE => Ok(Type::DATE),
        LogicalTypeId::TIMESTAMP => Ok(Type::TIMESTAMP),
        LogicalTypeId::TIMESTAMP_TZ => Ok(Type::TIMESTAMPTZ),
        _ => Err(unsupported()),
    }
}

fn unsupported_type(idx: usize, parameter_type: &BoundLogicalType) -> pgwire::error::PgWireError {
    user_error(format!(
        "parameter ${} has type {:?}, which is not supported",
        idx + 1,
        parameter_type.id
    ))
}
