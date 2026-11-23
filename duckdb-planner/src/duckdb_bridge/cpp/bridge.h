#pragma once
#include "rust/cxx.h"
#include "duckdb.hpp"
#include "duckdb/planner/table_filter_set.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include <memory>
#include <vector>

uint32_t convert_case(uint32_t codepoint, bool uppercase);

struct CatalogContext;
struct TransactionContext;
struct OptionalTableWrapper;
struct ExtractPlanResult;
struct ExtractParamTypesResult;
struct BridgeErrorInfo;
struct BridgeLogicalType;
struct BridgeDecimalValue;
struct BridgeHugeint;

// DuckDB exceptions serialize themselves as JSON; returns the embedded
// exception type and message when present, the raw what() otherwise.
std::string bridge_exception_message(const std::exception &e);

// Every bridge function below is declared with a Result return on the Rust
// side, so cxx routes it through this handler: a C++ exception becomes a Rust
// error instead of unwinding into the (noexcept) FFI frame and terminating the
// process. The catch-all clause covers throws that are not std::exceptions.
namespace rust {
namespace behavior {
template <typename Try, typename Fail>
static void trycatch(Try &&func, Fail &&fail) noexcept try {
	func();
} catch (const std::exception &e) {
	fail(bridge_exception_message(e).c_str());
} catch (...) {
	fail("unknown C++ exception");
}
} // namespace behavior
} // namespace rust

// The Rust plan builder reads DuckDB's own objects directly, so expose them to
// CXX as opaque types by their real names.
using LogicalOperator = duckdb::LogicalOperator;
using Expression = duckdb::Expression;
using Value = duckdb::Value;
using LogicalType = duckdb::LogicalType;

struct DuckPlannerContext {
	rust::Box<CatalogContext> catalog;  // owns the CatalogContext; must outlive db
	duckdb::DBConfig config;
	duckdb::DuckDB db;
	duckdb::Connection con;

	explicit DuckPlannerContext(rust::Box<CatalogContext> catalog);
};

// Owns DuckDB's resolved plan tree so it stays alive while Rust walks it. The
// pivot `DuckDBTable` handles are moved out of the catalog entries during that
// walk, so the per-plan catalog entries are only cleared when this handle is
// dropped (after the walk), not at the end of `extract_plan`.
struct PlanHandle {
	duckdb::unique_ptr<duckdb::LogicalOperator> root;
	DuckPlannerContext *ctx;
	~PlanHandle();
};

// Owns the expressions synthesized for a LogicalGet's pushed-down filters (the
// `ToExpression` results), so they outlive the per-condition Rust read.
struct ExpressionList {
	std::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
};

// An ordered run of values: the values a statement's `$1..$n` placeholders
// take, or the elements of a list value. Built on this side because cxx cannot
// append a non-trivial C++ object to a vector from Rust.
struct ValueList {
	duckdb::vector<duckdb::Value> values;
};

std::unique_ptr<DuckPlannerContext> new_context(rust::Box<CatalogContext> catalog);
ExtractPlanResult extract_plan(DuckPlannerContext &ctx, rust::Str query,
                               const ValueList &parameters,
                               const TransactionContext &transaction);

// The type DuckDB inferred for each of a statement's `$1..$n` placeholders.
struct ParameterTypes {
	duckdb::vector<duckdb::LogicalType> types;
};

ExtractParamTypesResult extract_param_types(DuckPlannerContext &ctx, rust::Str query,
                                            const TransactionContext &transaction);
size_t parameter_type_count(const ParameterTypes &parameter_types);
const LogicalType &parameter_type(const ParameterTypes &parameter_types, size_t index);

std::unique_ptr<ValueList> new_value_list();
void push_value(ValueList &values, std::unique_ptr<Value> value);

const LogicalOperator &plan_root(const PlanHandle &plan);
size_t rowid_column_id();

// DuckDB's own name for a discriminant of each enum the Rust side mirrors (a
// logical type id of 27 is "INTERVAL"), so a message naming one of them prints
// the name and not a number. The first three have a DuckDB spelling meant for
// messages; the rest are named after their enumerator. Throw for a
// discriminant DuckDB does not know.
rust::String logical_type_id_name(uint8_t id);
rust::String expression_type_name(uint8_t type);
rust::String join_type_name(uint8_t type);
rust::String logical_operator_type_name(uint8_t type);
rust::String limit_node_type_name(uint8_t type);
rust::String order_type_name(uint8_t type);
rust::String order_by_null_type_name(uint8_t type);


// ---- LogicalOperator: shared structure ----
uint8_t lo_type(const LogicalOperator &op);
rust::String lo_name(const LogicalOperator &op);
size_t lo_child_count(const LogicalOperator &op);
const LogicalOperator &lo_child(const LogicalOperator &op, size_t index);

// ---- Projection ----
size_t lo_projection_expr_count(const LogicalOperator &op);
const Expression &lo_projection_expr(const LogicalOperator &op, size_t index);

// ---- ExpressionGet (VALUES) ----
size_t lo_values_row_count(const LogicalOperator &op);
size_t lo_values_column_count(const LogicalOperator &op);
const Expression &lo_values_expr(const LogicalOperator &op, size_t row, size_t column);

// ---- Insert ----
rust::Box<OptionalTableWrapper> lo_insert_take_table(const LogicalOperator &op);
size_t lo_insert_column_map_count(const LogicalOperator &op);
bool lo_insert_column_map_has_source(const LogicalOperator &op, size_t index);
size_t lo_insert_column_map_source(const LogicalOperator &op, size_t index);
bool lo_insert_returns_rows(const LogicalOperator &op);

// ---- Filter ----
size_t lo_filter_expr_count(const LogicalOperator &op);
const Expression &lo_filter_expr(const LogicalOperator &op, size_t index);
size_t lo_filter_projection_map_count(const LogicalOperator &op);
size_t lo_filter_projection_map_index(const LogicalOperator &op, size_t index);
const LogicalType &lo_filter_type_id(const LogicalOperator &op, size_t index);

// ---- OrderBy ----
size_t lo_orderby_count(const LogicalOperator &op);
uint8_t lo_orderby_direction(const LogicalOperator &op, size_t index);
uint8_t lo_orderby_null_order(const LogicalOperator &op, size_t index);
const Expression &lo_orderby_expr(const LogicalOperator &op, size_t index);

// ---- Aggregate ----
size_t lo_aggregate_group_count(const LogicalOperator &op);
const Expression &lo_aggregate_group(const LogicalOperator &op, size_t index);
size_t lo_aggregate_expr_count(const LogicalOperator &op);
const Expression &lo_aggregate_expr(const LogicalOperator &op, size_t index);

// ---- Window ----
size_t lo_window_expr_count(const LogicalOperator &op);
const Expression &lo_window_expr(const LogicalOperator &op, size_t index);
size_t expr_window_partition_count(const Expression &expr);
const Expression &expr_window_partition(const Expression &expr, size_t index);
size_t expr_window_order_count(const Expression &expr);
uint8_t expr_window_order_direction(const Expression &expr, size_t index);
uint8_t expr_window_order_null_order(const Expression &expr, size_t index);
const Expression &expr_window_order_expr(const Expression &expr, size_t index);
size_t expr_window_argument_order_count(const Expression &expr);
size_t expr_window_argument_count(const Expression &expr);
const Expression &expr_window_argument(const Expression &expr, size_t index);
bool expr_window_ignores_nulls(const Expression &expr);
rust::String expr_window_aggregate_name(const Expression &expr);
bool expr_window_is_distinct_or_filtered(const Expression &expr);
uint8_t expr_window_running_frame(const Expression &expr);

// ---- Distinct ----
bool lo_distinct_is_distinct_on(const LogicalOperator &op);
size_t lo_distinct_target_count(const LogicalOperator &op);
const Expression &lo_distinct_target(const LogicalOperator &op, size_t index);

// ---- Unnest ----
size_t lo_unnest_list_count(const LogicalOperator &op);
const Expression &lo_unnest_list(const LogicalOperator &op, size_t index);
const LogicalType &lo_unnest_element_type(const LogicalOperator &op, size_t index);

// ---- TopN ----
size_t lo_topn_order_count(const LogicalOperator &op);
uint8_t lo_topn_order_direction(const LogicalOperator &op, size_t index);
uint8_t lo_topn_order_null_order(const LogicalOperator &op, size_t index);
const Expression &lo_topn_order_expr(const LogicalOperator &op, size_t index);
size_t lo_topn_limit(const LogicalOperator &op);
size_t lo_topn_offset(const LogicalOperator &op);
bool lo_topn_has_dynamic_filter(const LogicalOperator &op);
size_t lo_topn_dynamic_filter_data_id(const LogicalOperator &op);
size_t lo_topn_dynamic_filter_column(const LogicalOperator &op);
uint8_t lo_topn_dynamic_filter_comparison(const LogicalOperator &op);

// ---- Limit ----
uint8_t lo_limit_value_kind(const LogicalOperator &op);
size_t lo_limit_value(const LogicalOperator &op);
uint8_t lo_limit_offset_kind(const LogicalOperator &op);
size_t lo_limit_offset(const LogicalOperator &op);

// ---- Get: base table ----
bool lo_get_has_table(const LogicalOperator &op);
rust::Box<OptionalTableWrapper> lo_get_take_table(const LogicalOperator &op);
size_t lo_get_output_count(const LogicalOperator &op);
size_t lo_get_output_column(const LogicalOperator &op, size_t index);
BridgeLogicalType lo_get_output_type(const LogicalOperator &op, size_t index);
size_t lo_get_output_extract_depth(const LogicalOperator &op, size_t index);
rust::String lo_get_output_extract_field(const LogicalOperator &op, size_t index, size_t seg);
std::unique_ptr<ExpressionList> lo_get_pushed_conditions(const LogicalOperator &op);
size_t lo_get_dynamic_filter_count(const LogicalOperator &op);
size_t lo_get_dynamic_filter_data_id(const LogicalOperator &op, size_t index);
size_t lo_get_dynamic_filter_column(const LogicalOperator &op, size_t index);
uint8_t lo_get_dynamic_filter_comparison(const LogicalOperator &op, size_t index);
size_t lo_get_join_filter_set_id(const LogicalOperator &op);
size_t lo_get_table_index(const LogicalOperator &op);
size_t lo_get_column_ids_count(const LogicalOperator &op);
size_t lo_get_storage_column(const LogicalOperator &op, size_t column_ids_index);

// ---- Get: table function ----
rust::String lo_get_function_name(const LogicalOperator &op);
bool lo_get_has_named_params(const LogicalOperator &op);
size_t lo_get_param_count(const LogicalOperator &op);
const Value &lo_get_param(const LogicalOperator &op, size_t index);
bool lo_get_has_bound_table_function(const LogicalOperator &op);
rust::Box<OptionalTableWrapper> lo_get_clone_bound_table_function(const LogicalOperator &op);

// ---- CreateTable ----
rust::String lo_create_table_name(const LogicalOperator &op);
rust::String lo_create_table_datastore(const LogicalOperator &op);
rust::String lo_create_table_schema(const LogicalOperator &op);
rust::String lo_create_schema_name(const LogicalOperator &op);
rust::String lo_create_schema_datastore(const LogicalOperator &op);
bool lo_create_schema_if_not_exists(const LogicalOperator &op);
bool lo_create_schema_or_replace(const LogicalOperator &op);
bool lo_drop_is_table(const LogicalOperator &op);
rust::String lo_drop_entry_kind(const LogicalOperator &op);
rust::String lo_drop_name(const LogicalOperator &op);
rust::String lo_drop_schema(const LogicalOperator &op);
rust::String lo_drop_datastore(const LogicalOperator &op);
bool lo_drop_if_exists(const LogicalOperator &op);
bool lo_drop_cascade(const LogicalOperator &op);
bool lo_explain_is_analyze(const LogicalOperator &op);
size_t lo_create_column_count(const LogicalOperator &op);
rust::String lo_create_column_name(const LogicalOperator &op, size_t index);
BridgeLogicalType lo_create_column_type(const LogicalOperator &op, size_t index);
bool lo_create_column_has_default(const LogicalOperator &op, size_t index);
bool lo_create_column_is_generated(const LogicalOperator &op, size_t index);
size_t lo_create_option_count(const LogicalOperator &op);
rust::String lo_create_option_key(const LogicalOperator &op, size_t index);
rust::String lo_create_option_value(const LogicalOperator &op, size_t index);
size_t lo_create_partition_key_count(const LogicalOperator &op);
rust::String lo_create_partition_key(const LogicalOperator &op, size_t index);
size_t lo_create_sort_key_count(const LogicalOperator &op);
rust::String lo_create_sort_key(const LogicalOperator &op, size_t index);
bool lo_create_if_not_exists(const LogicalOperator &op);
bool lo_create_or_replace(const LogicalOperator &op);
bool lo_create_temporary(const LogicalOperator &op);
bool lo_create_has_query(const LogicalOperator &op);
size_t lo_create_constraint_count(const LogicalOperator &op);
rust::String lo_create_constraint(const LogicalOperator &op, size_t index);

// ---- Set / Reset ----
rust::String lo_set_name(const LogicalOperator &op);
rust::String lo_set_value(const LogicalOperator &op);
rust::String lo_reset_name(const LogicalOperator &op);

// ---- Transaction ----
uint8_t lo_transaction_type(const LogicalOperator &op);

// ---- Vacuum ----
void lo_vacuum_validate(const LogicalOperator &op);

// ---- Compact ----
rust::String lo_compact_datastore(const LogicalOperator &op);
rust::String lo_compact_schema(const LogicalOperator &op);
rust::String lo_compact_table(const LogicalOperator &op);
bool lo_compact_final(const LogicalOperator &op);

// ---- CopyFromStdin ----
rust::Box<OptionalTableWrapper> lo_copy_stdin_take_table(const LogicalOperator &op);
size_t lo_copy_stdin_column_count(const LogicalOperator &op);
size_t lo_copy_stdin_column_index(const LogicalOperator &op, size_t index);
rust::String lo_copy_stdin_format(const LogicalOperator &op);
size_t lo_copy_stdin_option_count(const LogicalOperator &op);
rust::String lo_copy_stdin_option_name(const LogicalOperator &op, size_t index);
size_t lo_copy_stdin_option_value_count(const LogicalOperator &op, size_t index);
rust::String lo_copy_stdin_option_value(const LogicalOperator &op, size_t index, size_t value_index);

// ---- CreateUser ----
rust::String lo_create_user_name(const LogicalOperator &op);
bool lo_create_user_has_password(const LogicalOperator &op);
rust::String lo_create_user_password(const LogicalOperator &op);

// ---- CTE ----
size_t lo_cte_table_index(const LogicalOperator &op);
size_t lo_cte_ref_index(const LogicalOperator &op);

// ---- ColumnDataGet (CHUNK_GET) ----
size_t lo_chunk_get_row_count(const LogicalOperator &op);
size_t lo_chunk_get_column_count(const LogicalOperator &op);
std::unique_ptr<Value> lo_chunk_get_value(const LogicalOperator &op, size_t column, size_t row);

// ---- ComparisonJoin: general accessors ----
uint8_t lo_join_type(const LogicalOperator &op);
size_t lo_join_condition_count(const LogicalOperator &op);
bool lo_join_condition_is_comparison(const LogicalOperator &op, size_t index);
const Expression &lo_join_condition_expression(const LogicalOperator &op, size_t index);
const Expression &lo_join_condition_left(const LogicalOperator &op, size_t index);
const Expression &lo_join_condition_right(const LogicalOperator &op, size_t index);
uint8_t lo_join_condition_comparison(const LogicalOperator &op, size_t index);
size_t lo_join_pushdown_target_count(const LogicalOperator &op);
size_t lo_join_pushdown_set_id(const LogicalOperator &op, size_t target);
size_t lo_join_pushdown_column_count(const LogicalOperator &op, size_t target);
size_t lo_join_pushdown_probe_table(const LogicalOperator &op, size_t target, size_t index);
size_t lo_join_pushdown_probe_column(const LogicalOperator &op, size_t target, size_t index);
size_t lo_join_pushdown_condition_index(const LogicalOperator &op, size_t target, size_t index);
bool lo_join_pushdown_compares_scan_column_directly(const LogicalOperator &op, size_t target, size_t index);
size_t lo_join_left_projection_map_count(const LogicalOperator &op);
size_t lo_join_left_projection_map_index(const LogicalOperator &op, size_t index);
size_t lo_join_right_projection_map_count(const LogicalOperator &op);
size_t lo_join_right_projection_map_index(const LogicalOperator &op, size_t index);

// ---- DelimJoin / DelimGet ----
size_t lo_delim_join_column_count(const LogicalOperator &op);
const Expression &lo_delim_join_column(const LogicalOperator &op, size_t index);
bool lo_delim_join_is_flipped(const LogicalOperator &op);
size_t lo_delim_get_column_count(const LogicalOperator &op);
BridgeLogicalType lo_delim_get_column_type(const LogicalOperator &op, size_t index);

// ---- ExpressionList ----
size_t expr_list_count(const ExpressionList &list);
const Expression &expr_list_get(const ExpressionList &list, size_t index);

// ---- Expression: shared ----
uint8_t expr_type(const Expression &expr);
const LogicalType &expr_return_type(const Expression &expr);
bool expr_has_alias(const Expression &expr);
rust::String expr_alias(const Expression &expr);

const Value &expr_constant(const Expression &expr);

// ---- LogicalType ----
BridgeLogicalType logical_type_flat(const LogicalType &type);
size_t logical_type_struct_field_count(const LogicalType &type);
rust::String logical_type_struct_field_name(const LogicalType &type, size_t index);
const LogicalType &logical_type_struct_field_type(const LogicalType &type, size_t index);
const LogicalType &logical_type_list_element_type(const LogicalType &type);

const LogicalType &value_type(const Value &v);
bool value_is_null(const Value &v);
bool value_bool(const Value &v);
int8_t value_i8(const Value &v);
int16_t value_i16(const Value &v);
int32_t value_i32(const Value &v);
int64_t value_i64(const Value &v);
uint8_t value_u8(const Value &v);
uint16_t value_u16(const Value &v);
uint32_t value_u32(const Value &v);
uint64_t value_u64(const Value &v);
float value_f32(const Value &v);
double value_f64(const Value &v);
rust::String value_string(const Value &v);
BridgeDecimalValue value_decimal(const Value &v);
BridgeHugeint value_hugeint(const Value &v);
int32_t value_date(const Value &v);
int64_t value_timestamp(const Value &v);
int64_t value_timestamp_tz(const Value &v);
int32_t value_interval_months(const Value &v);
int32_t value_interval_days(const Value &v);
int64_t value_interval_micros(const Value &v);
size_t value_list_element_count(const Value &v);
const Value &value_list_element(const Value &v, size_t index);
const Value &value_struct_field(const Value &v, size_t index);

std::unique_ptr<Value> build_boolean_value(bool value);
std::unique_ptr<Value> build_int8_value(int8_t value);
std::unique_ptr<Value> build_int16_value(int16_t value);
std::unique_ptr<Value> build_int32_value(int32_t value);
std::unique_ptr<Value> build_int64_value(int64_t value);
std::unique_ptr<Value> build_uint8_value(uint8_t value);
std::unique_ptr<Value> build_uint16_value(uint16_t value);
std::unique_ptr<Value> build_uint32_value(uint32_t value);
std::unique_ptr<Value> build_uint64_value(uint64_t value);
std::unique_ptr<Value> build_int128_value(int64_t upper, uint64_t lower);
std::unique_ptr<Value> build_float32_value(float value);
std::unique_ptr<Value> build_float64_value(double value);
std::unique_ptr<Value> build_decimal_value(int64_t upper, uint64_t lower, uint8_t width, uint8_t scale);
std::unique_ptr<Value> build_varchar_value(rust::Str value);
std::unique_ptr<Value> build_variant_value(rust::Str text);
std::unique_ptr<Value> build_date_value(int32_t days);
std::unique_ptr<Value> build_timestamp_value(int64_t micros);
std::unique_ptr<Value> build_timestamp_tz_value(int64_t micros);
std::unique_ptr<Value> build_interval_value(int32_t months, int32_t days, int64_t micros);
std::unique_ptr<Value> build_null_value(BridgeLogicalType logical_type);
std::unique_ptr<Value> build_list_value(BridgeLogicalType element_type, std::unique_ptr<ValueList> elements);
std::unique_ptr<Value> build_null_list_value(BridgeLogicalType element_type);

size_t expr_ref_index(const Expression &expr);
size_t expr_columnref_index(const Expression &expr);

const Expression &expr_comparison_left(const Expression &expr);
const Expression &expr_comparison_right(const Expression &expr);

const Expression &expr_between_input(const Expression &expr);
const Expression &expr_between_lower(const Expression &expr);
const Expression &expr_between_upper(const Expression &expr);
bool expr_between_lower_inclusive(const Expression &expr);
bool expr_between_upper_inclusive(const Expression &expr);

bool expr_equals(const Expression &left, const Expression &right);
rust::String expr_aggregate_name(const Expression &expr);
bool expr_aggregate_distinct(const Expression &expr);
size_t expr_aggregate_child_count(const Expression &expr);
const Expression &expr_aggregate_child(const Expression &expr, size_t index);
bool expr_aggregate_has_filter(const Expression &expr);

rust::String expr_function_name(const Expression &expr);
size_t expr_function_child_count(const Expression &expr);
const Expression &expr_function_child(const Expression &expr, size_t index);

size_t expr_operator_child_count(const Expression &expr);
const Expression &expr_operator_child(const Expression &expr, size_t index);

size_t expr_conjunction_child_count(const Expression &expr);
const Expression &expr_conjunction_child(const Expression &expr, size_t index);

size_t expr_case_check_count(const Expression &expr);
const Expression &expr_case_when(const Expression &expr, size_t index);
const Expression &expr_case_then(const Expression &expr, size_t index);
const Expression &expr_case_else(const Expression &expr);

const Expression &expr_cast_child(const Expression &expr);
bool expr_cast_is_try(const Expression &expr);
