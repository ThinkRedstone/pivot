#include "utf8proc_wrapper.hpp"
#include "duckdb-planner/src/duckdb_bridge/mod.rs.h"
#include "duckdb-planner/src/duckdb_bridge/cpp/bridge.h"
#include "duckdb-planner/src/duckdb_bridge/cpp/storage_info.h"
#include "duckdb-planner/src/duckdb_bridge/cpp/catalog/table_entry.h"
#include "duckdb-planner/src/duckdb_bridge/cpp/catalog/schema_entry.h"
#include "duckdb/common/enum_util.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/catalog/catalog_search_path.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/planner/operator/logical_copy_from_stdin.hpp"
#include "duckdb/planner/operator/logical_explain.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_unnest.hpp"
#include "duckdb/planner/operator/logical_window.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_create.hpp"
#include "duckdb/parser/parsed_data/create_schema_info.hpp"
#include "duckdb/planner/operator/logical_drop.hpp"
#include "duckdb/planner/operator/logical_transaction.hpp"
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/parser/parsed_data/transaction_info.hpp"
#include "duckdb/execution/operator/join/join_filter_pushdown.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_set.hpp"
#include "duckdb/planner/operator/logical_reset.hpp"
#include "duckdb/planner/operator/logical_compact.hpp"
#include "duckdb/planner/operator/logical_vacuum.hpp"
#include "duckdb/planner/operator/logical_create_user.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_unnest_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/planner/planner.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "core_functions_extension.hpp"
#include "icu_extension.hpp"
#include "duckdb-planner/src/duckdb_bridge/cpp/extension.h"

// nlohmann/json is used only to parse DuckDB's own exception text (which DuckDB
// emits as JSON); the C++/Rust bridge itself no longer serializes anything.
#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using std::string;

struct UnsupportedPlanError : public std::runtime_error {
	using std::runtime_error::runtime_error;
};

// Cast a const LogicalOperator/Expression to the concrete DuckDB subtype. The
// accessors take const references (cxx passes shared references as const), but
// some reads (taking the table handle, ToExpression) need a mutable object;
// const_cast keeps the accessor signatures uniform.
template <typename T>
static T &as(const LogicalOperator &op) {
	return const_cast<LogicalOperator &>(op).Cast<T>();
}
template <typename T>
static const T &as_expr(const Expression &expr) {
	return expr.Cast<T>();
}

std::string bridge_exception_message(const std::exception &e) {
	using json = nlohmann::json;
	auto parsed = json::parse(e.what(), nullptr, false);
	if (parsed.is_object()) {
		auto message_it = parsed.find("exception_message");
		if (message_it != parsed.end() && message_it->is_string()) {
			auto type_it = parsed.find("exception_type");
			if (type_it != parsed.end() && type_it->is_string()) {
				return type_it->get<string>() + ": " + message_it->get<string>();
			}
			return message_it->get<string>();
		}
	}
	return e.what();
}

static BridgeErrorInfo make_error(const string &kind, const string &message,
                                  std::optional<string> position = std::nullopt) {
	BridgeErrorInfo error;
	error.kind = rust::String::lossy(kind);
	error.message = rust::String::lossy(message);
	error.has_position = position.has_value();
	error.position = rust::String::lossy(position.value_or(""));
	return error;
}

static BridgeErrorInfo build_duckdb_error(const duckdb::Exception &e) {
	using json = nlohmann::json;
	auto parsed = json::parse(e.what(), nullptr, false);
	string message = e.what();
	std::optional<string> position;

	if (parsed.is_object()) {
		if (auto message_it = parsed.find("exception_message");
		    message_it != parsed.end() && message_it->is_string()) {
			message = message_it->get<string>();
		}
		if (auto position_it = parsed.find("position"); position_it != parsed.end()) {
			if (position_it->is_string()) {
				position = position_it->get<string>();
			} else if (position_it->is_number_integer()) {
				position = std::to_string(position_it->get<int64_t>());
			} else if (position_it->is_number_unsigned()) {
				position = std::to_string(position_it->get<uint64_t>());
			} else if (!position_it->is_null()) {
				position = position_it->dump();
			}
		}
	}

	return make_error("duckdb_planning", message, position);
}

// Run `body`, turning any exception it throws into the error a bridge result
// carries. The error is empty (no kind) when `body` returns normally.
template <class F>
static BridgeErrorInfo catch_bridge_error(F &&body) {
	try {
		body();
	} catch (duckdb::Exception &e) {
		return build_duckdb_error(e);
	} catch (const UnsupportedPlanError &e) {
		return make_error("unsupported_plan", e.what());
	} catch (const std::exception &e) {
		return make_error("bridge_error", e.what());
	} catch (...) {
		return make_error("bridge_error", "unknown C++ exception");
	}
	return BridgeErrorInfo {};
}

// Create new context for an in-memory DB. The context only binds and optimizes
// statements and never executes one, so it runs with a single thread: by
// default DuckDB starts a worker per core, which makes creating a context
// cost milliseconds and leaves those workers idle for the context's lifetime.
DuckPlannerContext::DuckPlannerContext(rust::Box<CatalogContext> catalog)
    : catalog(std::move(catalog)),
      config({{"threads", duckdb::Value::BIGINT(1)}}, false),
      db(nullptr, &this->config),
      con(db) {
	db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
	db.LoadStaticExtension<duckdb::IcuExtension>();
	db.LoadStaticExtension<PivotExtension>();

	// DuckDB builds its keyword table from the SQL grammar the first time it
	// asks whether a name is a keyword. Building it here keeps that out of
	// the first statement planned.
	duckdb::KeywordHelper::IsKeyword("select");

        auto timezone_result = con.Query("SET TimeZone='UTC'");
        if (timezone_result->HasError()) {
                throw std::runtime_error(timezone_result->GetError());
        }

        // Pivot runs a correlated subquery as a delim join, so the binder must
        // keep that shape instead of lowering it into materialized CTEs.
        auto delim_result = con.Query("SET delim_join_as_cte=false");
        if (delim_result->HasError()) {
                throw std::runtime_error(delim_result->GetError());
        }

        // Pivot holds a DECIMAL in at most 128 bits, so arithmetic keeps its
        // results within 38 digits.
        auto decimal_result = con.Query("SET max_decimal_width=38");
        if (decimal_result->HasError()) {
                throw std::runtime_error(decimal_result->GetError());
        }

        // `~`, `!~` and SIMILAR TO match a pattern against the whole value.
        auto regex_result = con.Query("SET regex_match_operator_semantics='full'");
        if (regex_result->HasError()) {
                throw std::runtime_error(regex_result->GetError());
        }

        // top_n_window_elimination rewrites `row_number() OVER (...) <= N` into
        // an aggregate that collects each partition's rows into a list and
        // unnests it. Pivot has neither lists nor unnest; its window operator
        // applies such a limit itself.
        //
        // duplicate_eliminated_domain replaces a delim scan with a copy of the
        // scan it deduplicates, and DuckDB copies a plan by serializing it,
        // which a pivot scan does not support.
        //
        // distinct_aggregate_rewrite computes each DISTINCT aggregate in its
        // own grouped aggregate and joins the results on keys that treat NULLs
        // as equal. Pivot runs mixed DISTINCT aggregates in one operator and
        // has no such join.
        //
        // case_to_filter_aggregate turns an aggregate over a CASE into an
        // aggregate with a FILTER clause, which pivot does not run.
        //
        // aggregate_reuse and partial_aggregate_pushdown compute an aggregate
        // in two steps: one operator exports each group's unfinished state
        // and another combines and finalizes those states. Pivot's
        // aggregates do not export their states.
        //
        // group_by_top_key puts a filter under a grouped aggregate whose
        // Top-N orders by its group keys. The filter tracks the smallest keys
        // seen so far and drops the rows that sort after them. Pivot has no
        // such operator.
        auto disable_result = con.Query(
            "SET disabled_optimizers='compressed_materialization,empty_result_pullup,regex_range,"
            "top_n_window_elimination,duplicate_eliminated_domain,distinct_aggregate_rewrite,"
            "case_to_filter_aggregate,aggregate_reuse,partial_aggregate_pushdown,group_by_top_key'");
        if (disable_result->HasError()) {
                throw std::runtime_error(disable_result->GetError());
        }

	// Point the pivotdb storage extension at our catalog context, then attach one
	// DuckDB database per datastore. All attached databases share this one
	// PivotStorageInfo; each ATTACH's alias is the datastore name, which the
	// schema-entry lookups pass back so a table lookup routes to that datastore's
	// snapshot in the current transaction. Finally make the default datastore the
	// current database, so unqualified names resolve against it.
	auto ext = duckdb::StorageExtension::Find(
	    duckdb::DBConfig::GetConfig(*db.instance), "pivotdb");
	ext->storage_info = duckdb::make_shared_ptr<PivotStorageInfo>();
	RegisterPivotTableFunctions(*con.context, *this->catalog);

	for (const auto &name : catalog_context_names(*this->catalog)) {
		std::string db_name(name);
		std::string sql = "ATTACH " + duckdb::KeywordHelper::WriteQuoted(db_name, '\'') +
		                  " AS " + duckdb::KeywordHelper::WriteQuoted(db_name, '"') +
		                  " (TYPE pivotdb)";
		auto attach_result = con.Query(sql);
		if (attach_result->HasError()) {
			throw std::runtime_error(attach_result->GetError());
		}
	}

	// Make the default datastore the current database. Set the search path
	// directly rather than through `USE`: the binder verifies a `USE` target's
	// schema through the catalog, and schema lookups need a published
	// transaction, which only exists while a plan is being extracted. The
	// unverified path is checked at bind time by every plan that resolves an
	// unqualified name through it.
	std::string default_name(catalog_context_default(*this->catalog));
	duckdb::ClientData::Get(*con.context)
	    .catalog_search_path->Set(
	        duckdb::CatalogSearchEntry(duckdb::Identifier(default_name), duckdb::Identifier::DefaultSchema()),
	        duckdb::CatalogSetPathType::SET_DIRECTLY);
}

std::unique_ptr<DuckPlannerContext> new_context(rust::Box<CatalogContext> catalog) {
	return std::unique_ptr<DuckPlannerContext>(
	    new DuckPlannerContext(std::move(catalog)));
}

// The Rust walk takes the pivot table handles out of the catalog entries, so the
// entries are only cleared once the walk is done and this handle drops. Destroy
// the plan tree first (it references the entries), then clear them.
PlanHandle::~PlanHandle() {
	root.reset();
	if (ctx) {
		PivotStorageInfo::Get(*ctx->db.instance).ClearTableEntries();
	}
}

using ParameterData = duckdb::identifier_map_t<duckdb::BoundParameterData>;

// Bind `value` to placeholder `$index`. DuckDB binds a placeholder that already
// has a value as a constant, which is how bound params end up in the plan. The
// type is passed explicitly to prevent DuckDB from coercing the value into a
// different type than the one passed to us.
static void bind_parameter(ParameterData &parameter_data, duckdb::idx_t index,
                           const duckdb::Value &value) {
	parameter_data.emplace(duckdb::Identifier(std::to_string(index)),
	                       duckdb::BoundParameterData(value, value.type()));
}

// Parse `query` as a single statement and bind it with `parameter_data`, then
// hand the planner to `use_planner` while the binding transaction is still open.
template <class F>
static void bind_statement(duckdb::Connection &con, const std::string &query,
                           const ParameterData &parameter_data, F &&use_planner) {
	auto statements = con.ExtractStatements(query);
	if (statements.size() != 1) {
		throw duckdb::InvalidInputException("a plan can only be extracted from a single statement");
	}
	con.context->RunFunctionInTransaction([&]() {
		duckdb::Planner planner(*con.context);
		planner.parameter_data = parameter_data;
		planner.CreatePlan(std::move(statements[0]));
		use_planner(planner);
	});
}

// Binds and optimizes one statement into a logical plan, additionally returning
// the binder-resolved result column names (in select order) via `result_names`.
// The binder, optimizer and resolver steps are all public API, so the plan and
// the names are produced here without executing anything.
static duckdb::unique_ptr<duckdb::LogicalOperator>
extract_plan_with_names(duckdb::Connection &con, const std::string &query,
                        const ValueList &parameters,
                        duckdb::vector<std::string> &result_names, bool &requires_rebind) {
	auto &context = *con.context;
	ParameterData parameter_data;
	for (duckdb::idx_t i = 0; i < parameters.values.size(); i++) {
		bind_parameter(parameter_data, i + 1, parameters.values[i]);
	}
	duckdb::unique_ptr<duckdb::LogicalOperator> plan;
	bind_statement(con, query, parameter_data, [&](duckdb::Planner &planner) {
		// A placeholder left without a value produces no plan to optimize.
		if (!planner.plan || planner.properties.parameter_count != parameters.values.size()) {
			throw duckdb::InvalidInputException(
			    "statement takes " + std::to_string(planner.properties.parameter_count) +
			    " parameters, " + std::to_string(parameters.values.size()) + " were supplied");
		}
		// The binder resolves the client-facing result column names before
		// optimization rewrites the plan; capture them while still intact.
		for (auto &name : planner.names) {
			result_names.push_back(name.GetIdentifierName());
		}
		requires_rebind = planner.properties.always_require_rebind;
		plan = std::move(planner.plan);
		if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
			duckdb::Optimizer optimizer(*planner.binder, context);
			plan = optimizer.Optimize(std::move(plan));
		}
		plan->ResolveOperatorTypes();
	});
	return plan;
}

// Publishes the pivot transaction for the duration of one plan: every table
// lookup during binding reads it off the storage info (see
// `PivotSchemaCatalogEntry::LookupEntry`) and the destructor clears it, so the
// pointer never outlives the `extract_plan` call that owns the referent.
struct CurrentTransactionScope {
	PivotStorageInfo &storage_info;

	CurrentTransactionScope(PivotStorageInfo &storage_info, const TransactionContext &transaction)
	    : storage_info(storage_info) {
		storage_info.current_transaction = &transaction;
	}
	~CurrentTransactionScope() {
		storage_info.current_transaction = nullptr;
		storage_info.schema_existence.clear();
	}
};

ExtractPlanResult extract_plan(DuckPlannerContext &ctx, rust::Str query,
                               const ValueList &parameters,
                               const TransactionContext &transaction) {
	duckdb::unique_ptr<duckdb::LogicalOperator> plan;
	duckdb::vector<std::string> name_list;
	bool requires_rebind = false;
	CurrentTransactionScope transaction_scope(PivotStorageInfo::Get(*ctx.db.instance), transaction);

	ExtractPlanResult result;
	result.error = catch_bridge_error([&]() {
		std::string query_str(query.data(), query.size());
		// The result column names DuckDB would hand a client, in select order
		// (e.g. `["hour", "count_star()"]` for `SELECT f(t) AS hour, COUNT(*)`).
		plan = extract_plan_with_names(ctx.con, query_str, parameters, name_list, requires_rebind);
		// Rewrite DuckDB's column *bindings* (table_index, column_index) into
		// positional BoundReference indices against each operator's actual child
		// output. This is the standard resolution DuckDB runs before execution;
		// the Rust walk then reads those positional indices directly.
		duckdb::ColumnBindingResolver resolver;
		resolver.VisitOperator(*plan);
	});

	if (!result.error.kind.empty()) {
		// No plan was produced, so nothing took the table handles; free the
		// per-plan catalog entries now.
		PivotStorageInfo::Get(*ctx.db.instance).ClearTableEntries();
		return result;
	}

	auto handle = std::make_unique<PlanHandle>();
	handle->root = std::move(plan);
	handle->ctx = &ctx;
	result.plan = std::move(handle);
	result.requires_rebind = requires_rebind;
	for (auto &name : name_list) {
		result.output_names.push_back(rust::String::lossy(name));
	}
	return result;
}

DescribeStatementResult describe_statement(DuckPlannerContext &ctx, rust::Str query,
                                           const ValueList &hints,
                                           const TransactionContext &transaction) {
	CurrentTransactionScope transaction_scope(PivotStorageInfo::Get(*ctx.db.instance), transaction);
	auto parameter_types = std::make_unique<std::vector<LogicalType>>();
	auto result_types = std::make_unique<std::vector<LogicalType>>();

	DescribeStatementResult result;
	result.root_operator_type = static_cast<uint8_t>(duckdb::LogicalOperatorType::LOGICAL_INVALID);
	result.error = catch_bridge_error([&]() {
		auto is_hinted = [&](duckdb::idx_t index) {
			return index < hints.values.size() &&
			       hints.values[index].type().id() != duckdb::LogicalTypeId::UNKNOWN;
		};
		// DuckDB only takes a placeholder's type along with a value (its
		// `BoundParameterData`), so each hint arrives as a NULL of the hinted
		// type. A hinted placeholder binds as a constant of that type, so the
		// others infer their types around it. One without a hint stays unbound
		// for DuckDB to infer.
		ParameterData parameter_data;
		for (duckdb::idx_t i = 0; i < hints.values.size(); i++) {
			if (is_hinted(i)) {
				bind_parameter(parameter_data, i + 1, hints.values[i]);
			}
		}
		std::string query_str(query.data(), query.size());
		bind_statement(ctx.con, query_str, parameter_data, [&](duckdb::Planner &planner) {
			auto parameter_count = planner.properties.parameter_count;
			if (hints.values.size() > parameter_count) {
				throw duckdb::InvalidInputException(
				    "statement takes " + std::to_string(parameter_count) + " parameters, " +
				    std::to_string(hints.values.size()) + " type hints were supplied");
			}
			for (duckdb::idx_t i = 0; i < parameter_count; i++) {
				if (is_hinted(i)) {
					parameter_types->push_back(hints.values[i].type());
					continue;
				}
				auto entry = planner.value_map.find(duckdb::Identifier(std::to_string(i + 1)));
				// DuckDB leaves a placeholder that no context gives a type out of
				// value_map.
				parameter_types->push_back(entry == planner.value_map.end()
				                                     ? duckdb::LogicalType(duckdb::LogicalTypeId::UNKNOWN)
				                                     : entry->second->return_type);
			}
			// A placeholder no context types leaves DuckDB without a plan, so
			// the statement has no result shape yet.
			if (!planner.plan) {
				return;
			}
			for (auto &name : planner.names) {
				result.result_names.push_back(rust::String::lossy(name.GetIdentifierName()));
			}
			result_types->assign(planner.types.begin(), planner.types.end());
			result.root_operator_type = static_cast<uint8_t>(planner.plan->type);
		});
	});
	// Binding created per-statement catalog entries, and no plan takes them.
	PivotStorageInfo::Get(*ctx.db.instance).ClearTableEntries();
	result.parameter_types = std::move(parameter_types);
	result.result_types = std::move(result_types);
	return result;
}


std::unique_ptr<ValueList> new_value_list() {
	return std::make_unique<ValueList>();
}

void push_value(ValueList &values, std::unique_ptr<Value> value) {
	values.values.push_back(std::move(*value));
}

const LogicalOperator &plan_root(const PlanHandle &plan) {
	return *plan.root;
}

size_t rowid_column_id() {
	return static_cast<size_t>(duckdb::COLUMN_IDENTIFIER_ROW_ID);
}

rust::String logical_type_id_name(uint8_t id) {
	return rust::String::lossy(duckdb::LogicalTypeIdToString(static_cast<duckdb::LogicalTypeId>(id)));
}

rust::String expression_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::ExpressionTypeToString(static_cast<duckdb::ExpressionType>(type)));
}

rust::String join_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::JoinTypeToString(static_cast<duckdb::JoinType>(type)));
}

rust::String logical_operator_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::EnumUtil::ToString(static_cast<duckdb::LogicalOperatorType>(type)));
}

rust::String limit_node_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::EnumUtil::ToString(static_cast<duckdb::LimitNodeType>(type)));
}

rust::String order_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::EnumUtil::ToString(static_cast<duckdb::OrderType>(type)));
}

rust::String order_by_null_type_name(uint8_t type) {
	return rust::String::lossy(duckdb::EnumUtil::ToString(static_cast<duckdb::OrderByNullType>(type)));
}

// ---- LogicalOperator: shared structure ----

uint8_t lo_type(const LogicalOperator &op) {
	return static_cast<uint8_t>(op.type);
}

rust::String lo_name(const LogicalOperator &op) {
	return rust::String::lossy(const_cast<LogicalOperator &>(op).GetName());
}

size_t lo_child_count(const LogicalOperator &op) {
	return op.children.size();
}

const LogicalOperator &lo_child(const LogicalOperator &op, size_t index) {
	return *op.children[index];
}

// ---- Projection ----

size_t lo_projection_expr_count(const LogicalOperator &op) {
	return as<duckdb::LogicalProjection>(op).expressions.size();
}

const Expression &lo_projection_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalProjection>(op).expressions[index];
}

// ---- ExpressionGet (VALUES) ----

size_t lo_values_row_count(const LogicalOperator &op) {
	return as<duckdb::LogicalExpressionGet>(op).expressions.size();
}

size_t lo_values_column_count(const LogicalOperator &op) {
	return as<duckdb::LogicalExpressionGet>(op).expr_types.size();
}

const Expression &lo_values_expr(const LogicalOperator &op, size_t row, size_t column) {
	return *as<duckdb::LogicalExpressionGet>(op).expressions[row][column];
}

// ---- Insert ----

rust::Box<OptionalTableWrapper> lo_insert_take_table(const LogicalOperator &op) {
	auto &insert = as<duckdb::LogicalInsert>(op);
	auto &pivot_entry = insert.table.Cast<PivotTableCatalogEntry>();
	return std::move(pivot_entry.table);
}

size_t lo_insert_column_map_count(const LogicalOperator &op) {
	return as<duckdb::LogicalInsert>(op).column_index_map.size();
}

bool lo_insert_column_map_has_source(const LogicalOperator &op, size_t index) {
	auto source = as<duckdb::LogicalInsert>(op).column_index_map[duckdb::PhysicalIndex(index)];
	return source != duckdb::DConstants::INVALID_INDEX;
}

size_t lo_insert_column_map_source(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalInsert>(op).column_index_map[duckdb::PhysicalIndex(index)];
}

bool lo_insert_returns_rows(const LogicalOperator &op) {
	return as<duckdb::LogicalInsert>(op).return_chunk;
}

// ---- Filter ----

size_t lo_filter_expr_count(const LogicalOperator &op) {
	return as<duckdb::LogicalFilter>(op).expressions.size();
}

const Expression &lo_filter_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalFilter>(op).expressions[index];
}

size_t lo_filter_projection_map_count(const LogicalOperator &op) {
	return as<duckdb::LogicalFilter>(op).projection_map.size();
}

size_t lo_filter_projection_map_index(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalFilter>(op).projection_map[index];
}

// Whether a type is a STRUCT or a TUPLE. A TUPLE is a struct whose fields have
// no names, such as the `(a, b)` of a row literal.
static bool is_struct_or_tuple(const duckdb::LogicalType &type) {
	return type.id() == duckdb::LogicalTypeId::STRUCT || type.id() == duckdb::LogicalTypeId::TUPLE;
}

// Read a DuckDB LogicalType into the FFI struct: the id discriminant plus the
// width/scale that complete a DECIMAL (zero for every other id). A TUPLE is
// reported as the STRUCT it is laid out as.
static BridgeLogicalType bridge_logical_type(const duckdb::LogicalType &type) {
	BridgeLogicalType out;
	out.id = static_cast<uint8_t>(is_struct_or_tuple(type) ? duckdb::LogicalTypeId::STRUCT : type.id());
	out.decimal_width = 0;
	out.decimal_scale = 0;
	if (type.id() == duckdb::LogicalTypeId::DECIMAL) {
		out.decimal_width = duckdb::DecimalType::GetWidth(type);
		out.decimal_scale = duckdb::DecimalType::GetScale(type);
	}
	return out;
}

BridgeLogicalType logical_type_flat(const LogicalType &type) {
	return bridge_logical_type(type);
}

// The fields of a STRUCT type. The type is checked here because DuckDB's own
// accessor only asserts it in debug builds.
static const duckdb::child_list_t<LogicalType> &struct_fields(const LogicalType &type) {
	if (!is_struct_or_tuple(type)) {
		throw duckdb::InternalException("expected a STRUCT type, got %s", type.ToString());
	}
	return duckdb::StructType::GetChildTypes(type);
}

size_t logical_type_struct_field_count(const LogicalType &type) {
	return struct_fields(type).size();
}

// Empty for a field of an unnamed struct, such as a `(a, b)` tuple.
rust::String logical_type_struct_field_name(const LogicalType &type, size_t index) {
	return rust::String::lossy(struct_fields(type)[index].first.GetIdentifierName());
}

const LogicalType &logical_type_struct_field_type(const LogicalType &type, size_t index) {
	return struct_fields(type)[index].second;
}

// The type is checked here because DuckDB's own accessor only asserts it in
// debug builds.
const LogicalType &logical_type_list_element_type(const LogicalType &type) {
	if (type.id() != duckdb::LogicalTypeId::LIST) {
		throw duckdb::InternalException("expected a LIST type, got %s", type.ToString());
	}
	return duckdb::ListType::GetChildType(type);
}

const LogicalType &lo_filter_type_id(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalFilter>(op).types[index];
}

// ---- OrderBy ----

size_t lo_orderby_count(const LogicalOperator &op) {
	return as<duckdb::LogicalOrder>(op).orders.size();
}

uint8_t lo_orderby_direction(const LogicalOperator &op, size_t index) {
	return static_cast<uint8_t>(as<duckdb::LogicalOrder>(op).orders[index].type);
}

uint8_t lo_orderby_null_order(const LogicalOperator &op, size_t index) {
	return static_cast<uint8_t>(as<duckdb::LogicalOrder>(op).orders[index].null_order);
}

const Expression &lo_orderby_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalOrder>(op).orders[index].expression;
}

// ---- Aggregate ----

size_t lo_aggregate_group_count(const LogicalOperator &op) {
	return as<duckdb::LogicalAggregate>(op).groups.size();
}

const Expression &lo_aggregate_group(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalAggregate>(op).groups[index];
}

size_t lo_aggregate_expr_count(const LogicalOperator &op) {
	return as<duckdb::LogicalAggregate>(op).expressions.size();
}

const Expression &lo_aggregate_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalAggregate>(op).expressions[index];
}

// ---- Window ----

size_t lo_window_expr_count(const LogicalOperator &op) {
	return as<duckdb::LogicalWindow>(op).expressions.size();
}

const Expression &lo_window_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalWindow>(op).expressions[index];
}

size_t expr_window_partition_count(const Expression &expr) {
	return as_expr<duckdb::BoundWindowExpression>(expr).Partitions().size();
}

const Expression &expr_window_partition(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundWindowExpression>(expr).Partitions()[index];
}

size_t expr_window_order_count(const Expression &expr) {
	return as_expr<duckdb::BoundWindowExpression>(expr).OrderBy().size();
}

uint8_t expr_window_order_direction(const Expression &expr, size_t index) {
	return static_cast<uint8_t>(as_expr<duckdb::BoundWindowExpression>(expr).OrderBy()[index].type);
}

uint8_t expr_window_order_null_order(const Expression &expr, size_t index) {
	return static_cast<uint8_t>(as_expr<duckdb::BoundWindowExpression>(expr).OrderBy()[index].null_order);
}

const Expression &expr_window_order_expr(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundWindowExpression>(expr).OrderBy()[index].expression;
}

// The function's arguments. For LAG and LEAD these are the value, then the
// offset and the default when they were written.
size_t expr_window_argument_count(const Expression &expr) {
	return as_expr<duckdb::BoundWindowExpression>(expr).GetChildren().size();
}

const Expression &expr_window_argument(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundWindowExpression>(expr).GetChildren()[index];
}

bool expr_window_ignores_nulls(const Expression &expr) {
	return as_expr<duckdb::BoundWindowExpression>(expr).IgnoreNulls();
}

// The aggregate's name for an aggregate used as a window function, and an
// empty string for the dedicated window functions.
rust::String expr_window_aggregate_name(const Expression &expr) {
	auto &window = as_expr<duckdb::BoundWindowExpression>(expr);
	return rust::String::lossy(window.AggregateFunction() ? window.AggregateFunction()->GetName().GetIdentifierName() : "");
}

// Whether the window expression has a DISTINCT or a FILTER clause.
bool expr_window_is_distinct_or_filtered(const Expression &expr) {
	auto &window = as_expr<duckdb::BoundWindowExpression>(expr);
	return window.Distinct() || window.Filter() != nullptr;
}

// Classifies the frame of a window expression that starts at the partition's
// first row and excludes nothing: 1 when it ends at the current row, 2 when
// it ends at the last row that ties with the current row on the order keys.
// Any other frame is 0.
uint8_t expr_window_running_frame(const Expression &expr) {
	auto &window = as_expr<duckdb::BoundWindowExpression>(expr);
	if (window.WindowStart() != duckdb::WindowBoundary::UNBOUNDED_PRECEDING ||
	    window.WindowExclude() != duckdb::WindowExcludeMode::NO_OTHER) {
		return 0;
	}
	switch (window.WindowEnd()) {
	case duckdb::WindowBoundary::CURRENT_ROW_ROWS:
		return 1;
	case duckdb::WindowBoundary::CURRENT_ROW_RANGE:
	case duckdb::WindowBoundary::CURRENT_ROW_GROUPS:
		return 2;
	default:
		return 0;
	}
}

// The ordering written inside the function call itself, as in
// `rank(ORDER BY x) OVER (...)`, which replaces the OVER clause's ordering for
// that function.
size_t expr_window_argument_order_count(const Expression &expr) {
	return as_expr<duckdb::BoundWindowExpression>(expr).ArgOrders().size();
}

// ---- Distinct ----

bool lo_distinct_is_distinct_on(const LogicalOperator &op) {
	return as<duckdb::LogicalDistinct>(op).distinct_type == duckdb::DistinctType::DISTINCT_ON;
}

size_t lo_distinct_target_count(const LogicalOperator &op) {
	return as<duckdb::LogicalDistinct>(op).distinct_targets.size();
}

const Expression &lo_distinct_target(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalDistinct>(op).distinct_targets[index];
}

// ---- Unnest ----
//
// The operator holds one BoundUnnestExpression per unnested list. Its child is
// the list being unnested and its return type is the type of one element.

size_t lo_unnest_list_count(const LogicalOperator &op) {
	return as<duckdb::LogicalUnnest>(op).expressions.size();
}

const Expression &lo_unnest_list(const LogicalOperator &op, size_t index) {
	auto &unnest = *as<duckdb::LogicalUnnest>(op).expressions[index];
	return *as_expr<duckdb::BoundUnnestExpression>(unnest).Child();
}

const LogicalType &lo_unnest_element_type(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalUnnest>(op).expressions[index]->GetReturnType();
}

// ---- TopN ----

size_t lo_topn_order_count(const LogicalOperator &op) {
	return as<duckdb::LogicalTopN>(op).orders.size();
}

uint8_t lo_topn_order_direction(const LogicalOperator &op, size_t index) {
	return static_cast<uint8_t>(as<duckdb::LogicalTopN>(op).orders[index].type);
}

uint8_t lo_topn_order_null_order(const LogicalOperator &op, size_t index) {
	return static_cast<uint8_t>(as<duckdb::LogicalTopN>(op).orders[index].null_order);
}

const Expression &lo_topn_order_expr(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalTopN>(op).orders[index].expression;
}

size_t lo_topn_limit(const LogicalOperator &op) {
	return as<duckdb::LogicalTopN>(op).limit;
}

size_t lo_topn_offset(const LogicalOperator &op) {
	return as<duckdb::LogicalTopN>(op).offset;
}

bool lo_topn_has_dynamic_filter(const LogicalOperator &op) {
	return static_cast<bool>(as<duckdb::LogicalTopN>(op).dynamic_filter);
}

size_t lo_topn_dynamic_filter_data_id(const LogicalOperator &op) {
	return reinterpret_cast<uintptr_t>(as<duckdb::LogicalTopN>(op).dynamic_filter.get());
}

size_t lo_topn_dynamic_filter_column(const LogicalOperator &op) {
	// By plan-extract time ColumnBindingResolver has rewritten orders[0] into a
	// BoundReferenceExpression whose `index` is the column's position in the
	// TopN's child output.
	auto &topn = as<duckdb::LogicalTopN>(op);
	return topn.orders[0].expression->Cast<duckdb::BoundReferenceExpression>().Index();
}

uint8_t lo_topn_dynamic_filter_comparison(const LogicalOperator &op) {
	auto &topn = as<duckdb::LogicalTopN>(op);
	return static_cast<uint8_t>(topn.dynamic_filter->comparison_type);
}

// ---- Limit ----

uint8_t lo_limit_value_kind(const LogicalOperator &op) {
	return static_cast<uint8_t>(as<duckdb::LogicalLimit>(op).limit_val.Type());
}

size_t lo_limit_value(const LogicalOperator &op) {
	return as<duckdb::LogicalLimit>(op).limit_val.GetConstantValue();
}

uint8_t lo_limit_offset_kind(const LogicalOperator &op) {
	return static_cast<uint8_t>(as<duckdb::LogicalLimit>(op).offset_val.Type());
}

size_t lo_limit_offset(const LogicalOperator &op) {
	return as<duckdb::LogicalLimit>(op).offset_val.GetConstantValue();
}

// ---- Get: base table ----

bool lo_get_has_table(const LogicalOperator &op) {
	return static_cast<bool>(as<duckdb::LogicalGet>(op).GetTable());
}

rust::Box<OptionalTableWrapper> lo_get_take_table(const LogicalOperator &op) {
	auto &get = as<duckdb::LogicalGet>(op);
	auto &pivot_entry = get.GetTable()->Cast<PivotTableCatalogEntry>();
	return std::move(pivot_entry.table);
}

bool lo_get_has_bound_table_function(const LogicalOperator &op) {
	auto &get = as<duckdb::LogicalGet>(op);
	return dynamic_cast<const PivotTableFunctionBindData *>(get.bind_data.get()) != nullptr;
}

rust::Box<OptionalTableWrapper> lo_get_clone_bound_table_function(const LogicalOperator &op) {
	auto &get = as<duckdb::LogicalGet>(op);
	auto *bound = dynamic_cast<const PivotTableFunctionBindData *>(get.bind_data.get());
	if (!bound) {
		throw std::runtime_error("table function has no pivot bound table");
	}
	return clone_table_function_table(*bound->table);
}

// A LogicalGet reads `column_ids` off disk but may *output* only a subset /
// reordering of them, given by `projection_ids` (indices into column_ids). When
// `projection_ids` is set, the scan's output order, and therefore the positional
// indices ColumnBindingResolver assigns to every ref above the scan, follow
// projection_ids, so we report columns in that order.
static size_t get_output_source(const duckdb::LogicalGet &get, size_t index) {
	return get.projection_ids.empty() ? index : get.projection_ids[index];
}

size_t lo_get_output_count(const LogicalOperator &op) {
	auto &get = as<duckdb::LogicalGet>(op);
	return get.projection_ids.empty() ? get.GetColumnIds().size() : get.projection_ids.size();
}

size_t lo_get_output_column(const LogicalOperator &op, size_t index) {
	auto &get = as<duckdb::LogicalGet>(op);
	return get.GetColumnIds()[get_output_source(get, index)].GetPrimaryIndex();
}

BridgeLogicalType lo_get_output_type(const LogicalOperator &op, size_t index) {
	auto &get = as<duckdb::LogicalGet>(op);
	return bridge_logical_type(get.types[get_output_source(get, index)]);
}

// Depth of the field path DuckDB's pushdown-extract pass attached to a projected
// output column: 0 = the whole column is read; N = an N-segment field path
// (`commit.collection` = 2) is pushed, so we read only that leaf. Pushed paths
// are linear (one child per level), one output column per extracted path.
size_t lo_get_output_extract_depth(const LogicalOperator &op, size_t index) {
	auto &get = as<duckdb::LogicalGet>(op);
	const duckdb::ColumnIndex *cur = &get.GetColumnIds()[get_output_source(get, index)];
	size_t depth = 0;
	while (cur->ChildIndexCount() > 0) {
		cur = &cur->GetChildIndex(0);
		depth++;
	}
	return depth;
}

// The field name at 0-based segment `seg` of an output column's pushed extract
// path (segment 0 is the first field below the column, e.g. `commit`).
rust::String lo_get_output_extract_field(const LogicalOperator &op, size_t index, size_t seg) {
	auto &get = as<duckdb::LogicalGet>(op);
	const duckdb::ColumnIndex *cur = &get.GetColumnIds()[get_output_source(get, index)];
	for (size_t i = 0; i <= seg; i++) {
		cur = &cur->GetChildIndex(0);
	}
	return rust::String::lossy(cur->GetFieldName());
}

static const duckdb::vector<duckdb::unique_ptr<Expression>> &operand_expressions(const Expression &expr);

struct DynFilterInfo {
	uint64_t data_id;
	uint64_t column_idx;
	uint8_t comparison;
};

// Whether `expr` is a call to the internal table filter function named `name`.
static bool is_table_filter_function(const duckdb::Expression &expr, const char *name) {
	return expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_FUNCTION &&
	       as_expr<duckdb::BoundFunctionExpression>(expr).Function().GetName().GetIdentifierName() == name;
}

// The shared state of a dynamic filter applied to the filtered column itself,
// looking through one optional wrapper. Null for any other expression, and for
// a dynamic filter over an expression of the column, which pivot's scan does
// not evaluate.
static duckdb::DynamicFilterData *find_dynamic_filter_data(const duckdb::Expression &expr) {
	if (is_table_filter_function(expr, duckdb::OptionalFilterScalarFun::NAME)) {
		auto child = duckdb::ExpressionFilter::GetOptionalFilterChild(expr);
		return child ? find_dynamic_filter_data(*child) : nullptr;
	}
	if (!is_table_filter_function(expr, duckdb::DynamicFilterScalarFun::NAME)) {
		return nullptr;
	}
	auto &function = as_expr<duckdb::BoundFunctionExpression>(expr);
	if (function.GetChildren().size() != 1 ||
	    function.GetChildren()[0]->GetExpressionType() != duckdb::ExpressionType::BOUND_REF || !function.BindInfo()) {
		return nullptr;
	}
	return function.BindInfo()->Cast<duckdb::DynamicFilterFunctionData>().filter_data.get();
}

// Split the filter a scan holds on one output column into static-predicate
// conditions (appended to `conditions`) and dynamic-filter consumer entries
// (appended to `dynamic_filters`). Either output may be null when the caller
// only wants the other half.
//
// The filter is an expression over a placeholder for the column. An AND is
// unwrapped and its children processed independently at the same column. An
// optional filter that is not a recognised dynamic filter is dropped, which
// only forgoes an optimization. Anything else becomes a condition, with the
// placeholder replaced by a reference to the scan's output column.
static void collect_filter(const duckdb::Expression &filter, duckdb::idx_t proj_idx, duckdb::LogicalGet &get,
                           std::vector<duckdb::unique_ptr<duckdb::Expression>> *conditions,
                           std::vector<DynFilterInfo> *dynamic_filters) {
	if (filter.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
		for (auto &child : operand_expressions(filter)) {
			collect_filter(*child, proj_idx, get, conditions, dynamic_filters);
		}
		return;
	}

	if (auto *filter_data = find_dynamic_filter_data(filter)) {
		if (dynamic_filters) {
			auto storage_idx = get.GetColumnIds()[proj_idx].GetPrimaryIndex();
			dynamic_filters->push_back(DynFilterInfo {
			    reinterpret_cast<uintptr_t>(filter_data),
			    storage_idx,
			    static_cast<uint8_t>(filter_data->comparison_type),
			});
		}
		return;
	}

	if (duckdb::ExpressionFilter::IsOptionalExpression(filter)) {
		return;
	}
	if (duckdb::ExpressionFilter::ContainsInternalFunction(filter, duckdb::DynamicFilterScalarFun::NAME) ||
	    duckdb::ExpressionFilter::ContainsInternalFunction(filter, duckdb::BloomFilterScalarFun::NAME) ||
	    duckdb::ExpressionFilter::ContainsInternalFunction(filter, duckdb::PrefixRangeScalarFun::NAME)) {
		throw UnsupportedPlanError("a scan filter that must be applied uses a runtime filter pivot does not run");
	}

	if (conditions) {
		duckdb::ColumnBinding binding(get.table_index, duckdb::ProjectionIndex(proj_idx));
		auto col_ref = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(get.types[proj_idx], binding);
		// Tag the synthetic ref with the table's column name so a pushed-down
		// `col op const` filter renders as `col = 5`, not `#idx = 5`.
		auto storage_idx = get.GetColumnIds()[proj_idx].GetPrimaryIndex();
		if (storage_idx < get.names.size()) {
			col_ref->SetAlias(get.names[storage_idx]);
		}
		conditions->push_back(duckdb::ExpressionFilter(filter.Copy()).ToExpression(*col_ref));
	}
}

// Run `collect_filter` over every filter the scan holds. A filter over several
// columns has no single column to report against, so it is refused.
static void collect_get_filters(duckdb::LogicalGet &get,
                                std::vector<duckdb::unique_ptr<duckdb::Expression>> *conditions,
                                std::vector<DynFilterInfo> *dynamic_filters) {
	if (get.table_filters.HasMultiColumnFilters()) {
		throw UnsupportedPlanError("a scan filter over several columns");
	}
	for (auto &entry : get.table_filters) {
		auto &filter = duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "pivot plan bridge");
		collect_filter(*filter.expr, entry.GetIndex().GetIndex(), get, conditions, dynamic_filters);
	}
}

std::unique_ptr<ExpressionList> lo_get_pushed_conditions(const LogicalOperator &op) {
	auto &get = as<duckdb::LogicalGet>(op);
	auto list = std::make_unique<ExpressionList>();
	collect_get_filters(get, &list->exprs, nullptr);
	return list;
}

static std::vector<DynFilterInfo> collect_get_dynamic_filters(duckdb::LogicalGet &get) {
	std::vector<DynFilterInfo> out;
	collect_get_filters(get, nullptr, &out);
	return out;
}

size_t lo_get_dynamic_filter_count(const LogicalOperator &op) {
	return collect_get_dynamic_filters(as<duckdb::LogicalGet>(op)).size();
}

size_t lo_get_dynamic_filter_data_id(const LogicalOperator &op, size_t index) {
	return collect_get_dynamic_filters(as<duckdb::LogicalGet>(op))[index].data_id;
}

size_t lo_get_dynamic_filter_column(const LogicalOperator &op, size_t index) {
	return collect_get_dynamic_filters(as<duckdb::LogicalGet>(op))[index].column_idx;
}

uint8_t lo_get_dynamic_filter_comparison(const LogicalOperator &op, size_t index) {
	return collect_get_dynamic_filters(as<duckdb::LogicalGet>(op))[index].comparison;
}

// Join-filter-pushdown pairing data: the pointer identity of the scan's shared
// DynamicTableFilterSet (0 when no join pushes filters into this scan), the
// scan's table index, and the column_ids -> storage column mapping the join's
// probe column indexes resolve through.
size_t lo_get_join_filter_set_id(const LogicalOperator &op) {
	return reinterpret_cast<uintptr_t>(as<duckdb::LogicalGet>(op).dynamic_filters.get());
}

size_t lo_get_table_index(const LogicalOperator &op) {
	return as<duckdb::LogicalGet>(op).table_index.index;
}

size_t lo_get_column_ids_count(const LogicalOperator &op) {
	return as<duckdb::LogicalGet>(op).GetColumnIds().size();
}

size_t lo_get_storage_column(const LogicalOperator &op, size_t column_ids_index) {
	return as<duckdb::LogicalGet>(op).GetColumnIds()[column_ids_index].GetPrimaryIndex();
}

// ---- Get: table function ----

rust::String lo_get_function_name(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalGet>(op).function.GetName().GetIdentifierName());
}

bool lo_get_has_named_params(const LogicalOperator &op) {
	return !as<duckdb::LogicalGet>(op).named_parameters.empty();
}

size_t lo_get_param_count(const LogicalOperator &op) {
	return as<duckdb::LogicalGet>(op).parameters.size();
}

const Value &lo_get_param(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalGet>(op).parameters[index];
}

// ---- CreateTable ----

static duckdb::CreateTableInfo &create_table_info(const LogicalOperator &op) {
	return as<duckdb::LogicalCreateTable>(op).info->Base();
}

rust::String lo_create_table_name(const LogicalOperator &op) {
	return rust::String::lossy(create_table_info(op).GetQualifiedName().Name().GetIdentifierName());
}

rust::String lo_create_table_datastore(const LogicalOperator &op) {
	// DuckDB stores the resolved datastore/database for
	// `CREATE TABLE db.schema.t` in its native `catalog` field. It is empty when
	// the statement is unqualified.
	return rust::String::lossy(create_table_info(op).GetQualifiedName().Catalog().GetIdentifierName());
}

rust::String lo_create_table_schema(const LogicalOperator &op) {
	// DuckDB resolves the schema of `CREATE TABLE db.schema.t` into its native
	// `schema` field. It is empty when the statement named no schema.
	return rust::String::lossy(create_table_info(op).GetQualifiedName().Schema().GetIdentifierName());
}

// ---- CreateSchema ----

static duckdb::CreateSchemaInfo &create_schema_info(const LogicalOperator &op) {
	return as<duckdb::LogicalCreate>(op).info->Cast<duckdb::CreateSchemaInfo>();
}

rust::String lo_create_schema_name(const LogicalOperator &op) {
	return rust::String::lossy(create_schema_info(op).GetQualifiedName().Schema().GetIdentifierName());
}

rust::String lo_create_schema_datastore(const LogicalOperator &op) {
	// DuckDB stores the resolved datastore/database for `CREATE SCHEMA db.s` in
	// its native `catalog` field. It is empty when the statement is unqualified.
	return rust::String::lossy(create_schema_info(op).GetQualifiedName().Catalog().GetIdentifierName());
}

bool lo_create_schema_if_not_exists(const LogicalOperator &op) {
	return create_schema_info(op).on_conflict == duckdb::OnCreateConflict::IGNORE_ON_CONFLICT;
}

bool lo_create_schema_or_replace(const LogicalOperator &op) {
	return create_schema_info(op).on_conflict == duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
}

// ---- Drop ----

static duckdb::DropInfo &drop_info(const LogicalOperator &op) {
	return *as<duckdb::LogicalDrop>(op).info;
}

bool lo_drop_is_table(const LogicalOperator &op) {
	return drop_info(op).type == duckdb::CatalogType::TABLE_ENTRY;
}

rust::String lo_drop_entry_kind(const LogicalOperator &op) {
	return rust::String::lossy(duckdb::CatalogTypeToString(drop_info(op).type));
}

rust::String lo_drop_name(const LogicalOperator &op) {
	return rust::String::lossy(drop_info(op).GetQualifiedName().Name().GetIdentifierName());
}

rust::String lo_drop_schema(const LogicalOperator &op) {
	// The binder fills `schema` with the resolved entry's parent schema; for an
	// `IF EXISTS` drop of a missing entry it stays as written, possibly empty.
	return rust::String::lossy(drop_info(op).GetQualifiedName().Schema().GetIdentifierName());
}

rust::String lo_drop_datastore(const LogicalOperator &op) {
	// DuckDB stores the resolved datastore/database in its native `catalog`
	// field. It is empty when the statement is unqualified and nothing resolved.
	return rust::String::lossy(drop_info(op).GetQualifiedName().Catalog().GetIdentifierName());
}

bool lo_drop_if_exists(const LogicalOperator &op) {
	return drop_info(op).if_not_found == duckdb::OnEntryNotFound::RETURN_NULL;
}

bool lo_drop_cascade(const LogicalOperator &op) {
	return drop_info(op).cascade;
}

// ---- Explain ----

bool lo_explain_is_analyze(const LogicalOperator &op) {
	return as<duckdb::LogicalExplain>(op).explain_type == duckdb::ExplainType::EXPLAIN_ANALYZE;
}

size_t lo_create_column_count(const LogicalOperator &op) {
	return create_table_info(op).columns.LogicalColumnCount();
}

rust::String lo_create_column_name(const LogicalOperator &op, size_t index) {
	auto &col = create_table_info(op).columns.GetColumn(duckdb::LogicalIndex(index));
	return rust::String::lossy(col.GetName().GetIdentifierName());
}

BridgeLogicalType lo_create_column_type(const LogicalOperator &op, size_t index) {
	auto &col = create_table_info(op).columns.GetColumn(duckdb::LogicalIndex(index));
	return bridge_logical_type(col.Type());
}

bool lo_create_column_has_default(const LogicalOperator &op, size_t index) {
	return create_table_info(op).columns.GetColumn(duckdb::LogicalIndex(index)).HasDefaultValue();
}

bool lo_create_column_is_generated(const LogicalOperator &op, size_t index) {
	return create_table_info(op).columns.GetColumn(duckdb::LogicalIndex(index)).Generated();
}

static string create_table_option_to_string(duckdb::ParsedExpression &expr) {
	if (expr.GetExpressionClass() == duckdb::ExpressionClass::CONSTANT) {
		auto &literal = expr.Cast<duckdb::ConstantExpression>().GetLiteral();
		if (literal.IsNull()) {
			return "true";
		}
		return literal.ToValue().ToString();
	}
	return expr.ToString();
}

size_t lo_create_option_count(const LogicalOperator &op) {
	return create_table_info(op).options.size();
}

// CreateTableInfo::options is an unordered map; index into it deterministically
// by iteration order so key and value accessors agree within one plan.
static std::pair<const string &, duckdb::ParsedExpression &> create_option_at(const LogicalOperator &op,
                                                                              size_t index) {
	auto &options = create_table_info(op).options;
	auto it = options.begin();
	std::advance(it, index);
	return {it->first, *it->second};
}

rust::String lo_create_option_key(const LogicalOperator &op, size_t index) {
	return rust::String::lossy(create_option_at(op, index).first);
}

rust::String lo_create_option_value(const LogicalOperator &op, size_t index) {
	return rust::String::lossy(create_table_option_to_string(create_option_at(op, index).second));
}

// An argument of a `PARTITIONED BY` transform as a partition term spells it:
// a column by its name, a number by its digits. Any other expression is
// rendered as DuckDB writes it, for the datastore to refuse by name.
static string partition_key_argument_to_term(duckdb::ParsedExpression &expr) {
	if (expr.GetExpressionClass() == duckdb::ExpressionClass::COLUMN_REF) {
		return expr.Cast<duckdb::ColumnRefExpression>().GetColumnName().GetIdentifierName();
	}
	if (expr.GetExpressionClass() == duckdb::ExpressionClass::CONSTANT) {
		auto &literal = expr.Cast<duckdb::ConstantExpression>().GetLiteral();
		if (literal.IsNumeric()) {
			return literal.ToValue().ToString();
		}
	}
	return expr.ToString();
}

// A `PARTITIONED BY` key as the partition term a datastore reads: a column by
// its name, and a transform by its name over its arguments (`day(ts)`,
// `bucket(16, id)`). DuckDB's own rendering of a call quotes a name that is a
// keyword, as `day` and `year` are, which a term does not. Any other
// expression is rendered as DuckDB writes it, for the datastore to refuse by
// name.
static string partition_key_to_term(duckdb::ParsedExpression &expr) {
	if (expr.GetExpressionClass() == duckdb::ExpressionClass::COLUMN_REF) {
		return expr.Cast<duckdb::ColumnRefExpression>().GetColumnName().GetIdentifierName();
	}
	if (expr.GetExpressionClass() == duckdb::ExpressionClass::FUNCTION) {
		auto &function = expr.Cast<duckdb::FunctionExpression>();
		if (!function.IsOperator() && function.GetQualifiedName().Schema().empty()) {
			duckdb::vector<string> arguments;
			for (auto &argument : function.GetArguments()) {
				arguments.push_back(
				    partition_key_argument_to_term(const_cast<duckdb::ParsedExpression &>(argument.GetExpression())));
			}
			return function.FunctionName().GetIdentifierName() + "(" + duckdb::StringUtil::Join(arguments, ", ") +
			       ")";
		}
	}
	return expr.ToString();
}

size_t lo_create_partition_key_count(const LogicalOperator &op) {
	return create_table_info(op).partition_keys.size();
}

rust::String lo_create_partition_key(const LogicalOperator &op, size_t index) {
	return rust::String::lossy(partition_key_to_term(*create_table_info(op).partition_keys[index]));
}

size_t lo_create_sort_key_count(const LogicalOperator &op) {
	return create_table_info(op).sort_keys.size();
}

// The name of the column the `SORTED BY` key at `index` is. A table is sorted
// by columns alone, so any other expression is refused, named as DuckDB
// writes it.
rust::String lo_create_sort_key(const LogicalOperator &op, size_t index) {
	auto &key = *create_table_info(op).sort_keys[index];
	if (key.GetExpressionClass() != duckdb::ExpressionClass::COLUMN_REF) {
		throw duckdb::NotImplementedException(
		    "SORTED BY key `" + key.ToString() +
		    "` is not a column; a table is sorted by columns, each ascending with NULLs first");
	}
	return rust::String::lossy(key.Cast<duckdb::ColumnRefExpression>().GetColumnName().GetIdentifierName());
}

bool lo_create_if_not_exists(const LogicalOperator &op) {
	return create_table_info(op).on_conflict == duckdb::OnCreateConflict::IGNORE_ON_CONFLICT;
}

bool lo_create_or_replace(const LogicalOperator &op) {
	return create_table_info(op).on_conflict == duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
}

bool lo_create_temporary(const LogicalOperator &op) {
	return create_table_info(op).temporary;
}

bool lo_create_has_query(const LogicalOperator &op) {
	return as<duckdb::LogicalCreateTable>(op).info->query != nullptr;
}

size_t lo_create_constraint_count(const LogicalOperator &op) {
	return create_table_info(op).constraints.size();
}

rust::String lo_create_constraint(const LogicalOperator &op, size_t index) {
	return rust::String::lossy(create_table_info(op).constraints[index]->ToString());
}

// ---- Set / Reset ----

rust::String lo_set_name(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalSet>(op).name.GetIdentifierName());
}

rust::String lo_set_value(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalSet>(op).value.ToString());
}

rust::String lo_reset_name(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalReset>(op).name.GetIdentifierName());
}

// ---- Transaction ----

uint8_t lo_transaction_type(const LogicalOperator &op) {
	return static_cast<uint8_t>(as<duckdb::LogicalTransaction>(op).info->type);
}

// ---- Vacuum ----

void lo_vacuum_validate(const LogicalOperator &op) {
	const auto &info = *as<duckdb::LogicalVacuum>(op).info;
	if (!info.options.vacuum || info.options.analyze || info.has_table) {
		throw duckdb::NotImplementedException("Only VACUUM without a table or ANALYZE is supported");
	}
}

// ---- Compact ----

rust::String lo_compact_datastore(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalCompact>(op).table.Catalog().GetIdentifierName());
}

rust::String lo_compact_schema(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalCompact>(op).table.Schema().GetIdentifierName());
}

rust::String lo_compact_table(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalCompact>(op).table.Name().GetIdentifierName());
}

bool lo_compact_final(const LogicalOperator &op) {
	return as<duckdb::LogicalCompact>(op).final_sweep;
}

// ---- CreateUser ----

rust::String lo_create_user_name(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalCreateUser>(op).user);
}

bool lo_create_user_has_password(const LogicalOperator &op) {
	return as<duckdb::LogicalCreateUser>(op).has_password;
}

// Not lossy: replacing invalid bytes would store a different password than
// the one the user typed. The strict conversion throws on invalid UTF-8,
// which surfaces as an error on the Rust side.
rust::String lo_create_user_password(const LogicalOperator &op) {
	return rust::String(as<duckdb::LogicalCreateUser>(op).password);
}

// ---- CopyFromStdin ----

rust::Box<OptionalTableWrapper> lo_copy_stdin_take_table(const LogicalOperator &op) {
	auto &copy = as<duckdb::LogicalCopyFromStdin>(op);
	auto &pivot_entry = copy.table.Cast<PivotTableCatalogEntry>();
	return std::move(pivot_entry.table);
}

size_t lo_copy_stdin_column_count(const LogicalOperator &op) {
	return as<duckdb::LogicalCopyFromStdin>(op).column_indexes.size();
}

size_t lo_copy_stdin_column_index(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalCopyFromStdin>(op).column_indexes[index];
}

rust::String lo_copy_stdin_format(const LogicalOperator &op) {
	return rust::String::lossy(as<duckdb::LogicalCopyFromStdin>(op).format);
}

size_t lo_copy_stdin_option_count(const LogicalOperator &op) {
	return as<duckdb::LogicalCopyFromStdin>(op).options.size();
}

rust::String lo_copy_stdin_option_name(const LogicalOperator &op, size_t index) {
	return rust::String::lossy(as<duckdb::LogicalCopyFromStdin>(op).options[index].first);
}

size_t lo_copy_stdin_option_value_count(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalCopyFromStdin>(op).options[index].second.size();
}

rust::String lo_copy_stdin_option_value(const LogicalOperator &op, size_t index, size_t value_index) {
	return rust::String::lossy(as<duckdb::LogicalCopyFromStdin>(op).options[index].second[value_index].ToString());
}

// ---- CTE ----

// The index a materialized CTE publishes its rows under, which every reference
// to it carries (see `lo_cte_ref_index`).
size_t lo_cte_table_index(const LogicalOperator &op) {
	return as<duckdb::LogicalMaterializedCTE>(op).table_index.index;
}

// The CTE a reference reads, as the index that CTE was published under.
size_t lo_cte_ref_index(const LogicalOperator &op) {
	return as<duckdb::LogicalCTERef>(op).cte_index.index;
}

// ---- ColumnDataGet (CHUNK_GET): a scan of an in-memory constant chunk ----

size_t lo_chunk_get_row_count(const LogicalOperator &op) {
	return as<duckdb::LogicalColumnDataGet>(op).collection->Count();
}

size_t lo_chunk_get_column_count(const LogicalOperator &op) {
	return as<duckdb::LogicalColumnDataGet>(op).chunk_types.size();
}

// One cell of the collection, owned because the row view hands values out by
// value. Materializing the row view per call is fine: these chunks are small
// by construction (an IN list's constants).
std::unique_ptr<Value> lo_chunk_get_value(const LogicalOperator &op, size_t column, size_t row) {
	duckdb::ColumnDataRowCollection rows(*as<duckdb::LogicalColumnDataGet>(op).collection);
	return std::make_unique<duckdb::Value>(rows.GetValue(column, row));
}

// ---- ComparisonJoin: general accessors ----

uint8_t lo_join_type(const LogicalOperator &op) {
	return static_cast<uint8_t>(as<duckdb::LogicalComparisonJoin>(op).join_type);
}

size_t lo_join_condition_count(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).conditions.size();
}

bool lo_join_condition_is_comparison(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).conditions[index].IsComparison();
}

const Expression &lo_join_condition_expression(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).conditions[index].GetJoinExpression();
}

const Expression &lo_join_condition_left(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).conditions[index].GetLHS();
}

const Expression &lo_join_condition_right(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).conditions[index].GetRHS();
}

uint8_t lo_join_condition_comparison(const LogicalOperator &op, size_t index) {
	return static_cast<uint8_t>(as<duckdb::LogicalComparisonJoin>(op).conditions[index].GetComparisonType());
}

// The join's projection maps: which of each child's output columns survive in
// the join's output (empty = all of them). Filled by DuckDB's column-lifetime
// pass, e.g. to drop a build-side key only referenced by the join condition.
size_t lo_join_left_projection_map_count(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).left_projection_map.size();
}

size_t lo_join_left_projection_map_index(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).left_projection_map[index];
}

size_t lo_join_right_projection_map_count(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).right_projection_map.size();
}

size_t lo_join_right_projection_map_index(const LogicalOperator &op, size_t index) {
	return as<duckdb::LogicalComparisonJoin>(op).right_projection_map[index];
}

// ---- ComparisonJoin: join filter pushdown ----

// DuckDB's join-filter-pushdown optimizer records on the join which probe-side
// scans can be narrowed by filters derived from the build side's key values.
// Each target is one probe scan, paired with its LogicalGet by the pointer
// identity of the shared DynamicTableFilterSet both hold; each target column
// names the get's column_ids index to filter and the join condition whose
// build-side values bound it. A column may reach the scan through casts or
// struct extracts, in which case the build-side values are not in the scan
// column's own domain.

static const duckdb::JoinFilterPushdownInfo *join_pushdown(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).filter_pushdown.get();
}

size_t lo_join_pushdown_target_count(const LogicalOperator &op) {
	auto *info = join_pushdown(op);
	return info ? info->probe_info.size() : 0;
}

size_t lo_join_pushdown_set_id(const LogicalOperator &op, size_t target) {
	return reinterpret_cast<uintptr_t>(join_pushdown(op)->probe_info[target].dynamic_filters.get());
}

size_t lo_join_pushdown_column_count(const LogicalOperator &op, size_t target) {
	return join_pushdown(op)->probe_info[target].columns.size();
}

bool lo_join_pushdown_compares_scan_column_directly(const LogicalOperator &op, size_t target, size_t index) {
	auto &column = join_pushdown(op)->probe_info[target].columns[index];
	return column.mode == duckdb::JoinFilterPushdownMode::RECONSTRUCT_EXPRESSION && column.input_expression &&
	       column.input_expression->GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF &&
	       column.input_expression->GetReturnType() == column.storage_type;
}

size_t lo_join_pushdown_probe_table(const LogicalOperator &op, size_t target, size_t index) {
	return join_pushdown(op)->probe_info[target].columns[index].probe_column_index.table_index.index;
}

size_t lo_join_pushdown_probe_column(const LogicalOperator &op, size_t target, size_t index) {
	return join_pushdown(op)->probe_info[target].columns[index].probe_column_index.column_index.GetIndex();
}

size_t lo_join_pushdown_condition_index(const LogicalOperator &op, size_t target, size_t index) {
	auto *info = join_pushdown(op);
	return info->join_condition.at(info->probe_info[target].columns[index].join_filter_idx);
}

// ---- DelimJoin / DelimGet ----

// A delim join is stored as a LogicalComparisonJoin whose operator type is
// LOGICAL_DELIM_JOIN, so the general join accessors above work on it too.
// These read the delim-specific fields.

// The expressions (over the de-duplicated side's output) whose distinct values
// every DELIM_GET under the other side scans.
size_t lo_delim_join_column_count(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).duplicate_eliminated_columns.size();
}

const Expression &lo_delim_join_column(const LogicalOperator &op, size_t index) {
	return *as<duckdb::LogicalComparisonJoin>(op).duplicate_eliminated_columns[index];
}

// False: the LHS is de-duplicated and the DELIM_GETs sit under the RHS.
// True: the join was flipped and the roles reverse.
bool lo_delim_join_is_flipped(const LogicalOperator &op) {
	return as<duckdb::LogicalComparisonJoin>(op).delim_flipped;
}

size_t lo_delim_get_column_count(const LogicalOperator &op) {
	return as<duckdb::LogicalDelimGet>(op).chunk_types.size();
}

BridgeLogicalType lo_delim_get_column_type(const LogicalOperator &op, size_t index) {
	return bridge_logical_type(as<duckdb::LogicalDelimGet>(op).chunk_types[index]);
}

// ---- ExpressionList ----

size_t expr_list_count(const ExpressionList &list) {
	return list.exprs.size();
}

const Expression &expr_list_get(const ExpressionList &list, size_t index) {
	return *list.exprs[index];
}

// ---- Expression: shared ----

uint8_t expr_type(const Expression &expr) {
	return static_cast<uint8_t>(expr.GetExpressionType());
}

const LogicalType &expr_return_type(const Expression &expr) {
	return expr.GetReturnType();
}

bool expr_has_alias(const Expression &expr) {
	return !expr.GetAlias().empty();
}

rust::String expr_alias(const Expression &expr) {
	return rust::String::lossy(expr.GetAlias().GetIdentifierName());
}

const Value &expr_constant(const Expression &expr) {
	return as_expr<duckdb::BoundConstantExpression>(expr).GetValue();
}

// Typed accessors for a DuckDB `Value`, shared by query constants and
// table-function arguments. The Rust side reads `value_type` and `value_is_null`
// first, then calls the matching accessor; `GetValue<T>` returns the stored
// value untouched when the requested type matches the value's own.
//
// A NULL value still carries the type the binder resolved for it (the target
// column's type for an INSERT), and none of the typed accessors below may be
// called on one: they either throw or, for `value_string`, hand back the text
// "NULL".
const LogicalType &value_type(const Value &v) {
	return v.type();
}
bool value_is_null(const Value &v) {
	return v.IsNull();
}
bool value_bool(const Value &v) {
	return v.GetValue<bool>();
}
int8_t value_i8(const Value &v) {
	return v.GetValue<int8_t>();
}
int16_t value_i16(const Value &v) {
	return v.GetValue<int16_t>();
}
int32_t value_i32(const Value &v) {
	return v.GetValue<int32_t>();
}
int64_t value_i64(const Value &v) {
	return v.GetValue<int64_t>();
}
uint8_t value_u8(const Value &v) {
	return v.GetValue<uint8_t>();
}
uint16_t value_u16(const Value &v) {
	return v.GetValue<uint16_t>();
}
uint32_t value_u32(const Value &v) {
	return v.GetValue<uint32_t>();
}
uint64_t value_u64(const Value &v) {
	return v.GetValue<uint64_t>();
}
float value_f32(const Value &v) {
	return v.GetValue<float>();
}
double value_f64(const Value &v) {
	return v.GetValue<double>();
}
rust::String value_string(const Value &v) {
	return rust::String::lossy(v.GetValue<std::string>());
}
// A DECIMAL Value stores its unscaled integer in the physical width its
// precision requires; widen the raw (unrescaled) integer to 128 bits.
BridgeDecimalValue value_decimal(const Value &v) {
	uint32_t width, scale;
	v.type().GetDecimalProperties(width, scale);
	duckdb::hugeint_t raw;
	switch (v.type().InternalType()) {
	case duckdb::PhysicalType::INT16:
		raw = duckdb::hugeint_t(v.GetValueUnsafe<int16_t>());
		break;
	case duckdb::PhysicalType::INT32:
		raw = duckdb::hugeint_t(v.GetValueUnsafe<int32_t>());
		break;
	case duckdb::PhysicalType::INT64:
		raw = duckdb::hugeint_t(v.GetValueUnsafe<int64_t>());
		break;
	case duckdb::PhysicalType::INT128:
		raw = v.GetValueUnsafe<duckdb::hugeint_t>();
		break;
	default:
		throw duckdb::InternalException("DECIMAL value with unexpected physical type");
	}
	BridgeDecimalValue out;
	out.hi = raw.upper;
	out.lo = raw.lower;
	out.width = width;
	out.scale = scale;
	return out;
}
BridgeHugeint value_hugeint(const Value &v) {
	auto raw = v.GetValueUnsafe<duckdb::hugeint_t>();
	BridgeHugeint out;
	out.hi = raw.upper;
	out.lo = raw.lower;
	return out;
}
// DATE is days since the Unix epoch; TIMESTAMP is microseconds since the epoch.
int32_t value_date(const Value &v) {
	return v.GetValue<duckdb::date_t>().days;
}
int64_t value_timestamp(const Value &v) {
	return v.GetValue<duckdb::timestamp_t>().value;
}
// TIMESTAMP WITH TIME ZONE holds the same microsecond count, taken as UTC.
int64_t value_timestamp_tz(const Value &v) {
	return v.GetValue<duckdb::timestamp_tz_t>().value;
}
// INTERVAL keeps its three independent components (months are calendar-variable,
// so they stay separate from the fixed day/microsecond parts).
int32_t value_interval_months(const Value &v) {
	return v.GetValue<duckdb::interval_t>().months;
}
int32_t value_interval_days(const Value &v) {
	return v.GetValue<duckdb::interval_t>().days;
}
int64_t value_interval_micros(const Value &v) {
	return v.GetValue<duckdb::interval_t>().micros;
}

// The elements of a non-NULL LIST value. The type is checked here because
// DuckDB's own accessor only asserts it in debug builds.
static const duckdb::vector<Value> &list_elements(const Value &v) {
	if (v.type().id() != duckdb::LogicalTypeId::LIST) {
		throw duckdb::InternalException("expected a LIST value, got %s", v.type().ToString());
	}
	return duckdb::ListValue::GetChildren(v);
}

size_t value_list_element_count(const Value &v) {
	return list_elements(v).size();
}

const Value &value_list_element(const Value &v, size_t index) {
	return list_elements(v)[index];
}

// One field of a non-NULL STRUCT value, in the order of its type's fields.
const Value &value_struct_field(const Value &v, size_t index) {
	if (!is_struct_or_tuple(v.type())) {
		throw duckdb::InternalException("expected a STRUCT value, got %s", v.type().ToString());
	}
	return duckdb::StructValue::GetChildren(v)[index];
}

// Constructors for a DuckDB `Value`, the inverse of the typed accessors above:
// each builds a non-NULL value of exactly the named type.
std::unique_ptr<Value> build_boolean_value(bool value) {
	return std::make_unique<Value>(Value::BOOLEAN(value));
}
std::unique_ptr<Value> build_int8_value(int8_t value) {
	return std::make_unique<Value>(Value::TINYINT(value));
}
std::unique_ptr<Value> build_int16_value(int16_t value) {
	return std::make_unique<Value>(Value::SMALLINT(value));
}
std::unique_ptr<Value> build_int32_value(int32_t value) {
	return std::make_unique<Value>(Value::INTEGER(value));
}
std::unique_ptr<Value> build_int64_value(int64_t value) {
	return std::make_unique<Value>(Value::BIGINT(value));
}
std::unique_ptr<Value> build_uint8_value(uint8_t value) {
	return std::make_unique<Value>(Value::UTINYINT(value));
}
std::unique_ptr<Value> build_uint16_value(uint16_t value) {
	return std::make_unique<Value>(Value::USMALLINT(value));
}
std::unique_ptr<Value> build_uint32_value(uint32_t value) {
	return std::make_unique<Value>(Value::UINTEGER(value));
}
std::unique_ptr<Value> build_uint64_value(uint64_t value) {
	return std::make_unique<Value>(Value::UBIGINT(value));
}
std::unique_ptr<Value> build_int128_value(int64_t upper, uint64_t lower) {
	return std::make_unique<Value>(Value::HUGEINT(duckdb::hugeint_t(upper, lower)));
}
std::unique_ptr<Value> build_float32_value(float value) {
	return std::make_unique<Value>(Value::FLOAT(value));
}
std::unique_ptr<Value> build_float64_value(double value) {
	return std::make_unique<Value>(Value::DOUBLE(value));
}
// A DECIMAL stores its unscaled integer in the physical width its precision
// requires, so only a wide decimal takes the 128-bit value as is.
std::unique_ptr<Value> build_decimal_value(int64_t upper, uint64_t lower, uint8_t width, uint8_t scale) {
	duckdb::hugeint_t unscaled(upper, lower);
	if (width > duckdb::Decimal::MAX_WIDTH_INT64) {
		return std::make_unique<Value>(Value::DECIMAL(unscaled, width, scale));
	}
	// Throws when the value does not fit the narrower storage.
	return std::make_unique<Value>(Value::DECIMAL(duckdb::Hugeint::Cast<int64_t>(unscaled), width, scale));
}
std::unique_ptr<Value> build_varchar_value(rust::Str value) {
	return std::make_unique<Value>(Value(std::string(value.data(), value.size())));
}
// A variant is built from its document text the way a cast in SQL builds one.
std::unique_ptr<Value> build_variant_value(rust::Str text) {
	return std::make_unique<Value>(
	    Value(std::string(text.data(), text.size())).DefaultCastAs(duckdb::LogicalType::VARIANT()));
}
std::unique_ptr<Value> build_date_value(int32_t days) {
	return std::make_unique<Value>(Value::DATE(duckdb::date_t(days)));
}
std::unique_ptr<Value> build_timestamp_value(int64_t micros) {
	return std::make_unique<Value>(Value::TIMESTAMP(duckdb::timestamp_t(micros)));
}
std::unique_ptr<Value> build_timestamp_tz_value(int64_t micros) {
	return std::make_unique<Value>(Value::TIMESTAMPTZ(duckdb::timestamp_tz_t(micros)));
}
std::unique_ptr<Value> build_interval_value(int32_t months, int32_t days, int64_t micros) {
	return std::make_unique<Value>(Value::INTERVAL(months, days, micros));
}
// The DuckDB type a flat FFI type struct describes.
// DECIMAL and VARIANT need internal type structure (even for nulls), so both are built
// through their factories.
static duckdb::LogicalType build_logical_type(const BridgeLogicalType &logical_type) {
	auto id = static_cast<duckdb::LogicalTypeId>(logical_type.id);
	if (id == duckdb::LogicalTypeId::DECIMAL) {
		return duckdb::LogicalType::DECIMAL(logical_type.decimal_width, logical_type.decimal_scale);
	}
	if (id == duckdb::LogicalTypeId::VARIANT) {
		return duckdb::LogicalType::VARIANT();
	}
	return duckdb::LogicalType(id);
}

// A Value built from a type alone is a NULL of that type.
std::unique_ptr<Value> build_null_value(BridgeLogicalType logical_type) {
	return std::make_unique<Value>(Value(build_logical_type(logical_type)));
}

// A list of `element_type` holding `elements`. DuckDB casts each element to
// that type, and throws for one that cannot be converted.
std::unique_ptr<Value> build_list_value(BridgeLogicalType element_type, std::unique_ptr<ValueList> elements) {
	return std::make_unique<Value>(
	    Value::LIST(build_logical_type(element_type), std::move(elements->values)));
}

// A NULL of type LIST(element_type).
std::unique_ptr<Value> build_null_list_value(BridgeLogicalType element_type) {
	return std::make_unique<Value>(Value(duckdb::LogicalType::LIST(build_logical_type(element_type))));
}

size_t expr_ref_index(const Expression &expr) {
	return as_expr<duckdb::BoundReferenceExpression>(expr).Index();
}

size_t expr_columnref_index(const Expression &expr) {
	return as_expr<duckdb::BoundColumnRefExpression>(expr).Binding().column_index.GetIndex();
}

const Expression &expr_comparison_left(const Expression &expr) {
	return duckdb::BoundComparisonExpression::Left(as_expr<duckdb::BoundFunctionExpression>(expr));
}

const Expression &expr_comparison_right(const Expression &expr) {
	return duckdb::BoundComparisonExpression::Right(as_expr<duckdb::BoundFunctionExpression>(expr));
}

const Expression &expr_between_input(const Expression &expr) {
	return duckdb::BoundBetweenExpression::Input(as_expr<duckdb::BoundFunctionExpression>(expr));
}

const Expression &expr_between_lower(const Expression &expr) {
	return duckdb::BoundBetweenExpression::LowerBound(as_expr<duckdb::BoundFunctionExpression>(expr));
}

const Expression &expr_between_upper(const Expression &expr) {
	return duckdb::BoundBetweenExpression::UpperBound(as_expr<duckdb::BoundFunctionExpression>(expr));
}

bool expr_between_lower_inclusive(const Expression &expr) {
	return duckdb::BoundBetweenExpression::LowerInclusive(as_expr<duckdb::BoundFunctionExpression>(expr));
}

bool expr_between_upper_inclusive(const Expression &expr) {
	return duckdb::BoundBetweenExpression::UpperInclusive(as_expr<duckdb::BoundFunctionExpression>(expr));
}

bool expr_equals(const Expression &left, const Expression &right) {
	return left.Equals(right);
}

rust::String expr_aggregate_name(const Expression &expr) {
	return rust::String::lossy(
	    as_expr<duckdb::BoundAggregateExpression>(expr).Function().GetName().GetIdentifierName());
}

bool expr_aggregate_distinct(const Expression &expr) {
	return as_expr<duckdb::BoundAggregateExpression>(expr).IsDistinct();
}

size_t expr_aggregate_child_count(const Expression &expr) {
	return as_expr<duckdb::BoundAggregateExpression>(expr).GetChildren().size();
}

const Expression &expr_aggregate_child(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundAggregateExpression>(expr).GetChildren()[index];
}

// Whether the aggregate call carries a `FILTER (WHERE …)` clause.
bool expr_aggregate_has_filter(const Expression &expr) {
	return as_expr<duckdb::BoundAggregateExpression>(expr).GetFilter() != nullptr;
}

rust::String expr_function_name(const Expression &expr) {
	return rust::String::lossy(
	    as_expr<duckdb::BoundFunctionExpression>(expr).Function().GetName().GetIdentifierName());
}

size_t expr_function_child_count(const Expression &expr) {
	return as_expr<duckdb::BoundFunctionExpression>(expr).GetChildren().size();
}

const Expression &expr_function_child(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundFunctionExpression>(expr).GetChildren()[index];
}

// The operands of an operator or conjunction. DuckDB builds one either as its
// own expression class or as a call to the function that implements it, and
// both carry the operands in the same order.
static const duckdb::vector<duckdb::unique_ptr<Expression>> &operand_expressions(const Expression &expr) {
	switch (expr.GetExpressionClass()) {
	case duckdb::ExpressionClass::BOUND_OPERATOR:
		return as_expr<duckdb::BoundOperatorExpression>(expr).GetChildren();
	case duckdb::ExpressionClass::BOUND_CONJUNCTION:
		return as_expr<duckdb::BoundConjunctionExpression>(expr).GetChildren();
	case duckdb::ExpressionClass::BOUND_FUNCTION:
		return as_expr<duckdb::BoundFunctionExpression>(expr).GetChildren();
	default:
		throw duckdb::InternalException("expected an operator, conjunction or function, got %s", expr.ToString());
	}
}

size_t expr_operator_child_count(const Expression &expr) {
	return operand_expressions(expr).size();
}

const Expression &expr_operator_child(const Expression &expr, size_t index) {
	return *operand_expressions(expr)[index];
}

size_t expr_conjunction_child_count(const Expression &expr) {
	return operand_expressions(expr).size();
}

const Expression &expr_conjunction_child(const Expression &expr, size_t index) {
	return *operand_expressions(expr)[index];
}

size_t expr_case_check_count(const Expression &expr) {
	return as_expr<duckdb::BoundCaseExpression>(expr).CaseChecks().size();
}

const Expression &expr_case_when(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundCaseExpression>(expr).CaseChecks()[index].when_expr;
}

const Expression &expr_case_then(const Expression &expr, size_t index) {
	return *as_expr<duckdb::BoundCaseExpression>(expr).CaseChecks()[index].then_expr;
}

const Expression &expr_case_else(const Expression &expr) {
	return as_expr<duckdb::BoundCaseExpression>(expr).Else();
}

const Expression &expr_cast_child(const Expression &expr) {
	return duckdb::BoundCastExpression::Child(as_expr<duckdb::BoundFunctionExpression>(expr));
}

bool expr_cast_is_try(const Expression &expr) {
	return duckdb::BoundCastExpression::IsTryCast(as_expr<duckdb::BoundFunctionExpression>(expr));
}

uint32_t convert_case(uint32_t codepoint, bool uppercase) {
	return uppercase ? duckdb::Utf8Proc::CodepointToUpper(codepoint) : duckdb::Utf8Proc::CodepointToLower(codepoint);
}
