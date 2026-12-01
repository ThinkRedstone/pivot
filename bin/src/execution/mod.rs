//! Transport-neutral SQL execution for Pivot.
//!
//! [`Executor`] owns the planner cache and coordinates one statement
//! transaction across planning, dataflow execution, cancellation, and commit
//! or rollback. Frontends pass the conversion each query batch goes through
//! before it leaves a dispatch worker. The PostgreSQL frontend turns them into wire rows,
//! while a local frontend can copy Arrow batches or turn cells into terminal
//! text.

mod copy;
mod dataflow;
mod planning;
mod types;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;

use dataflow::{
    StatementHandle, StatementKind, StatementResults, affected_rows,
    affected_rows_from_record_batch, collect_handle, execute_compact, result_columns,
};
use planner::operator::TransactionStatement;
use planning::{PlanCache, PlannerPool, plan_query};

pub use copy::CopyIngest;
pub use planner::{BoundLogicalType, ExtraTypeInfo, LogicalTypeId, ScalarValue};
pub use types::{
    Command, Error, ExecuteOptions, Execution, ExecutionStats, LIVE_STATS_INTERVAL_VARIABLE,
    Result, ResultColumn, STATS_VARIABLE, StatementDescription, StatementOutput, is_truthy,
};

/// Shared SQL execution state for every frontend of one Pivot instance.
#[derive(Clone)]
pub struct Executor {
    catalog: Arc<catalog::PivotCatalog>,
    dispatcher: dispatch::DataFlowDispatcher,
    plan_cache: Arc<PlanCache>,
    planner_pool: Arc<PlannerPool>,
}

impl Executor {
    pub fn new(
        catalog: Arc<catalog::PivotCatalog>,
        dispatcher: dispatch::DataFlowDispatcher,
    ) -> Result<Self> {
        Ok(Self {
            planner_pool: Arc::new(PlannerPool::new(catalog.clone())?),
            catalog,
            dispatcher,
            plan_cache: Arc::new(PlanCache::default()),
        })
    }

    /// Execute a statement and copy its Arrow batches out of dispatch memory.
    pub async fn execute(
        &self,
        sql: String,
        options: ExecuteOptions,
    ) -> Result<Execution<RecordBatch>> {
        self.execute_with_output(sql, Vec::new(), options, dispatch::copy_out)
            .await
    }

    /// Execute a statement whose `$1..$n` placeholders take `parameters`, in
    /// placeholder order, converting each result batch with `convert`.
    ///
    /// `convert` runs on each dispatch worker before the result leaves
    /// dispatch memory; an `Err` fails the statement.
    pub async fn execute_with_output<T, F>(
        &self,
        sql: String,
        parameters: Vec<ScalarValue>,
        options: ExecuteOptions,
        convert: F,
    ) -> Result<Execution<T>>
    where
        T: Send + 'static,
        F: dispatch::OutputConvert<T>,
    {
        let transaction = self.catalog.begin_transaction();
        let result = self
            .execute_in_transaction(sql, parameters, options, transaction.clone(), convert)
            .await;
        match result {
            // A COPY FROM STDIN hands the transaction to whoever drives the
            // ingest instead of resolving it here.
            Ok(execution) if matches!(execution.output, StatementOutput::CopyFromStdin(_)) => {
                Ok(execution)
            }
            Ok(mut execution) => {
                let deleted_rows = transaction.commit().await?;
                // Which rows a DELETE removes is settled by its commit.
                if let StatementOutput::Command(Command::Delete { rows }) = &mut execution.output {
                    *rows = deleted_rows;
                }
                Ok(execution)
            }
            Err(error) => {
                // A rollback removes what the statement already uploaded:
                // blocking store I/O, kept off the runtime.
                if let Err(panic) =
                    tokio::task::spawn_blocking(move || transaction.rollback()).await
                {
                    tracing::error!(%panic, "rollback thread panicked");
                }
                Err(error)
            }
        }
    }

    /// Describe a statement without planning it: the type of each of its
    /// `$1..$n` placeholders and the columns it returns.
    ///
    /// `hints` types some placeholders up front by position; the rest take
    /// the type their context gives them, or VARCHAR where none does. The
    /// statement is bound with the hinted types, so a hint no function accepts
    /// (e.g. `lower($1)` with a DATE) is an error; a comparison accepts any
    /// hint, casting it when the statement runs. Runs in its own transaction,
    /// rolled back before returning.
    pub async fn describe(
        &self,
        sql: &str,
        hints: Vec<Option<BoundLogicalType>>,
    ) -> Result<StatementDescription> {
        let transaction = self.catalog.begin_transaction();
        let description =
            planning::describe_query(&self.planner_pool, transaction.clone(), sql, hints).await;
        transaction.rollback();
        let description = description?;
        let columns = description.columns.map(|columns| {
            columns
                .into_iter()
                .map(|column| ResultColumn {
                    name: column.name,
                    data_type: planner::types::physical_arrow_type(&column.col_type),
                })
                .collect()
        });
        Ok(StatementDescription {
            parameter_types: description.parameter_types,
            columns,
        })
    }

    async fn execute_in_transaction<T, F>(
        &self,
        sql: String,
        parameters: Vec<ScalarValue>,
        options: ExecuteOptions,
        transaction: Arc<dyn planner::catalog::CatalogTransaction>,
        convert: F,
    ) -> Result<Execution<T>>
    where
        T: Send + 'static,
        F: dispatch::OutputConvert<T>,
    {
        let started = Instant::now();
        let plan = plan_query(
            &self.planner_pool,
            transaction.clone(),
            self.plan_cache.as_ref(),
            &sql,
            parameters,
        )
        .await?;
        let plan_time = started.elapsed();

        if let Some(set) = plan.as_set_variable() {
            return Ok(Execution {
                output: StatementOutput::Set {
                    name: set.name.clone(),
                    value: set.value.clone(),
                },
                stats: ExecutionStats {
                    plan: plan_time,
                    ..ExecutionStats::default()
                },
            });
        }

        // BEGIN/COMMIT/ROLLBACK are answered without doing anything: every
        // statement commits individually, so there is no transaction to open
        // or resolve. PostgreSQL drivers that wrap statements in a transaction
        // by default get their expected tags, but no statement grouping: work
        // done between a BEGIN and a ROLLBACK is already committed and stays.
        if let Some(statement) = plan.as_transaction_stmt() {
            return Ok(Execution {
                output: StatementOutput::Command(match statement {
                    TransactionStatement::Begin => Command::Begin,
                    TransactionStatement::Commit => Command::Commit,
                    TransactionStatement::Rollback => Command::Rollback,
                }),
                stats: ExecutionStats {
                    plan: plan_time,
                    ..ExecutionStats::default()
                },
            });
        }

        if let Some(request) = plan.as_compact() {
            let started = Instant::now();
            execute_compact(&self.catalog, transaction.as_ref(), request).await?;
            return Ok(Execution {
                output: StatementOutput::Command(Command::Compact),
                stats: ExecutionStats {
                    plan: plan_time,
                    execute: started.elapsed(),
                    ..ExecutionStats::default()
                },
            });
        }

        if plan.is_vacuum() {
            let started = Instant::now();
            transaction
                .vacuum(self.catalog.default_datastore_name())
                .await?;
            return Ok(Execution {
                output: StatementOutput::Command(Command::Vacuum),
                stats: ExecutionStats {
                    plan: plan_time,
                    execute: started.elapsed(),
                    ..ExecutionStats::default()
                },
            });
        }

        // A COPY FROM STDIN never compiles through the plan: its rows arrive
        // later over the frontend's protocol. Launch its ingest dataflow here
        // and hand the running exchange back; the frontend feeds it and
        // resolves it (or drops it, which aborts).
        if let Some(statement) = plan.as_copy_from_stdin() {
            let ingest = self
                .launch_copy_ingest(statement.clone(), transaction)
                .await?;
            return Ok(Execution {
                output: StatementOutput::CopyFromStdin(Box::new(ingest)),
                stats: ExecutionStats {
                    plan: plan_time,
                    ..ExecutionStats::default()
                },
            });
        }

        if plan.is_explain_analyze() {
            return self
                .execute_explain_analyze(plan, plan_time, options, transaction, convert)
                .await;
        }

        let statement_kind = StatementKind::from_plan(&plan);
        let columns = result_columns(&plan)?;
        let dispatcher = self.dispatcher.clone();
        #[cfg(feature = "perf")]
        let dispatcher = dispatcher.with_profiling(options.profile);
        let dispatcher = match options.live_stats {
            Some(subscription) => {
                // The plan is described before it is compiled, so that every
                // message naming one of its nodes comes after.
                (subscription.sender)(dispatch::LiveStatsMessage::PlanDescription {
                    nodes: plan.describe_nodes(),
                });
                dispatcher.with_live_stats(subscription)
            }
            None => dispatcher,
        };
        let collect_stats = options.collect_stats;

        let started = Instant::now();
        let compile_transaction = transaction;
        let handle = tokio::task::spawn_blocking(move || -> Result<StatementHandle<T>> {
            let spec = plan.compile(&dispatcher, compile_transaction.as_ref())?;
            Ok(match (statement_kind, collect_stats) {
                (StatementKind::Insert, true) => {
                    let output = spec.map(|| affected_rows_from_record_batch);
                    StatementHandle::Insert(output.execute_with_stats())
                }
                (StatementKind::Insert, false) => {
                    let output = spec.map(|| affected_rows_from_record_batch);
                    StatementHandle::Insert(output.execute())
                }
                (_, true) => StatementHandle::Batches(spec.execute_with_stats(convert)),
                (_, false) => StatementHandle::Batches(spec.execute(convert)),
            })
        })
        .await
        .map_err(Error::PlannerPanic)??;
        let compile_time = started.elapsed();

        let (results, flow, execute_time) = collect_handle(handle).await?;
        let output = match (statement_kind, results) {
            (StatementKind::Query, StatementResults::Batches(batches)) => {
                StatementOutput::Rows { columns, batches }
            }
            (StatementKind::Insert, StatementResults::Insert(outputs)) => {
                StatementOutput::Command(Command::Insert {
                    rows: affected_rows(outputs)?,
                })
            }
            (StatementKind::Delete, StatementResults::Batches(_)) => {
                StatementOutput::Command(Command::Delete { rows: 0 })
            }
            (StatementKind::CreateTable, StatementResults::Batches(_)) => {
                StatementOutput::Command(Command::CreateTable)
            }
            (StatementKind::CreateSchema, StatementResults::Batches(_)) => {
                StatementOutput::Command(Command::CreateSchema)
            }
            (StatementKind::CreateUser, StatementResults::Batches(_)) => {
                StatementOutput::Command(Command::CreateUser)
            }
            (StatementKind::DropTable, StatementResults::Batches(_)) => {
                StatementOutput::Command(Command::DropTable)
            }
            _ => unreachable!("statement kind and worker output must agree"),
        };
        Ok(Execution {
            output,
            stats: ExecutionStats {
                plan: plan_time,
                compile: compile_time,
                execute: execute_time,
                flow,
            },
        })
    }

    /// Execute an `EXPLAIN ANALYZE`: run the statement it explains to its
    /// end, throwing its rows away, and return the statement's plan with
    /// what each node of it did as the result (see
    /// [`planner::Plan::render_explain_analyze`]).
    ///
    /// What each node did is read from the statement's live stats, which a
    /// subscription of this function's own adds up as they arrive, keeping
    /// no message. A subscription in `options` receives nothing about the
    /// statement. The returned stats are those of the explained statement.
    async fn execute_explain_analyze<T, F>(
        &self,
        plan: Arc<planner::Plan>,
        plan_time: Duration,
        options: ExecuteOptions,
        transaction: Arc<dyn planner::catalog::CatalogTransaction>,
        convert: F,
    ) -> Result<Execution<T>>
    where
        T: Send + 'static,
        F: dispatch::OutputConvert<T>,
    {
        let columns = result_columns(&plan)?;
        let live_stats = Arc::new(Mutex::new(planner::ExplainedStatementLiveStats::default()));
        let live_stats_of_workers = live_stats.clone();
        let dispatcher = self
            .dispatcher
            .clone()
            .with_live_stats(dispatch::LiveStatsSubscription {
                // Only each worker's last message is read, and a worker sends
                // that one whatever the interval is.
                interval: Duration::MAX,
                sender: Arc::new(move |message: dispatch::LiveStatsMessage| {
                    live_stats_of_workers
                        .lock()
                        .unwrap()
                        .record_message(message);
                }),
            });
        #[cfg(feature = "perf")]
        let dispatcher = dispatcher.with_profiling(options.profile);
        #[cfg(not(feature = "perf"))]
        let _ = options;

        let started = Instant::now();
        let explained_plan = plan.clone();
        let handle = tokio::task::spawn_blocking(move || -> Result<StatementHandle<()>> {
            let spec =
                explained_plan.compile_explained_statement(&dispatcher, transaction.as_ref())?;
            Ok(StatementHandle::Batches(
                spec.execute_with_stats(|_batch: &RecordBatch| Ok(())),
            ))
        })
        .await
        .map_err(Error::PlannerPanic)??;
        let compile_time = started.elapsed();
        // Every worker has sent its last message by the time this returns.
        let (_, flow, execute_time) = collect_handle(handle).await?;

        let rendered_plan = plan.render_explain_analyze(
            &live_stats.lock().unwrap(),
            plan_time,
            compile_time + execute_time,
        );
        let result_dispatcher = self.dispatcher.clone();
        let handle = tokio::task::spawn_blocking(move || -> Result<StatementHandle<T>> {
            let spec = plan.compile_explain_analyze_result(&result_dispatcher, rendered_plan)?;
            Ok(StatementHandle::Batches(spec.execute(convert)))
        })
        .await
        .map_err(Error::PlannerPanic)??;
        let (results, _, _) = collect_handle(handle).await?;
        let StatementResults::Batches(batches) = results else {
            unreachable!("the rendered plan is returned as rows");
        };
        Ok(Execution {
            output: StatementOutput::Rows { columns, batches },
            stats: ExecutionStats {
                plan: plan_time,
                compile: compile_time,
                execute: execute_time,
                flow,
            },
        })
    }
}
