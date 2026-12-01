//! Planner lifecycle and revision-aware plan caching.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use lru::LruCache;

use super::{Error, Result};

const PLAN_CACHE_QUERY_CAPACITY: usize = 128;

pub(super) struct PlanCache {
    inner: Mutex<LruCache<String, Arc<planner::Plan>>>,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new(PLAN_CACHE_QUERY_CAPACITY)
    }
}

impl PlanCache {
    fn new(query_capacity: usize) -> Self {
        Self {
            inner: Mutex::new(LruCache::new(
                NonZeroUsize::new(query_capacity).expect("plan cache capacity must be non-zero"),
            )),
        }
    }

    fn get(
        &self,
        query: &str,
        transaction: &dyn planner::catalog::CatalogTransaction,
    ) -> Result<Option<Arc<planner::Plan>>> {
        let Some(plan) = self.inner.lock().unwrap().get(query).cloned() else {
            return Ok(None);
        };
        if plan.has_matching_table_revisions(transaction)? {
            Ok(Some(plan))
        } else {
            let mut inner = self.inner.lock().unwrap();
            if inner
                .peek(query)
                .is_some_and(|current| Arc::ptr_eq(current, &plan))
            {
                let _ = inner.pop(query);
            }
            Ok(None)
        }
    }

    fn insert(&self, query: String, plan: Arc<planner::Plan>) {
        debug_assert!(plan.is_cacheable());
        self.inner.lock().unwrap().put(query, plan);
    }
}

/// Query planners shared by every statement, kept between statements because
/// creating a planner's DuckDB context costs milliseconds.
///
/// A statement takes an idle planner, or creates one when none is idle, and
/// puts it back when it is done planning. Statements plan on blocking-pool
/// threads, so there are never more planners than blocking threads.
pub(super) struct PlannerPool {
    catalog: Arc<catalog::PivotCatalog>,
    idle_planners: Mutex<Vec<planner::Planner>>,
}

/// Planners a new pool starts with, so the first few statements planned at
/// once do not pay for creating one.
const INITIAL_PLANNERS: usize = 4;

impl PlannerPool {
    pub(super) fn new(catalog: Arc<catalog::PivotCatalog>) -> Result<Self, planner::Error> {
        let planners = (0..INITIAL_PLANNERS)
            .map(|_| {
                planner::Planner::from_datastore_names(
                    catalog.datastore_names(),
                    catalog.default_datastore_name().to_string(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            catalog,
            idle_planners: Mutex::new(planners),
        })
    }

    /// Run `use_planner` with an idle planner, or a new one when none is idle,
    /// and put the planner back afterwards. A planner that panics while in use
    /// is dropped instead of being handed to the next statement.
    fn with_planner<T>(
        &self,
        use_planner: impl FnOnce(&mut planner::Planner) -> Result<T, planner::Error>,
    ) -> Result<T, planner::Error> {
        let idle_planner = self.idle_planners.lock().unwrap().pop();
        let mut planner = match idle_planner {
            Some(planner) => planner,
            None => planner::Planner::from_datastore_names(
                self.catalog.datastore_names(),
                self.catalog.default_datastore_name().to_string(),
            )?,
        };
        let result = use_planner(&mut planner);
        self.idle_planners.lock().unwrap().push(planner);
        result
    }

    fn plan(
        &self,
        query: &str,
        parameters: Vec<planner::ScalarValue>,
        transaction: Arc<dyn planner::catalog::CatalogTransaction>,
    ) -> Result<planner::Plan, planner::Error> {
        self.with_planner(|planner| planner.plan_with_parameters(query, parameters, transaction))
    }

    fn describe(
        &self,
        query: &str,
        hints: Vec<Option<planner::BoundLogicalType>>,
        transaction: Arc<dyn planner::catalog::CatalogTransaction>,
    ) -> Result<planner::StatementDescription, planner::Error> {
        self.with_planner(|planner| planner.describe(query, hints, transaction))
    }
}

/// Plan `query` with its `$1..$n` placeholders bound to `parameters`, reusing
/// a cached plan when the statement has none.
pub(super) async fn plan_query(
    planner_pool: &Arc<PlannerPool>,
    transaction: Arc<dyn planner::catalog::CatalogTransaction>,
    plan_cache: &PlanCache,
    query: &str,
    parameters: Vec<planner::ScalarValue>,
) -> Result<Arc<planner::Plan>> {
    // A plan holds its parameters' values as constants, so it only serves
    // those values.
    let cacheable_query = parameters.is_empty();
    if cacheable_query && let Some(plan) = plan_cache.get(query, transaction.as_ref())? {
        return Ok(plan);
    }

    let planner_pool = planner_pool.clone();
    let cache_key = query.to_string();
    let query = cache_key.clone();
    let plan = tokio::task::spawn_blocking(move || -> Result<Arc<planner::Plan>> {
        Ok(Arc::new(planner_pool.plan(
            &query,
            parameters,
            transaction,
        )?))
    })
    .await
    .map_err(Error::PlannerPanic)??;
    if cacheable_query && plan.is_cacheable() {
        plan_cache.insert(cache_key, plan.clone());
    }
    Ok(plan)
}

/// Bind `query` without planning it: the type of each of its `$1..$n`
/// placeholders, given `hints`, and the columns it returns.
pub(super) async fn describe_query(
    planner_pool: &Arc<PlannerPool>,
    transaction: Arc<dyn planner::catalog::CatalogTransaction>,
    query: &str,
    hints: Vec<Option<planner::BoundLogicalType>>,
) -> Result<planner::StatementDescription> {
    let planner_pool = planner_pool.clone();
    let query = query.to_string();
    let description =
        tokio::task::spawn_blocking(move || planner_pool.describe(&query, hints, transaction))
            .await
            .map_err(Error::PlannerPanic)??;
    Ok(description)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use async_trait::async_trait;
    use planner::DEFAULT_DATASTORE_NAME;
    use planner::catalog::{BoundTable, Column, TableReference, TableRevision};

    use super::PlanCache;

    #[derive(Clone, Debug)]
    struct RevisionTable {
        reference: TableReference,
        revision: TableRevision,
    }

    impl BoundTable for RevisionTable {
        fn table_reference(&self) -> TableReference {
            self.reference.clone()
        }

        fn table_revision(&self) -> TableRevision {
            self.revision.clone()
        }

        fn compile_scan(
            &self,
            _dispatcher: &dispatch::DataFlowDispatcher,
            _projection: dispatch::Projection,
            _dynamic_filters: Vec<planner::catalog::DynamicScanPredicate>,
            _emit_row_group_metadata: bool,
        ) -> planner::catalog::Result<dispatch::RecordBatchOperatorSpec> {
            unreachable!("cache tests do not compile plans")
        }

        fn columns(&self) -> Vec<Column> {
            Vec::new()
        }

        fn clone_box(&self) -> Box<dyn BoundTable> {
            Box::new(self.clone())
        }
    }

    #[derive(Debug)]
    struct RevisionTransaction {
        revisions: HashMap<TableReference, TableRevision>,
        fail_revision_lookup: bool,
    }

    #[async_trait]
    impl planner::catalog::CatalogTransaction for RevisionTransaction {
        fn does_schema_exist(
            &self,
            _datastore: &str,
            schema: &str,
        ) -> planner::catalog::Result<bool> {
            Ok(schema == planner::DEFAULT_SCHEMA_NAME)
        }

        fn bind_table(
            &self,
            _reference: &TableReference,
        ) -> planner::catalog::Result<Option<Box<dyn BoundTable>>> {
            Ok(None)
        }

        fn table_revision(
            &self,
            reference: &TableReference,
        ) -> planner::catalog::Result<Option<TableRevision>> {
            if self.fail_revision_lookup {
                return Err(planner::catalog::Error::Other(Box::new(
                    std::io::Error::other("revision lookup failed"),
                )));
            }
            Ok(self.revisions.get(reference).cloned())
        }
    }

    fn table() -> TableReference {
        TableReference {
            datastore: DEFAULT_DATASTORE_NAME.to_string(),
            schema: planner::DEFAULT_SCHEMA_NAME.to_string(),
            table: "events".to_string(),
        }
    }

    fn revision(identity: &str, version: u64) -> TableRevision {
        TableRevision {
            identity: identity.to_string(),
            version: version.to_string(),
        }
    }

    fn transaction(identity: &str, version: u64) -> RevisionTransaction {
        RevisionTransaction {
            revisions: HashMap::from([(table(), revision(identity, version))]),
            fail_revision_lookup: false,
        }
    }

    fn plan(identity: &str, version: u64) -> Arc<planner::Plan> {
        Arc::new(planner::Plan {
            root: planner::PlanNode {
                name: "input".to_string(),
                inputs: Vec::new(),
                operator: planner::Operator::Input(planner::operator::Input {
                    table: Box::new(RevisionTable {
                        reference: table(),
                        revision: revision(identity, version),
                    }),
                    columns: Vec::new(),
                    dynamic_filters: Vec::new(),
                    key_bitset_filters: Vec::new(),
                    duckdb_table_binding_index: None,
                    join_filter_info: None,
                    emit_row_group_metadata: false,
                }),
            },
            output_names: Vec::new(),
            requires_rebind: false,
        })
    }

    #[test]
    fn cache_hit_requires_the_same_identity_and_version() {
        let cache = PlanCache::new(2);
        let cached = plan("table-id", 7);
        cache.insert("SELECT * FROM events".to_string(), cached.clone());

        let hit = cache
            .get("SELECT * FROM events", &transaction("table-id", 7))
            .unwrap()
            .unwrap();
        let changed_version = cache
            .get("SELECT * FROM events", &transaction("table-id", 8))
            .unwrap();
        cache.insert("SELECT * FROM events".to_string(), cached.clone());
        let changed_identity = cache
            .get("SELECT * FROM events", &transaction("new-table-id", 7))
            .unwrap();

        assert!(Arc::ptr_eq(&hit, &cached));
        assert!(changed_version.is_none());
        assert!(changed_identity.is_none());
        assert!(cache.inner.lock().unwrap().is_empty());
    }

    #[test]
    fn inserting_a_new_revision_replaces_the_previous_plan() {
        let cache = PlanCache::new(2);
        cache.insert("SELECT * FROM events".to_string(), plan("table-id", 7));
        let current = plan("table-id", 8);

        cache.insert("SELECT * FROM events".to_string(), current.clone());
        let hit = cache
            .get("SELECT * FROM events", &transaction("table-id", 8))
            .unwrap()
            .unwrap();

        assert!(Arc::ptr_eq(&hit, &current));
        assert_eq!(cache.inner.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_revision_lookup_error_is_propagated() {
        let cache = PlanCache::new(2);
        cache.insert("SELECT * FROM events".to_string(), plan("table-id", 7));
        let transaction = RevisionTransaction {
            revisions: HashMap::new(),
            fail_revision_lookup: true,
        };

        let error = cache.get("SELECT * FROM events", &transaction).unwrap_err();

        assert!(matches!(
            error,
            crate::execution::Error::Plan(planner::Error::Catalog(_))
        ));
        assert_eq!(cache.inner.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_revision_from_another_schema_does_not_validate_a_cached_plan() {
        let analytics = TableReference {
            datastore: DEFAULT_DATASTORE_NAME.to_string(),
            schema: "analytics".to_string(),
            table: "events".to_string(),
        };
        let cached = Arc::new(planner::Plan {
            root: planner::PlanNode {
                name: "input".to_string(),
                inputs: Vec::new(),
                operator: planner::Operator::Input(planner::operator::Input {
                    table: Box::new(RevisionTable {
                        reference: analytics.clone(),
                        revision: revision("table-id", 7),
                    }),
                    columns: Vec::new(),
                    dynamic_filters: Vec::new(),
                    key_bitset_filters: Vec::new(),
                    duckdb_table_binding_index: None,
                    join_filter_info: None,
                    emit_row_group_metadata: false,
                }),
            },
            output_names: Vec::new(),
            requires_rebind: false,
        });
        let cache = PlanCache::new(2);
        cache.insert("SELECT * FROM analytics.events".to_string(), cached);
        let other_schema = RevisionTransaction {
            revisions: HashMap::from([(table(), revision("table-id", 7))]),
            fail_revision_lookup: false,
        };

        let hit = cache
            .get("SELECT * FROM analytics.events", &other_schema)
            .unwrap();

        assert!(hit.is_none());
    }

    #[test]
    fn inserting_over_capacity_evicts_the_least_recently_used_query() {
        let cache = PlanCache::new(2);
        let first = plan("first", 1);
        cache.insert("first query".to_string(), first.clone());
        cache.insert("second query".to_string(), plan("second", 1));
        cache
            .get("first query", &transaction("first", 1))
            .unwrap()
            .unwrap();

        let third = plan("third", 1);
        cache.insert("third query".to_string(), third.clone());

        assert!(
            cache
                .get("second query", &transaction("second", 1))
                .unwrap()
                .is_none()
        );
        assert!(Arc::ptr_eq(
            &cache
                .get("first query", &transaction("first", 1))
                .unwrap()
                .unwrap(),
            &first
        ));
        assert!(Arc::ptr_eq(
            &cache
                .get("third query", &transaction("third", 1))
                .unwrap()
                .unwrap(),
            &third
        ));
    }
}
