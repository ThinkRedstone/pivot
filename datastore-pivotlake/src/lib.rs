//! A concrete [`catalog::datastore::Datastore`] implementation backed by Parquet.
//!
//! The datastore stores tables in a `RwLock<HashMap>` keyed by name, so multiple
//! threads can resolve and create tables concurrently: many readers (lookups)
//! coexist with infrequent writers (`CREATE TABLE`, file registrations).
//! Backing the map is the database's [`ObjectStore`], opened on an explicit
//! local directory or remote `s3://` root.
//!
//! Durable state lives in two places, both in the store:
//!
//! - the `_pivot_manifest.json` manifest: which schemas exist, which tables
//!   exist in them (schema-qualified name and location), and the table
//!   format the database keeps them in;
//! - each table's own metadata in that format: its schema, partitioning,
//!   version, and active Parquet files. A Delta Lake table keeps a standard
//!   `_delta_log`, interpreted by Delta Kernel; an Iceberg table keeps
//!   numbered metadata files, manifest lists and manifests.
//!
//! The format is chosen once, when the first open of a location creates the
//! database's manifest (`iceberg` unless the opener names `delta`), and read
//! back from the manifest on every later open; a manifest written before the
//! field existed is a Delta database.
//! Everything below the `table_format` seam is one implementation per format;
//! everything above it is written once.
//!
//! Each table's in-memory [`table::CatalogTable`] pairs its definition with
//! one committed version of the table. The in-memory set is kept current by
//! **push, not pull**: a periodic [`refresh_from_store`](PivotlakeDatastore::refresh_from_store)
//! sweep (the server and the shell each run one on an interval) reloads every
//! table to its latest committed version,
//! a vacuum round reloads the table it is about to work on the same way,
//! and an in-process writer (INSERT, compaction)
//! [`publish_table`](PivotlakeDatastore::publish_table)s its committed copy
//! immediately. A query never looks for a newer version: it opens
//! a transaction ([`Datastore::begin_transaction`]) whose [`PivotlakeSnapshot`]
//! freezes the table set as of that moment, and every binding, scan, and late
//! materialize of that query reads the frozen versions. What a version
//! holds in memory is its format's. A Delta version holds every file with
//! its row groups' metadata, which a refresh fetched, so a query over it
//! reads no metadata from the store. An Iceberg version holds its manifest
//! list, and a query reads the manifests and footers it needs through the
//! table metadata cache, from the store when the cache does not hold them.
//! The datastore does not make that cache: whoever opens it hands it one
//! ([`PivotlakeDatastore::from_store`]), the same one to every datastore of
//! the process, so the Iceberg tables of all of them share one budget. The
//! datastore hands it on to each table it loads or creates, and takes a
//! dropped table's entries out of it.
//!
//! Each resolve hands back a fresh [`ParquetTableBinding`], so per-query filter
//! pushdown accumulates on that binding alone.

mod binding;
mod compact;
mod delta;
mod group_commit;
mod iceberg;
mod insert_sink;
mod local_lock;
mod maintenance;
mod manifest;
mod table;
mod table_format;
/// A Docker-backed object-store test harness (MinIO) plus table test helpers.
/// Gated behind the `test-support` feature so it, and its heavy testcontainers
/// deps, never enter a normal build.
#[cfg(feature = "test-support")]
pub mod test_support;
mod vacuum;

pub use binding::BoundCatalogTable;
pub use compact::{
    CompacterHandle, CompactionConfig, DEFAULT_COMPACT_BYTES, DEFAULT_COMPACT_PARALLELISM,
    DEFAULT_COMPACT_POLL, DEFAULT_LAYOUT_CLIQUE_SIZE, DEFAULT_MIN_FILES_TO_MERGE,
    DEFAULT_REFRESH_INTERVAL, MaintenanceConfig, default_max_merge_input_bytes,
};
pub use file_entry::FileEntry;
/// The cache [`PivotlakeDatastore::from_store`] takes, and its default byte budget.
pub use iceberg_tables::table_metadata_cache::{
    DEFAULT_TABLE_METADATA_CACHE_BYTES, TableMetadataCache,
};
pub use object_storage::FileRef;
use parquet_engine::file_entry;
pub use table_format::TableFormat;
pub use vacuum::{DEFAULT_VACUUM_POLL, VacuumConfig, Vacuumer};

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use uuid::Uuid;

use async_trait::async_trait;
use catalog::datastore::{Datastore, DatastoreTableMetadata, DatastoreTransaction};
use catalog::{CommitAction, CommitQueue, StagedCommit, build_staging_spec};
use dispatch::{DataFlowDispatcher, DataFlowError, RecordBatchOperatorSpec};
use group_commit::CommitLock;
use local_lock::LocalDatastoreLock;
use maintenance::{MaintenanceStopped, MaintenanceTasks, StopSignal};
use manifest::CatalogManifest;
use object_storage::{self, DataFile, ObjectPath, ObjectStore};
use parquet_engine::ParquetTableBinding;
use parquet_engine::writing::upload::{UploadedFile, UploadedFiles};
use planner::catalog::{
    BoundTable, CreateSchemaRequest, CreateTableRequest, DropTableRequest, Error as CatalogError,
    Result as CatalogResult, SchemaCreation, SchemaQualifiedTableName, TableCreation, TableDrop,
    TableRevision,
};
use planner::expression::Expression;
pub use table::CatalogTable;
use table::{TableFile, TableStorage, WrittenFiles};
use table_format::{PartitionLayout, RemovedFile};
use thiserror::Error as ThisError;

/// `WITH (with_pre_existing_parquets = 'dir')`: a directory of Parquet files the new
/// table adopts as its initial data, where they already sit.
const PRE_EXISTING_PARQUETS_OPTION: &str = "with_pre_existing_parquets";

/// Every option `CREATE TABLE` understands. An option outside this set is
/// rejected rather than ignored: a statement that asks for something the
/// datastore does not implement has not been carried out, and silently
/// dropping it is how a retired option (or a typo) turns into a table that is
/// quietly not what was asked for.
const TABLE_OPTIONS: [&str; 1] = [PRE_EXISTING_PARQUETS_OPTION];

#[derive(Debug, ThisError)]
pub enum Error {
    #[error(
        "`{option}` path `{path}` must be a plain path, not a URL: it names a directory in the database's own storage, so it carries no scheme"
    )]
    OptionPathWithScheme { option: String, path: String },
    #[error("`{option}` is not a table option; this datastore takes {known}")]
    UnknownOption { option: String, known: String },
    #[error("PARTITIONED BY column `{column}` is not a declared column of the table")]
    UnknownPartitionColumn { column: String },
    #[error("SORTED BY column `{column}` is not a declared column of the table")]
    UnknownSortColumn { column: String },
    #[error(
        "PARTITIONED BY term `{term}` is a transform of a column, which Delta Lake has none of: a database in the `delta` table format partitions its tables by columns"
    )]
    PartitionTransformInDelta { term: String },
    #[error(
        "PARTITIONED BY term `{term}` is a transform of a column, and a table that adopts files with `with_pre_existing_parquets` is partitioned by columns alone: no transform cut the files it adopts"
    )]
    AdoptingIntoPartitionTransform { term: String },
    #[error(
        "DELETE is supported in tables of the `iceberg` format; table at `{location}` is a Delta table"
    )]
    DeleteFromDeltaTable { location: String },
    #[error("table `{0}` already exists")]
    TableExists(String),
    #[error("table `{0}` does not exist")]
    TableNotFound(String),
    #[error("schema `{0}` does not exist")]
    SchemaNotFound(String),
    #[error("schema `{0}` already exists")]
    SchemaExists(String),
    #[error(
        "datastore directory `{path}` is already in use by another Pivot process{owner}; stop that process or choose another datastore directory"
    )]
    DatastoreInUse { path: PathBuf, owner: String },
    #[error("cannot lock datastore directory `{path}`: {source}")]
    DatastoreLock {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error(transparent)]
    Store(#[from] object_storage::StoreError),
    #[error(transparent)]
    Manifest(#[from] manifest::Error),
    #[error(transparent)]
    Delta(#[from] crate::delta::log::Error),
    #[error(transparent)]
    Iceberg(#[from] iceberg_tables::Error),
    #[error(
        "the database at `{location}` keeps its tables as {recorded} tables and cannot be opened as a {requested} database; its format was fixed when it was created"
    )]
    FormatMismatch {
        location: String,
        recorded: TableFormat,
        requested: TableFormat,
    },
    #[error("loading table footers: {0}")]
    Load(#[from] DataFlowError),
    #[error(transparent)]
    GroupCommit(Arc<Error>),
    #[error("the group writer panicked and the commit outcome is unknown")]
    CommitterPanicked,
    #[error(
        "the partition layout of the table at `{location}` changed during the write. Retry the statement"
    )]
    PartitionLayoutChanged { location: String },
    #[error("skipping input {0:?} because its rows violate the declared sort order")]
    UnsortedInput(ObjectPath),
    #[error("writing a compaction: {0}")]
    MultipartCompaction(#[from] parquet_engine::writing::compactions::MultipartError),
    #[error("table at `{location}` commit conflict: input file `{file}` is no longer active")]
    CommitConflict { location: String, file: String },
    #[error(
        "compaction of table `{table}` stopped: a merge selected from version {version} found its input file `{file}` no longer active, and a refresh from storage left the table at that version"
    )]
    CompactionConflictWithoutProgress {
        table: String,
        version: u64,
        file: String,
    },
    #[error(
        "table at `{location}` cannot delete `{file}`: the file sits outside the table's own storage, so it belongs to whoever the table adopted it from"
    )]
    DeletingOutsideStorage { location: String, file: String },
    #[error("refresh task failed: {0}")]
    RefreshTask(#[source] tokio::task::JoinError),
    #[error("compaction actor stopped")]
    CompacterStopped,
    #[error("compaction job panicked: {0}")]
    CompactionJobPanicked(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Whether the commit this error ended may have succeeded: its outcome is
    /// unknown. The table may then reference the files the commit wrote, so
    /// none may be deleted.
    pub fn may_have_committed(&self) -> bool {
        match self {
            Self::Iceberg(error) => error.may_have_committed(),
            Self::GroupCommit(error) => error.may_have_committed(),
            Self::CommitterPanicked => true,
            _ => false,
        }
    }
}

impl From<Error> for CatalogError {
    fn from(value: Error) -> Self {
        CatalogError::Other(Box::new(value))
    }
}

/// The datastore's schemas and the tables inside them, shaped like the manifest
/// it is a projection of: each schema maps its table names to identities, and
/// the tables themselves are held once, by identity.
///
/// Going through the identity is what lets a name be reassigned without
/// touching the table, and keeps one owner for each [`CatalogTable`] so a
/// commit or publish never has to update two copies.
#[derive(Clone, Default)]
struct DatastoreIndex {
    /// Every schema the datastore defines, always including
    /// [`DEFAULT_SCHEMA_NAME`](planner::DEFAULT_SCHEMA_NAME), each mapping its
    /// table names to identities. A schema with no tables in it is still a
    /// schema.
    schemas: HashMap<String, HashMap<String, Uuid>>,
    tables_by_id: HashMap<Uuid, CatalogTable>,
}

impl DatastoreIndex {
    /// Add a table under `name` and its own identity, registering the schema if
    /// the index does not already list it. A table whose schema is missing would
    /// be present but unresolvable, so the index keeps itself consistent rather
    /// than trusting its two inputs to agree. The name index is written here
    /// alone, so this is the one place a table acquires a name.
    fn insert_table(&mut self, name: SchemaQualifiedTableName, table: CatalogTable) {
        self.schemas
            .entry(name.schema)
            .or_default()
            .insert(name.table, table.id());
        self.tables_by_id.insert(table.id(), table);
    }

    /// Swap in an advanced copy of a table already in the index. Its identity is
    /// unchanged, so neither the schema nor the name index needs touching.
    fn replace_table(&mut self, table: CatalogTable) {
        self.tables_by_id.insert(table.id(), table);
    }

    /// Remove the table `name` resolves to from both halves of the index,
    /// returning its identity, or `None` if no such table is indexed. Removing
    /// the name alone would leave the table reachable by id (a commit resolves
    /// tables that way), so the two maps are always updated together.
    fn remove_table(&mut self, name: &SchemaQualifiedTableName) -> Option<Uuid> {
        let id = self.schemas.get_mut(&name.schema)?.remove(&name.table)?;
        self.tables_by_id.remove(&id);
        Some(id)
    }

    /// Register a schema, reporting whether it was new.
    fn insert_schema(&mut self, schema: String) -> bool {
        !self.schemas.contains_key(&schema) && {
            self.schemas.insert(schema, HashMap::new());
            true
        }
    }

    fn contains_schema(&self, schema: &str) -> bool {
        self.schemas.contains_key(schema)
    }

    fn table_id(&self, name: &SchemaQualifiedTableName) -> Option<Uuid> {
        self.schemas.get(&name.schema)?.get(&name.table).copied()
    }

    fn get_table_by_name(&self, name: &SchemaQualifiedTableName) -> Option<&CatalogTable> {
        self.tables_by_id.get(&self.table_id(name)?)
    }

    fn get_table_by_id(&self, id: &Uuid) -> Option<&CatalogTable> {
        self.tables_by_id.get(id)
    }

    fn contains_table(&self, name: &SchemaQualifiedTableName) -> bool {
        self.table_id(name).is_some()
    }

    /// Every table with the schema-qualified name it is currently indexed under.
    fn named_tables(&self) -> impl Iterator<Item = (SchemaQualifiedTableName, &CatalogTable)> {
        self.schemas.iter().flat_map(move |(schema, tables)| {
            tables.iter().filter_map(move |(table, id)| {
                Some((
                    SchemaQualifiedTableName::new(schema.clone(), table.clone()),
                    self.tables_by_id.get(id)?,
                ))
            })
        })
    }

    fn table_names(&self) -> impl Iterator<Item = SchemaQualifiedTableName> {
        self.schemas.iter().flat_map(|(schema, tables)| {
            tables
                .keys()
                .map(move |table| SchemaQualifiedTableName::new(schema.clone(), table.clone()))
        })
    }
}

/// The most live data files a database may hold, over all its tables, for
/// an open to preload it. It bounds the work an open may do. It does not
/// bound the memory what it loaded takes below the budget of the cache a
/// format keeps it in: at the widest footers measured, about 3.3 MB of
/// index and footer per file, that many files take about 1.8 GB, and the
/// cache then keeps the ones loaded last.
pub const PRELOADED_DATABASE_MAX_FILES: u64 = 555;

/// Load what the first scan of each of `tables`, every table of one
/// database as an open just loaded it, would read of the table's metadata
/// and of its files' footers, when the tables hold at most
/// [`PRELOADED_DATABASE_MAX_FILES`] live data files between them. A
/// database that holds more, or has a table whose metadata does not count
/// its files, is left whole to its queries: no table of it is preloaded.
///
/// A preload only spares a table's first query the reads, so a table that
/// fails to preload does not fail the open. The failure is logged, here and
/// nowhere else in place of being returned; the other tables are still
/// preloaded, and the table's first query meets the same failure and
/// reports it.
fn preload_small_database(tables: &[(SchemaQualifiedTableName, Arc<dyn table_format::Table>)]) {
    let file_count = tables.iter().try_fold(0u64, |total, (_, table)| {
        total.checked_add(table.count_files()?)
    });
    if file_count.is_none_or(|files| files > PRELOADED_DATABASE_MAX_FILES) {
        return;
    }
    for (name, table) in tables {
        // An unfiltered scan is selected and the selection dropped. A
        // format that reads its metadata and its footers when a scan asks
        // for them keeps what this read in its cache, where the next scan
        // takes it from; one whose versions hold them reads nothing.
        if let Err(error) = table.select_scan(&[]) {
            tracing::warn!(
                table = %name,
                error = %error,
                "preloading the table's file metadata failed; its first query loads it"
            );
        }
    }
}

/// A pivotlake datastore's concurrent table index, keyed by name.
///
/// `CREATE TABLE` compiles to a dataflow that reads every data file's footer
/// **once** (in parallel over the worker pool) and stages the materialized table
/// on its transaction. The transaction's commit initializes the table,
/// records it in the database index, and publishes the entry in this shared map.
/// After that, a table evolves by log commits through
/// `commit_to_table`: a writer (INSERT, compaction)
/// hands its files to the datastore, which appends them to, or swaps them into,
/// the live copy it holds here and publishes the result. Copies handed out for
/// reading drift; every query resolve refreshes its copy to the latest committed
/// version, so a commit by another process on a shared remote store becomes
/// visible to the next query.
///
/// Clones share the table index, dispatcher and maintenance tasks.
#[derive(Clone)]
pub struct PivotlakeDatastore {
    /// Protect only in-memory lookups and publication. Commits take this lock
    /// on runtime workers, so never hold it across store I/O.
    tables_index: Arc<RwLock<DatastoreIndex>>,
    /// Serialize changes to schema and table names from the manifest read
    /// through publication. Inserts and compactions only advance table versions.
    catalog_change_lock: Arc<tokio::sync::Mutex<()>>,
    /// The database's object store: the table index, Delta logs, and tables'
    /// Parquet data. The datastore reads and writes a table's data through this
    /// one explicitly configured store: relative locations live under the
    /// database root, an absolute location at the store's own root (the
    /// filesystem root, or the bucket root).
    store: Arc<dyn ObjectStore>,
    /// The exclusive process lock for a local store. Remote stores have none.
    /// Shared by datastore clones so one clone cannot unlock active peers.
    _local_lock: Option<Arc<LocalDatastoreLock>>,
    /// What creates and loads this database's tables, in the format the
    /// manifest records.
    table_factory: Arc<dyn table_format::TableFactory>,

    /// The worker pool every footer fetch runs on. Held by the datastore because
    /// refreshes drive their own dataflows, with no dispatcher passed in.
    dispatcher: DataFlowDispatcher,

    /// The background maintenance this datastore runs once [`start`](Datastore::start)
    /// is called: a periodic refresh sweep and optional compaction. `None` for a
    /// datastore opened without maintenance (embedded / test use).
    maintenance: Option<crate::MaintenanceConfig>,
    /// The maintenance tasks this datastore spawned, the compaction actor
    /// among them, so [`stop`](Datastore::stop) can stop them on shutdown and
    /// wait for them before the worker pool is torn down.
    maintenance_tasks: Arc<MaintenanceTasks>,
    /// Handle to the one compaction actor serving both timer ticks and explicit
    /// commands. Created lazily by maintenance startup or the first command,
    /// and kept once the actor has stopped, so a later command fails on it.
    compacter: Arc<Mutex<Option<CompacterHandle>>>,
}

impl std::fmt::Debug for PivotlakeDatastore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PivotlakeDatastore")
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl PivotlakeDatastore {
    /// Open a persisted database over an already-built object store. This is the
    /// seam a metastore uses: it constructs the
    /// store (local dir / S3, with whatever credentials it holds) and hands
    /// it in, rather than having the datastore re-derive one from a URI. Reloads
    /// every table the manifest records at its latest version, building the
    /// in-memory [`CatalogTable`]s, and preloads a database of at most
    /// `PRELOADED_DATABASE_MAX_FILES` files. Background maintenance runs
    /// only when `maintenance` configures it.
    /// `format` names the table format a database that does not exist yet is
    /// created in (the default when `None`); an existing database keeps the
    /// one its manifest records, and naming a different one is an error.
    /// `table_metadata_cache` is the cache the caller made for the Iceberg
    /// tables of every datastore it opens: this database's Iceberg tables
    /// keep their footers and the parts of their manifests in it, and a
    /// dropped table's leave it. A Delta database keeps nothing there.
    pub fn from_store(
        store: Arc<dyn ObjectStore>,
        dispatcher: &DataFlowDispatcher,
        maintenance: Option<crate::MaintenanceConfig>,
        format: Option<TableFormat>,
        table_metadata_cache: Arc<TableMetadataCache>,
    ) -> Result<Arc<Self>> {
        // Only local pivotlake datastores take a process lock; remote stores have
        // no local root and skip this.
        let local_lock = store
            .local_root()
            .map(LocalDatastoreLock::acquire)
            .transpose()?
            .map(Arc::new);
        let manifest = Self::load_or_create_manifest(store.as_ref(), format)?;
        let table_factory: Arc<dyn table_format::TableFactory> = match manifest.table_format() {
            TableFormat::Delta => Arc::new(delta::DeltaTableFactory::new(
                store.clone(),
                dispatcher.clone(),
            )?),
            TableFormat::Iceberg => Arc::new(iceberg::IcebergTableFactory::new(
                store.clone(),
                dispatcher.clone(),
                table_metadata_cache,
            )),
        };

        let mut index = DatastoreIndex::default();
        for schema in &manifest.schemas {
            index.insert_schema(schema.name.clone());
        }
        let mut loaded_tables = Vec::new();
        for entry in manifest.tables() {
            let (name, id, location) = entry?;
            let loaded = table_factory.load_table(location, &name, id)?;
            loaded_tables.push((name.clone(), Arc::clone(&loaded)));
            let table = CatalogTable::new(
                id,
                TableStorage::new(store.clone(), location.clone()),
                loaded,
                dispatcher.clone(),
            );
            index.insert_table(name, table);
        }
        preload_small_database(&loaded_tables);

        Ok(Arc::new(Self {
            tables_index: Arc::new(RwLock::new(index)),
            catalog_change_lock: Arc::default(),
            store,
            _local_lock: local_lock,
            table_factory,
            dispatcher: dispatcher.clone(),
            maintenance,
            maintenance_tasks: Arc::new(MaintenanceTasks::new()),
            compacter: Arc::new(Mutex::new(None)),
        }))
    }

    /// The handle to this datastore's compaction actor, spawning the actor
    /// when there is none yet; [`Error::CompacterStopped`] once the
    /// datastore's maintenance has been stopped with no actor spawned.
    fn compacter(self: &Arc<Self>) -> Result<CompacterHandle> {
        let mut compacter = self.compacter.lock().unwrap();
        if let Some(compacter) = compacter.as_ref() {
            return Ok(compacter.clone());
        }
        let configured = self
            .maintenance
            .as_ref()
            .and_then(|maintenance| maintenance.compaction.as_ref());
        let (
            target_bytes,
            max_merge_input_bytes,
            min_files,
            max_concurrent_merges,
            layout_clique_size,
            poll_interval,
        ) = match configured {
            Some(config) => (
                config.target_bytes,
                config.max_merge_input_bytes,
                config.min_files,
                config.max_concurrent_merges,
                config.layout_clique_size,
                Some(config.poll_interval),
            ),
            None => (
                DEFAULT_COMPACT_BYTES,
                default_max_merge_input_bytes(DEFAULT_COMPACT_BYTES),
                DEFAULT_MIN_FILES_TO_MERGE,
                DEFAULT_COMPACT_PARALLELISM,
                DEFAULT_LAYOUT_CLIQUE_SIZE,
                None,
            ),
        };
        let (handle, actor) = CompacterHandle::new(
            target_bytes,
            max_merge_input_bytes,
            min_files,
            max_concurrent_merges,
            layout_clique_size,
            poll_interval,
            Arc::clone(self),
        );
        self.maintenance_tasks
            .spawn(|stop| actor.with_stop_signal(stop).run())
            .map_err(|_| Error::CompacterStopped)?;
        *compacter = Some(handle.clone());
        Ok(handle)
    }

    /// Spawn this datastore's maintenance tasks: the compaction actor, and
    /// the refresh and vacuum loops its configuration asks for.
    fn spawn_maintenance(self: &Arc<Self>) -> Result<(), MaintenanceStopped> {
        // Explicit COMPACT statements and periodic sweeps share this actor. It
        // exists even when periodic compaction is disabled.
        self.compacter().map_err(|_| MaintenanceStopped)?;
        let Some(maintenance) = self.maintenance.clone() else {
            return Ok(());
        };

        let refresh_interval = maintenance.refresh_interval;
        self.maintenance_tasks
            .spawn(|stop| Arc::clone(self).run_refresh_loop(refresh_interval, stop))?;

        if let Some(vacuum) = maintenance.vacuum {
            let vacuumer = Arc::new(crate::vacuum::Vacuumer::new(
                vacuum.poll_interval,
                Arc::clone(self),
            ));
            self.maintenance_tasks.spawn(|stop| vacuumer.run(stop))?;
        }
        Ok(())
    }

    /// The refresh loop: every `refresh_interval`, reload the tables from the
    /// store, until `stop` is raised. The table set was just loaded at open,
    /// so the first refresh runs one full interval from now.
    async fn run_refresh_loop(self: Arc<Self>, refresh_interval: Duration, mut stop: StopSignal) {
        let mut tick = tokio::time::interval(refresh_interval);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip the interval's immediate first tick.
        tick.tick().await;
        loop {
            tokio::select! {
                biased;
                _ = stop.wait_until_raised() => return,
                _ = tick.tick() => {}
            }
            if let Err(e) = self.refresh_from_store().await {
                tracing::warn!(error = %e, "catalog refresh failed");
            }
        }
    }

    /// The manifest of the database in `store`: the existing one, or a new one
    /// recording `requested` (the default format when `None`), written right
    /// here under the store's own update protocol, so of two openers racing to
    /// create the database the first settles its format. `requested`, when
    /// given, must agree with the format the manifest records.
    fn load_or_create_manifest(
        store: &dyn ObjectStore,
        requested: Option<TableFormat>,
    ) -> Result<CatalogManifest> {
        let manifest = match CatalogManifest::load_existing(store)? {
            Some(manifest) => manifest,
            None => CatalogManifest::create(
                store,
                requested.unwrap_or(TableFormat::DEFAULT_FOR_NEW_DATABASES),
            )?,
        };
        if let Some(requested) = requested
            && requested != manifest.table_format()
        {
            return Err(Error::FormatMismatch {
                location: store.location_uri(),
                recorded: manifest.table_format(),
                requested,
            });
        }
        Ok(manifest)
    }

    /// Open a transaction, typed: freeze the current table set into a
    /// [`PivotlakeSnapshot`] and create the queue its statements stage their
    /// commit actions on. Cheap: clones the map (what the tables inside
    /// hold is `Arc`-shared), no I/O. The [`Datastore::begin_transaction`]
    /// trait impl delegates here.
    pub fn begin_transaction(self: Arc<Self>) -> Arc<PivotlakeTransaction> {
        let snapshot = Arc::new(PivotlakeSnapshot {
            index: self.tables_index.read().unwrap().clone(),
        });
        Arc::new(PivotlakeTransaction {
            snapshot,
            staged: StagedCommit::new(self.clone()),
            datastore: self,
        })
    }

    /// Bring the in-memory schema and table sets up to date with the store: pick
    /// up schemas and tables another process registered in a shared remote
    /// database index, and advance every table to its latest committed
    /// version, reading what its format holds of a version in memory: of a
    /// Delta table, the footers of the files it doesn't hold yet. The server
    /// drives it on a background interval, so queries bind against a set
    /// that is already loaded. Returns whether anything changed.
    ///
    /// One table failing to load or refresh (an unsupported Delta feature, a
    /// transient store error) must not starve every other table of its
    /// refresh, so per-table failures are logged and the sweep continues; only
    /// a database-index load failure aborts it.
    pub async fn refresh_from_store(&self) -> Result<bool> {
        let changes = self.catalog_change_lock.clone().lock_owned().await;
        let datastore = self.clone();
        let mut changed = tokio::task::spawn_blocking(move || {
            let _changes = changes;
            datastore.refresh_index_from_manifest()
        })
        .await
        .map_err(Error::RefreshTask)??;
        // Refreshing versions by id can proceed alongside CREATE and DROP.
        for (name, table) in self.tables() {
            match self.refresh_table_from_store(&table.id()).await {
                Ok(advanced) => changed |= advanced,
                Err(e) => {
                    tracing::warn!(table = %name, error = %e, "catalog refresh: refreshing table failed");
                }
            }
        }
        Ok(changed)
    }

    /// With local DDL excluded, one manifest read suffices to identify tables
    /// that another process dropped or recreated under the same name.
    fn refresh_index_from_manifest(&self) -> Result<bool> {
        let manifest = CatalogManifest::load(self.store.as_ref())?;
        let stale_names: Vec<_> = self
            .tables_index
            .read()
            .unwrap()
            .named_tables()
            .filter(|(name, table)| manifest.table_id(name) != Some(table.id()))
            .map(|(name, _)| name)
            .collect();
        let mut changed = !stale_names.is_empty();
        {
            let mut index = self.tables_index.write().unwrap();
            for schema in &manifest.schemas {
                changed |= index.insert_schema(schema.name.clone());
            }
            for name in stale_names {
                index.remove_table(&name);
            }
        }

        for entry in manifest.tables() {
            let (name, id, location) = entry?;
            if self.tables_index.read().unwrap().contains_table(&name) {
                continue;
            }
            let loaded = match self.table_factory.load_table(location, &name, id) {
                Ok(loaded) => loaded,
                Err(e) => {
                    tracing::warn!(table = %name, error = %e, "catalog refresh: loading table failed");
                    continue;
                }
            };
            let table = CatalogTable::new(
                id,
                TableStorage::new(self.store.clone(), location.clone()),
                loaded,
                self.dispatcher.clone(),
            );
            self.tables_index.write().unwrap().insert_table(name, table);
            changed = true;
        }
        Ok(changed)
    }

    /// Advance the datastore's copy of the table `id` to the latest version
    /// its storage holds and publish it, so what another process committed
    /// is in the copy every query, commit and maintenance round takes from
    /// then on. Returns whether the published copy advanced. The copy is
    /// refreshed on a clone outside the index lock (reading a table's
    /// metadata is I/O), then published back.
    pub(crate) async fn refresh_table_from_store(&self, id: &Uuid) -> Result<bool> {
        let mut table = self
            .table_handle_by_id(id)
            .ok_or_else(|| Error::TableNotFound(id.to_string()))?;
        Ok(table.refresh().await? && self.publish_table(table))
    }

    /// Publish a committed [`CatalogTable`] copy into the shared map, so its
    /// new version is visible to the next transaction immediately (rather than
    /// after the next background refresh). INSERT and compaction call this
    /// right after their commit. Only advance a table that is still live.
    /// A concurrent DROP must leave the old id unreachable.
    pub fn publish_table(&self, table: CatalogTable) -> bool {
        let mut index = self.tables_index.write().unwrap();
        match index.get_table_by_id(&table.id()) {
            Some(existing) if existing.version() < table.version() => {
                index.replace_table(table);
                true
            }
            _ => false,
        }
    }

    /// For table `id`, add every file in `added` and remove
    /// every path in `removed`. `data_change` is `true` for a logical change such
    /// as INSERT, or `false` for a compaction rearrangement that incremental log
    /// readers can skip. Consecutive appends written for the same partition
    /// layout share one version and outcome. A replacement commits separately.
    ///
    /// This is the sole in-process write path and uses the
    /// [commit-lock protocol](field@CatalogTable::commit_lock). A caller's
    /// [`CatalogTable`] copy is a read view, never a commit base.
    pub(crate) async fn commit_to_table(
        &self,
        id: Uuid,
        removed: &[RemovedFile<'_>],
        added: WrittenFiles,
        data_change: bool,
    ) -> Result<()> {
        // Take only the lock handle now. Read the commit base on our turn.
        let commit_lock = self.find_commit_lock(&id)?;
        let commit = |added| async move {
            let mut table = self
                .table_handle_by_id(&id)
                .ok_or_else(|| Error::TableNotFound(id.to_string()))?;
            // Losing a version race can refresh the table even if the new
            // layout rejects this write. A retry needs that refreshed layout.
            let result = table.commit_files(removed, added, data_change).await;
            self.publish_table(table);
            result
        };
        if data_change && removed.is_empty() {
            commit_lock.append(added, commit).await
        } else {
            let _committing = commit_lock.acquire_exclusive().await;
            commit(added).await
        }
    }

    /// Delete the rows of table `id` that `conditions` are all true of, every
    /// row when there are none, as one version, and return how many that
    /// version removed. `planned_field_ids` are those of the version the
    /// conditions were planned on. Takes an exclusive turn at the
    /// [commit lock](field@CatalogTable::commit_lock), so an INSERT or a merge
    /// of this process commits either before the rows are selected or after
    /// they are gone.
    pub(crate) async fn delete_from_table(
        &self,
        id: Uuid,
        conditions: &Arc<[Expression]>,
        planned_field_ids: Option<&[i32]>,
    ) -> Result<u64> {
        let _committing = self.find_commit_lock(&id)?.acquire_exclusive().await;
        let mut table = self
            .table_handle_by_id(&id)
            .ok_or_else(|| Error::TableNotFound(id.to_string()))?;
        let result = table.delete_rows(conditions, planned_field_ids).await;
        self.publish_table(table);
        result
    }

    /// The lock the writers of table `id` in this process take their turns
    /// at.
    fn find_commit_lock(&self, id: &Uuid) -> Result<Arc<CommitLock>> {
        let index = self.tables_index.read().unwrap();
        let table = index
            .get_table_by_id(id)
            .ok_or_else(|| Error::TableNotFound(id.to_string()))?;
        Ok(table.commit_lock())
    }

    /// Write the first table version, then publish it in the database manifest
    /// and the live index before allowing another catalog change.
    async fn finalize_table_creation(self: Arc<Self>, pending: PendingTableCreation) -> Result<()> {
        let PendingTableCreation {
            name,
            id,
            location,
            columns,
            partition_by,
            sort_by,
            if_not_exists,
            loaded,
        } = pending;
        let changes = self.catalog_change_lock.clone().lock_owned().await;
        if self.tables_index.read().unwrap().contains_table(&name) {
            return if if_not_exists {
                Ok(())
            } else {
                Err(Error::TableExists(name.to_string()))
            };
        }
        // Pair each discovered file with a bare entry; `TableFile::new` derives
        // its stats from the footers.
        let adopted: Vec<TableFile> = loaded
            .into_iter()
            .map(|file| TableFile::new(FileEntry::new(file.file), file.row_groups))
            .collect();
        let created = self
            .table_factory
            .create_table(
                &location,
                &name,
                id,
                columns,
                partition_by,
                sort_by,
                adopted,
            )
            .await?;
        let table = CatalogTable::new(
            id,
            TableStorage::new(self.store.clone(), location.clone()),
            created,
            self.dispatcher.clone(),
        );
        tokio::task::spawn_blocking(move || {
            let _changes = changes;
            CatalogManifest::update(self.store.as_ref(), |manifest| {
                manifest.upsert_table(&name, id, location.clone())
            })?;
            self.tables_index.write().unwrap().insert_table(name, table);
            Ok(())
        })
        .await
        .expect("publishing the table creation panicked")
    }

    /// Persist one table drop staged by a transaction: unregister the table
    /// from the database index (leaving a tombstone for vacuum to reclaim the
    /// storage after the retention window) and remove it from the live set, so
    /// the next transaction no longer binds it. The table's files stay in
    /// place: a query that bound the table before the drop may still be
    /// reading them. Called from [`PivotlakeTransaction::commit`] on the blocking
    /// pool, never from a dispatch worker.
    fn finalize_table_drop(&self, pending: PendingTableDrop) -> Result<()> {
        let PendingTableDrop { name, if_exists } = pending;
        let Some(dropped) = self
            .tables_index
            .read()
            .unwrap()
            .get_table_by_name(&name)
            .cloned()
        else {
            // A concurrent drop won the race. With `IF EXISTS` that is still a
            // success.
            if if_exists {
                return Ok(());
            }
            return Err(Error::TableNotFound(name.to_string()));
        };
        let id = dropped.id();
        let retention = dropped.deleted_file_retention()?;
        // The table's files are deleted once its tombstone ages out, and a
        // footer the cache holds keeps its file open. What a query that
        // bound the table before the drop caches from here on is let go of
        // when the storage is reclaimed.
        self.table_factory.forget_cached_table(id);
        let dropped_at_ms = crate::vacuum::now_unix_ms();
        CatalogManifest::update(self.store.as_ref(), |manifest| {
            manifest.remove_table(&name, dropped_at_ms, retention.as_millis() as u64)
        })?;
        self.tables_index.write().unwrap().remove_table(&name);
        Ok(())
    }

    /// Delete the storage of every dropped table whose retention window has
    /// passed (evaluated against `now_ms`), forgetting each tombstone once its
    /// storage is gone. Returns how many tables were reclaimed. Driven by the
    /// vacuum sweep; a tombstone whose deletion fails midway stays, and the
    /// next sweep retries (deletes are idempotent).
    pub fn reclaim_dropped_tables(&self, now_ms: u64) -> Result<u64> {
        let expired: Vec<manifest::DroppedTableEntry> = CatalogManifest::load(self.store.as_ref())?
            .dropped_tables()
            .iter()
            .filter(|entry| entry.dropped_at_ms.saturating_add(entry.retention_ms) <= now_ms)
            .cloned()
            .collect();
        let mut reclaimed = 0;
        for entry in expired {
            tracing::info!(
                table_id = %entry.id,
                location = %entry.location,
                "vacuum: deleting dropped table's storage"
            );
            // A footer the cache holds keeps its file open, and a deleted
            // file that is open keeps its blocks: a query that bound the
            // table before its drop may have cached one since.
            self.table_factory.forget_cached_table(entry.id);
            self.delete_table_storage(&entry.location)?;
            tracing::info!(
                table_id = %entry.id,
                location = %entry.location,
                "vacuum: deleted dropped table's storage"
            );
            // The store updates the manifest atomically. Removing a tombstone
            // changes no live names, so it needs no in-memory lock.
            CatalogManifest::update(self.store.as_ref(), |manifest| {
                manifest.remove_dropped_table(&entry.id);
                Ok(())
            })?;
            reclaimed += 1;
        }
        Ok(reclaimed)
    }

    /// Delete every object under a dropped table's own storage directory: its
    /// data files, its `_delta_log`, and anything nested deeper. Only objects
    /// *listed under that directory* are deleted, so a file the table adopted
    /// from elsewhere (`with_pre_existing_parquets`) is never touched: it lives
    /// outside the location and no listing here returns it.
    fn delete_table_storage(&self, location: &ObjectPath) -> Result<()> {
        assert!(
            !location.is_empty(),
            "a table's location is its own directory, never the database root"
        );
        // A listing is one level deep, so walk the subtree: delete each
        // directory's objects and queue its child prefixes. An object store
        // has no directories, so anything the walk skipped would be leaked
        // silently while the caller drops the tombstone; visiting every
        // prefix is what makes the reported success true.
        let mut visited = vec![location.clone()];
        let mut pending = vec![location.clone()];
        while let Some(directory) = pending.pop() {
            let listing = self.store.list(&directory)?;
            for object in listing.objects {
                self.store
                    .delete(&directory.join(object.file.path.as_str()))?;
            }
            for prefix in listing.prefixes {
                let child = directory.join(prefix.as_str());
                visited.push(child.clone());
                pending.push(child);
            }
        }
        // A local filesystem keeps directories as real entries even once every
        // object in them is deleted, so remove the emptied ones, each after
        // everything under it: a directory is visited before its children, so
        // the reverse visit order is deepest first.
        if let Some(root) = self.store.local_root() {
            for directory in visited.iter().rev() {
                match std::fs::remove_dir(root.join(directory.as_str())) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }

    /// Persist one schema creation staged by a transaction: record it in the
    /// database index and publish it into the live set so the next transaction
    /// resolves it. Called from [`PivotlakeTransaction::commit`] on the blocking
    /// pool, never from a dispatch worker.
    fn finalize_schema_creation(&self, pending: PendingSchemaCreation) -> Result<()> {
        let PendingSchemaCreation {
            name,
            if_not_exists,
        } = pending;
        if self.tables_index.read().unwrap().contains_schema(&name) {
            // A concurrent create won the race. With `IF NOT EXISTS` that is
            // still a success.
            if if_not_exists {
                return Ok(());
            }
            return Err(Error::SchemaExists(name));
        }
        CatalogManifest::update(self.store.as_ref(), |manifest| {
            manifest.add_schema(name.clone());
            Ok(())
        })?;
        self.tables_index.write().unwrap().insert_schema(name);
        Ok(())
    }

    /// A snapshot clone of every table the catalog currently holds, each
    /// under its name: what a sweep over the tables (the refresh, the
    /// compacter, the vacuumer) goes through.
    pub fn tables(&self) -> Vec<(SchemaQualifiedTableName, CatalogTable)> {
        self.tables_index
            .read()
            .unwrap()
            .named_tables()
            .map(|(name, table)| (name, table.clone()))
            .collect()
    }

    /// A clone of the table with identity `id`, or `None` if it's gone (dropped,
    /// or a stale reference outliving the table). This is how a commit resolves
    /// the *live* table its files belong to, regardless of any concurrent rename.
    pub fn table_handle_by_id(&self, id: &Uuid) -> Option<CatalogTable> {
        self.tables_index
            .read()
            .unwrap()
            .get_table_by_id(id)
            .cloned()
    }
}

impl PivotlakeTransaction {
    /// Whether this transaction's frozen snapshot holds `schema`. DuckDB
    /// resolves every name through a schema lookup, so this is answered from the
    /// snapshot alone and takes no lock. A schema this transaction has staged is
    /// deliberately not visible: it does not exist until commit creates it.
    fn contains_schema(&self, schema: &str) -> bool {
        self.snapshot.contains_schema(schema)
    }

    /// Resolve a `CREATE TABLE` against this datastore: check the schema exists
    /// and the name is still free, refuse a `SORTED BY` column the table
    /// does not declare, and locate the Parquet files the table adopts. A
    /// partition term the database's table format cannot partition by is
    /// refused when the commit creates the table.
    /// Returns a [`PivotlakeTableCreation`] whose `compile` builds the
    /// footer-fetch-and-stage dataflow. This part runs on the coordinator;
    /// compiling needs the pool.
    ///
    /// The table's own storage is always a directory of its own under the
    /// database root, named after its identity. `WITH (with_pre_existing_parquets = '…')`
    /// only points at data to adopt; nothing is written to that directory. A
    /// statement that names none yields an empty table.
    fn bind_create(&self, request: CreateTableRequest) -> Result<PivotlakeTableCreation> {
        let name = request.schema_qualified_name();

        Self::reject_unknown_options(&request)?;

        // A table can only be created in a schema that exists: `CREATE TABLE`
        // never brings its schema into being as a side effect. A schema this
        // transaction staged counts, since commit creates those before any
        // table; without that, the transaction could never build a schema and
        // populate it.
        if !self.contains_schema(&name.schema) {
            return Err(Error::SchemaNotFound(name.schema));
        }

        // Reject a duplicate up front, unless `IF NOT EXISTS` makes an existing
        // table a success. This checks the transaction's frozen snapshot; the
        // datastore re-checks the name under its write lock at commit as the real
        // race backstop, honouring `IF NOT EXISTS` there too.
        if !request.if_not_exists && self.snapshot.contains_table(&name) {
            return Err(Error::TableExists(name.to_string()));
        }

        // The manifest identity is minted here, before anything is written, so
        // it can name the table's storage. Delta Kernel independently mints the
        // log's `metaData.id` when version 0 is written.
        let id = Uuid::new_v4();
        let location = ObjectPath::new(id.to_string());
        if let Some(column) = request.find_undeclared_sort_column() {
            return Err(Error::UnknownSortColumn {
                column: column.to_string(),
            });
        }
        let files = self.adopted_data_files(&request)?;

        Ok(PivotlakeTableCreation {
            commit_actions: self.staged.queue(),
            files,
            name,
            id,
            columns: request.columns,
            location,
            partition_by: request.partitioned_by,
            sort_by: request.sorted_by,
            if_not_exists: request.if_not_exists,
        })
    }

    fn bind_drop(&self, request: DropTableRequest) -> Result<PivotlakeTableDrop> {
        let name = request.schema_qualified_name();
        if !request.if_exists {
            if !self.contains_schema(&name.schema) {
                return Err(Error::SchemaNotFound(name.schema));
            }
            if !self.snapshot.contains_table(&name) {
                return Err(Error::TableNotFound(name.to_string()));
            }
        }
        Ok(PivotlakeTableDrop {
            commit_actions: self.staged.queue(),
            drop: PendingTableDrop {
                name,
                if_exists: request.if_exists,
            },
        })
    }

    /// Resolve a `CREATE SCHEMA` against this datastore and stage it on the
    /// transaction. A schema is a pure naming construct here: it owns no store
    /// state of its own, so there is nothing to locate or load, and creating it
    /// is just recording the name. The transaction's blocking commit writes it to
    /// the database manifest and publishes it.
    ///
    /// Rejects a duplicate up front, unless `IF NOT EXISTS` makes an existing
    /// schema a success. This checks the transaction's frozen snapshot; the
    /// datastore re-checks under its write lock at commit as the real race
    /// backstop, honouring `IF NOT EXISTS` there too.
    fn bind_schema_creation(
        &self,
        request: CreateSchemaRequest,
    ) -> Result<PivotlakeSchemaCreation> {
        if !request.if_not_exists && self.contains_schema(&request.name) {
            return Err(Error::SchemaExists(request.name));
        }
        Ok(PivotlakeSchemaCreation {
            commit_actions: self.staged.queue(),
            creation: PendingSchemaCreation {
                name: request.name,
                if_not_exists: request.if_not_exists,
            },
        })
    }

    /// Reject an option this datastore does not implement. A `CREATE TABLE` that
    /// asks for something unknown is not carried out by ignoring it: the table
    /// that appears is not the one the statement described, and the caller has no
    /// way to tell. This is what turns a retired option name, or a typo, into an
    /// error at the statement rather than a surprise at the first query.
    fn reject_unknown_options(request: &CreateTableRequest) -> Result<()> {
        let Some(option) = request
            .options
            .keys()
            .find(|option| !TABLE_OPTIONS.contains(&option.as_str()))
        else {
            return Ok(());
        };
        Err(Error::UnknownOption {
            option: option.clone(),
            known: TABLE_OPTIONS.map(|known| format!("`{known}`")).join(", "),
        })
    }

    /// The data files a new table adopts: every Parquet object directly under
    /// the `with_pre_existing_parquets` directory, located for reading and keeping its
    /// `FileRef` identity so each footer's row groups land on the right
    /// `TableFile`. No such option, or a directory holding no Parquet, gives an
    /// empty table that fills up as it is written to.
    ///
    /// Each file is recorded by its **store-root-absolute** key, not by a name
    /// under the new table's own location, since it stays where the user put it:
    /// the table writes its Delta log and every file it goes on to write under
    /// its own directory, and leaves the adopted directory untouched.
    ///
    /// The option is always a plain path, never a URL (no scheme): the data
    /// lives in the database's own storage, so the path carries none. A
    /// *relative* path is read under the database root. An *absolute* path is
    /// taken from the root of the database's storage medium: on a local
    /// database, a directory on the server's filesystem; on a remote database, a
    /// key from the **bucket root** (ignoring the prefix the database was opened
    /// at).
    fn adopted_data_files(&self, request: &CreateTableRequest) -> Result<Vec<DataFile>> {
        let Some(path) = request.options.get(PRE_EXISTING_PARQUETS_OPTION) else {
            return Ok(Vec::new());
        };
        if path.contains("://") {
            return Err(Error::OptionPathWithScheme {
                option: PRE_EXISTING_PARQUETS_OPTION.to_string(),
                path: path.clone(),
            });
        }
        let directory = ObjectPath::new(path.clone());
        let store = &self.datastore.store;
        self.list_file_refs(&directory)?
            .into_iter()
            .map(|listed| {
                let path = store.absolute_key(&directory.join(listed.path.as_str()))?;
                let file = FileRef {
                    path,
                    size: listed.size,
                };
                // An absolute key reads the same from any table location, so
                // which one it is resolved against does not matter here.
                file.into_data_file(store.as_ref(), &directory)
            })
            .collect::<object_storage::Result<Vec<DataFile>>>()
            .map_err(Error::from)
    }

    /// List the Parquet data files directly under `directory` through the store,
    /// each named relative to it. A missing directory yields no files. Used where
    /// the *listing* is the source of truth: `CREATE TABLE`.
    fn list_file_refs(&self, directory: &ObjectPath) -> Result<Vec<FileRef>> {
        Ok(self
            .datastore
            .store
            .list(directory)?
            .objects
            .into_iter()
            .map(|object| object.file)
            .filter(|file| file.path.as_str().ends_with(".parquet"))
            .collect())
    }
}

#[async_trait]
impl CommitAction<PivotlakeDatastore> for PendingSchemaCreation {
    /// Record the schema in the database manifest and publish it into the live
    /// schema set.
    async fn apply(self: Box<Self>, datastore: Arc<PivotlakeDatastore>) -> CatalogResult<u64> {
        let changes = datastore.catalog_change_lock.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || {
            let _changes = changes;
            datastore.finalize_schema_creation(*self)
        })
        .await
        .map_err(|error| CatalogError::Other(Box::new(error)))??;
        Ok(0)
    }

    /// A schema creation writes nothing before its commit.
    fn discard(self: Box<Self>) {}
}

#[async_trait]
impl CommitAction<PivotlakeDatastore> for PendingTableCreation {
    /// Write the table's first version, register it in the database manifest
    /// and publish it into the live table set.
    async fn apply(self: Box<Self>, datastore: Arc<PivotlakeDatastore>) -> CatalogResult<u64> {
        datastore.finalize_table_creation(*self).await?;
        Ok(0)
    }

    /// A table creation writes nothing before its commit: the log is
    /// initialized by the commit itself, and adopted files were never ours.
    fn discard(self: Box<Self>) {}
}

#[async_trait]
impl CommitAction<PivotlakeDatastore> for PendingTableDrop {
    /// Unregister the table from the database manifest and the live table set.
    async fn apply(self: Box<Self>, datastore: Arc<PivotlakeDatastore>) -> CatalogResult<u64> {
        let changes = datastore.catalog_change_lock.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || {
            let _changes = changes;
            datastore.finalize_table_drop(*self)
        })
        .await
        .map_err(|error| CatalogError::Other(Box::new(error)))??;
        Ok(0)
    }

    /// A table drop writes nothing before its commit.
    fn discard(self: Box<Self>) {}
}

#[async_trait]
impl CommitAction<PivotlakeDatastore> for PendingInsert {
    /// Append every file the INSERT uploaded to its table as one version,
    /// through [`PivotlakeDatastore::commit_to_table`]. The transaction's frozen
    /// snapshot is not the commit base -- it is a read view, and a table it
    /// froze versions ago would lose the compare-and-swap against every INSERT
    /// that committed since. A commit that did not succeed removes the files it
    /// wrote, as a discard does: nothing names them. A commit whose outcome
    /// is unknown may have succeeded, so its files stay.
    async fn apply(self: Box<Self>, datastore: Arc<PivotlakeDatastore>) -> CatalogResult<u64> {
        let uploaded = self.uploaded_files.take();
        if uploaded.is_empty() {
            return Ok(0);
        }
        let files: Vec<TableFile> = uploaded
            .iter()
            .map(|uploaded| {
                let stats = Some(Arc::new(parquet_engine::aggregate_file_stats(
                    &uploaded.row_groups,
                )));
                let entry = FileEntry {
                    file: uploaded.file.clone(),
                    partition: uploaded.partition.clone(),
                    stats,
                    sorted_by: uploaded.sorted_by.clone(),
                };
                TableFile::new(entry, uploaded.row_groups.clone())
            })
            .collect();
        let added = WrittenFiles {
            layout: self.layout,
            files,
        };
        let committed = datastore
            .commit_to_table(self.table_id, &[], added, true)
            .await;
        if let Err(error) = &committed
            && !error.may_have_committed()
        {
            tokio::task::spawn_blocking(move || uploaded.iter().for_each(UploadedFile::delete))
                .await
                .expect("deleting uncommitted files panicked");
        }
        committed?;
        Ok(0)
    }

    /// Delete every file the INSERT uploaded: none is in the log, so no reader
    /// can be holding one.
    fn discard(self: Box<Self>) {
        self.uploaded_files.delete_all();
    }
}

#[async_trait]
impl CommitAction<PivotlakeDatastore> for PendingDelete {
    /// Remove the rows from the table as it stands at the commit, not as
    /// the transaction froze it.
    async fn apply(self: Box<Self>, datastore: Arc<PivotlakeDatastore>) -> CatalogResult<u64> {
        let deleted_rows = datastore
            .delete_from_table(
                self.table_id,
                &self.conditions,
                self.planned_field_ids.as_deref(),
            )
            .await?;
        Ok(deleted_rows)
    }

    /// A delete writes nothing before its commit.
    fn discard(self: Box<Self>) {}
}

#[async_trait]
impl Datastore for PivotlakeDatastore {
    /// Open a transaction: freeze the table set as it stands right now. Every
    /// table the transaction binds resolves from that frozen
    /// [`PivotlakeSnapshot`] (pure in-memory, no I/O), so one query reads one
    /// consistent version of every table regardless of concurrent refreshes or
    /// commits. [`DatastoreTransaction::commit`] persists staged table creations
    /// and files injected by INSERT; rollback or dropping the transaction
    /// discards those pending sets.
    fn begin_transaction(self: Arc<Self>) -> Arc<dyn DatastoreTransaction> {
        PivotlakeDatastore::begin_transaction(self)
    }

    /// The datastore implementation, independent of the object store backing it.
    fn kind(&self) -> &'static str {
        "pivotlake"
    }

    /// The URI this database is rooted at; every table location and file path
    /// it reports is relative to it.
    fn data_path(&self) -> String {
        self.store.location_uri()
    }

    /// Spawn this datastore's configured maintenance onto the ambient runtime:
    /// the compaction actor, a periodic refresh sweep, and (when configured) a
    /// vacuum loop. The compaction actor, the refresh loop and the vacuum loop
    /// each hold an `Arc` clone of the datastore and run until
    /// [`stop`](Self::stop) or [`request_stop`](Self::request_stop) stops
    /// them.
    fn start(self: Arc<Self>) {
        if let Err(error) = self.spawn_maintenance() {
            tracing::warn!(error = %error, "background maintenance not started");
        }
    }

    /// Tell the compaction actor, the refresh loop and the vacuum loop to
    /// stop and wait for each to return: a refresh or a vacuum round in
    /// flight finishes, and the compaction actor waits for its merges in
    /// flight and starts no other. A `COMPACT` cut short or issued afterwards
    /// fails with [`Error::CompacterStopped`].
    async fn stop(&self) {
        self.maintenance_tasks.stop().await;
    }

    /// Tell the compaction actor, the refresh loop and the vacuum loop to
    /// stop, waiting for none. A `COMPACT` issued afterwards fails with
    /// [`Error::CompacterStopped`], as after [`stop`](Self::stop).
    fn request_stop(&self) {
        self.maintenance_tasks.request_stop();
    }
}

/// One transaction's frozen view of the catalog: every table at the version it
/// held when the transaction began. Everything a query does against it
/// (binding, scan selection, late materialize) reads those versions and no
/// later one: from memory for a Delta table, whose version holds every
/// file's row-group metadata, and through the table metadata cache for an
/// Iceberg table, which reads from the store the manifests and footers the
/// cache does not hold.
pub struct PivotlakeSnapshot {
    /// The datastore's schemas and tables as they stood when the transaction
    /// began, so a query resolves both from one frozen view.
    index: DatastoreIndex,
}

impl std::fmt::Debug for PivotlakeSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PivotlakeSnapshot")
            .field("tables", &self.index.table_names().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl PivotlakeSnapshot {
    /// A clone of the table named `name`, or `None` if this snapshot has no such
    /// table. The frozen copy a [`ParquetTableBinding`] captures at bind time, so its
    /// compile resolves the table's file set without any transaction handle.
    pub(crate) fn catalog_table_by_name(
        &self,
        name: &SchemaQualifiedTableName,
    ) -> Option<CatalogTable> {
        self.index.get_table_by_name(name).cloned()
    }

    /// Whether this frozen snapshot defines a schema named `schema`.
    fn contains_schema(&self, schema: &str) -> bool {
        self.index.contains_schema(schema)
    }

    /// The cache revision of `name` in this frozen snapshot. The pivotlake manifest
    /// ID distinguishes table incarnations; the Delta log version distinguishes
    /// every committed snapshot of one incarnation.
    fn table_revision(&self, name: &SchemaQualifiedTableName) -> Option<TableRevision> {
        let table = self.index.get_table_by_name(name)?;
        Some(TableRevision {
            identity: table.id().to_string(),
            version: table.version().to_string(),
        })
    }

    /// Every table in this frozen index, with its pivotlake manifest ID, the
    /// columns it declares and the files it holds at this version.
    fn tables(&self) -> Result<Vec<DatastoreTableMetadata>> {
        self.index
            .named_tables()
            .map(|(name, table)| table.metadata(name))
            .collect()
    }

    /// Whether this snapshot holds a table named `name`; the up-front duplicate
    /// check for `CREATE TABLE`.
    pub(crate) fn contains_table(&self, name: &SchemaQualifiedTableName) -> bool {
        self.index.contains_table(name)
    }
}

/// One schema creation resolved by a transaction and waiting for it to commit.
/// A schema has no content to load, so it is staged as soon as it resolves.
#[derive(Clone)]
struct PendingSchemaCreation {
    name: String,
    /// Whether the statement used `IF NOT EXISTS`, so the commit treats a schema
    /// that appeared since resolution as a success rather than an error.
    if_not_exists: bool,
}

/// One table drop resolved by a transaction and waiting for it to commit.
/// Removal is pure catalog bookkeeping, so it is staged as soon as its
/// dataflow runs.
#[derive(Clone)]
struct PendingTableDrop {
    name: SchemaQualifiedTableName,
    /// Whether the statement used `IF EXISTS`, so the commit treats a table
    /// that vanished since resolution as a success rather than an error.
    if_exists: bool,
}

/// One table creation whose footer metadata has been loaded successfully and is
/// waiting for its transaction to commit it.
pub(crate) struct PendingTableCreation {
    name: SchemaQualifiedTableName,
    id: Uuid,
    location: ObjectPath,
    columns: Vec<planner::catalog::Column>,
    partition_by: Vec<String>,
    sort_by: Vec<String>,
    if_not_exists: bool,
    loaded: Vec<parquet_engine::FileRowGroups>,
}

/// The files one INSERT uploaded, waiting for its transaction to append them to
/// the table in one version. Staged by the statement's upload stage as the
/// dataflow starts; the files arrive on `uploaded_files` as it runs, so a sink
/// that wrote no rows appends nothing. Carries the table's durable id, not its
/// name, so the commit resolves the live table regardless of a rename. Each
/// uploaded file knows the store and the directory it was written into (the
/// table's own, so its path is the one the table names it by), so a discard
/// removes them without the table.
pub(crate) struct PendingInsert {
    pub(crate) table_id: Uuid,
    layout: PartitionLayout,
    pub(crate) uploaded_files: UploadedFiles,
}

/// The rows one DELETE is to remove, waiting for its transaction to commit.
/// Nothing is selected before that, so all it carries is what picks them.
struct PendingDelete {
    table_id: Uuid,
    /// What the statement requires of a row it removes, all of them to be
    /// true; none for every row.
    conditions: Arc<[Expression]>,
    /// The field ids of the version the DELETE was bound to, which say which
    /// columns the conditions read; `None` for a format without them.
    planned_field_ids: Option<Vec<i32>>,
}

/// The [`DatastoreTransaction`] a [`PivotlakeDatastore`] opens: one query's frozen
/// [`PivotlakeSnapshot`] plus the commit actions its statements staged,
/// awaiting commit in the order they were staged.
pub struct PivotlakeTransaction {
    pub(crate) snapshot: Arc<PivotlakeSnapshot>,
    staged: StagedCommit<PivotlakeDatastore>,
    /// The datastore this transaction reads and refreshes.
    datastore: Arc<PivotlakeDatastore>,
}

impl std::fmt::Debug for PivotlakeTransaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PivotlakeTransaction")
            .field("snapshot", &self.snapshot)
            .finish_non_exhaustive()
    }
}

impl PivotlakeTransaction {
    /// [`DatastoreTransaction::bind_table`], typed: the concrete
    /// [`ParquetTableBinding`] instead of the trait object. This is the single
    /// resolution path; the trait impl below only boxes its result (the planner
    /// needs a `Box<dyn BoundTable>`, while a concrete caller wants the
    /// `ParquetTableBinding`, and one function cannot return both). The binding captures
    /// the snapshot's copy of the table and shares this transaction's staging
    /// queue, so it is self-contained.
    pub fn table(
        &self,
        datastore: &str,
        name: &SchemaQualifiedTableName,
    ) -> CatalogResult<Option<ParquetTableBinding>> {
        let Some(table) = self.snapshot.catalog_table_by_name(name) else {
            return Ok(None);
        };
        Ok(Some(ParquetTableBinding::new(
            planner::catalog::TableReference {
                datastore: datastore.to_string(),
                schema: name.schema.clone(),
                table: name.table.clone(),
            },
            BoundCatalogTable::new(table, self.staged.queue()),
            self.datastore.dispatcher.clone(),
        )))
    }
}

#[async_trait]
impl DatastoreTransaction for PivotlakeTransaction {
    fn does_schema_exist(&self, schema: &str) -> CatalogResult<bool> {
        Ok(self.contains_schema(schema))
    }

    fn bind_table(
        &self,
        datastore: &str,
        name: &SchemaQualifiedTableName,
    ) -> CatalogResult<Option<Box<dyn BoundTable>>> {
        Ok(PivotlakeTransaction::table(self, datastore, name)?
            .map(|table| Box::new(table) as Box<dyn BoundTable>))
    }

    fn table_revision(
        &self,
        name: &SchemaQualifiedTableName,
    ) -> CatalogResult<Option<TableRevision>> {
        Ok(self.snapshot.table_revision(name))
    }

    fn tables(&self) -> CatalogResult<Vec<DatastoreTableMetadata>> {
        Ok(self.snapshot.tables()?)
    }

    fn bind_create_table(
        &self,
        request: CreateTableRequest,
    ) -> CatalogResult<Box<dyn TableCreation>> {
        Ok(Box::new(self.bind_create(request)?))
    }

    fn bind_create_schema(
        &self,
        request: CreateSchemaRequest,
    ) -> CatalogResult<Box<dyn SchemaCreation>> {
        Ok(Box::new(self.bind_schema_creation(request)?))
    }

    fn bind_drop_table(&self, request: DropTableRequest) -> CatalogResult<Box<dyn TableDrop>> {
        Ok(Box::new(self.bind_drop(request)?))
    }

    async fn compact(
        &self,
        name: &SchemaQualifiedTableName,
        final_sweep: bool,
    ) -> CatalogResult<u64> {
        let table = self.snapshot.catalog_table_by_name(name).ok_or_else(|| {
            CatalogError::Other(format!("COMPACT: no table named `{name}`").into())
        })?;
        Ok(self
            .datastore
            .compacter()?
            .compact(name.clone(), table.id(), final_sweep)
            .await?)
    }

    async fn vacuum(&self) -> CatalogResult<()> {
        let datastore = self.datastore.clone();
        tokio::spawn(async move {
            datastore.refresh_from_store().await?;
            Vacuumer::new(DEFAULT_VACUUM_POLL, datastore)
                .vacuum_all(vacuum::now_unix_ms())
                .await
        })
        .await
        .map_err(|error| CatalogError::Other(Box::new(error)))??;
        Ok(())
    }

    async fn commit(&self) -> CatalogResult<u64> {
        self.staged.commit().await
    }

    fn rollback(&self) {
        self.staged.rollback();
    }
}

/// A resolved `CREATE SCHEMA` for a [`PivotlakeDatastore`]: the validated creation
/// plus the transaction-owned staging queue it will land in. Compiling it builds
/// a dataflow that stages the creation and emits no rows, so the schema appears
/// on the transaction only once that dataflow runs.
struct PivotlakeSchemaCreation {
    commit_actions: CommitQueue<PivotlakeDatastore>,
    creation: PendingSchemaCreation,
}

impl SchemaCreation for PivotlakeSchemaCreation {
    fn compile(&self, dispatcher: &DataFlowDispatcher) -> CatalogResult<RecordBatchOperatorSpec> {
        Ok(build_staging_spec(
            dispatcher,
            &self.commit_actions,
            self.creation.clone(),
        ))
    }
}

/// A resolved `DROP TABLE` for a [`PivotlakeDatastore`]: the validated drop plus
/// the transaction-owned staging queue it will land in. Compiling it builds a
/// dataflow that stages the drop and emits no rows, so the drop lands on the
/// transaction only once that dataflow runs.
struct PivotlakeTableDrop {
    commit_actions: CommitQueue<PivotlakeDatastore>,
    drop: PendingTableDrop,
}

impl TableDrop for PivotlakeTableDrop {
    fn compile(&self, dispatcher: &DataFlowDispatcher) -> CatalogResult<RecordBatchOperatorSpec> {
        Ok(build_staging_spec(
            dispatcher,
            &self.commit_actions,
            self.drop.clone(),
        ))
    }
}

/// A resolved `CREATE TABLE` for a [`PivotlakeDatastore`]: the validated request, the
/// transaction-owned staging queue, and the located data files, captured at
/// resolution by [`PivotlakeTransaction::bind_create`]. Compiling it builds the
/// dataflow that fetches the files' footers and stages the completed creation
/// for transaction commit.
struct PivotlakeTableCreation {
    commit_actions: CommitQueue<PivotlakeDatastore>,
    files: Vec<DataFile>,
    name: SchemaQualifiedTableName,
    id: Uuid,
    columns: Vec<planner::catalog::Column>,
    location: ObjectPath,
    partition_by: Vec<String>,
    sort_by: Vec<String>,
    /// Whether the statement used `IF NOT EXISTS`, so the commit treats a table
    /// that appeared since resolution as a success rather than an error.
    if_not_exists: bool,
}

impl TableCreation for PivotlakeTableCreation {
    fn compile(&self, dispatcher: &DataFlowDispatcher) -> CatalogResult<RecordBatchOperatorSpec> {
        // The terminal worker only stages the completed creation. Durable writes
        // and live publication happen later in the transaction's blocking commit.
        let commit_actions = self.commit_actions.clone();
        let name = self.name.clone();
        let id = self.id;
        let location = self.location.clone();
        let columns = self.columns.clone();
        let partition_by = self.partition_by.clone();
        let sort_by = self.sort_by.clone();
        let if_not_exists = self.if_not_exists;
        let declared_columns = parquet_engine::TableColumns::by_name(columns.clone());
        Ok(parquet_engine::create_load_and_stage_spec(
            dispatcher,
            &self.files,
            declared_columns,
            move |loaded: Vec<parquet_engine::FileRowGroups>| {
                commit_actions.push(Box::new(PendingTableCreation {
                    name,
                    id,
                    location,
                    columns,
                    partition_by,
                    sort_by,
                    if_not_exists,
                    loaded,
                }));
            },
        ))
    }
}
