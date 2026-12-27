//! A [`catalog::datastore::Datastore`] over the tables of an Iceberg REST
//! catalog: every table the catalog lists is read, and written to by INSERT,
//! COPY, CREATE TABLE and DROP TABLE. The Iceberg tables Pivot keeps in its
//! own directories live in the `pivotlake` datastore; both are built on the
//! `iceberg-tables` crate.
//!
//! The catalog is the only source of table identity: namespaces are the
//! datastore's schemas (single-level namespaces only, as a Pivot schema is one
//! identifier), and a table is what the catalog last reported it to be.
//!
//! # Writing
//!
//! An INSERT writes its Parquet files under the table's data path through
//! Pivot's own store, with the credentials the catalog vends for the table,
//! renewed at every refresh, cut by the table's partition spec (a
//! transform of a column, a day or a bucket, is computed per row and
//! recorded as the file's partition value). The commit is the
//! `iceberg-tables` crate's, the one the pivotlake datastore commits its own
//! Iceberg tables with: an append snapshot is built on the version of the
//! table the statement was bound to, without asking the catalog for the
//! table first, its manifests written through Pivot's stores and small ones
//! merged unless the table's `commit.manifest-merge.enabled` is `false`, and
//! one `updateTable` adds the snapshot and moves `main` onto it, provided
//! `main` still names that version's snapshot; a commit that loses that
//! race has the table refreshed and is built again on the winner.
//! The table's entry in the index is replaced with the table as committed,
//! so the session reads its own writes before the next refresh. CREATE TABLE
//! registers a format version 3 table through the catalog, in one call; the
//! catalog assigns its location. The table declares only types Iceberg has,
//! since other engines share it: a `TINYINT`, `SMALLINT`, `UTINYINT` or
//! `USMALLINT` column is created as, and from then on is, an `INTEGER`, a
//! `UINTEGER` column a `BIGINT`, and a `UBIGINT` column is refused, since
//! Iceberg's `long` does not hold its upper half. DROP TABLE unregisters the
//! table and leaves its files, as `DROP TABLE` without `PURGE` does in every
//! engine.
//!
//! Nothing here maintains a catalog table: compaction, snapshot expiry and
//! vacuum are the catalog's own, since other engines may share the table.
//!
//! A write is refused, naming the reason, where this writer cannot honour the
//! table's shape: a partition field whose key cannot be computed (a source
//! that is not a column, a transform the spec crate cannot evaluate for its
//! type), a format version below 2, a column type Pivot cannot represent.
//!
//! # Freshness
//!
//! The datastore holds the catalog's answer for every table: the load-table
//! response, which is the table's metadata and where it lives. That is fetched
//! whole when the datastore opens and again every refresh interval in the
//! background, the way the pivotlake datastore refreshes its own tables, so a
//! query never waits on the catalog and reads a snapshot at most one interval
//! old. A table created or committed to between refreshes is seen at the next
//! one. What a refresh indexes is small (kilobytes per table): no manifest
//! list, manifest or footer is read for a table no query names.
//!
//! A query that names a table builds it from the table's entry: its
//! manifest list is read over the ring and parsed, and no manifest. The
//! table is the query's own and goes with it; what the query learns of the
//! table stays in the table metadata cache the datastore was opened with
//! (whoever opens the process's datastores makes one for all of them, and
//! the datastore hands it to every table it builds), which a table
//! addresses under a key computed from itself, so every table built for
//! the same table, read the same way, finds it, whichever entry it was
//! built from. A scan selects its files through the parts the data
//! manifests that hold a file of the partitions its filters keep are cut
//! into, by partition and by column, and finds the delete files of those
//! partitions through the parts the delete manifests are cut into, by
//! partition; the parts are held in that cache, so a manifest one query
//! parsed for a partition is parsed by none after it while the cache holds
//! them. A query's binding takes the row groups of
//! the files it selects
//! and keeps them for as long as its plan is kept. A file's footer is read
//! and parsed for the first binding that selects the file, through the
//! entry's store, and the row groups it produced are then held, with that
//! open of the file, in the same cache, where the bindings after it and
//! the table's later versions take them as they are. A refresh enters the
//! table anew, and a query over the new entry finds what the queries
//! before it cached: a manifest the new version still lists answers from
//! the same parts, so only the manifests that joined the manifest list
//! since are parsed, and none when the snapshot is the same. A table
//! created again under the name finds nothing of what was cached before
//! it, and one whose schema, partition spec or sort order changed finds the
//! parts of its manifests and none of its footers. A commit enters the
//! version it produced.
//!
//! Every bind of one query resolves against the same index, so a refresh landing
//! mid-query does not move a table under it.
//!
//! # Reading through the ring
//!
//! A query reads a table through the `iceberg-tables` crate's
//! [`Table`], the same code the pivotlake datastore
//! reads its own Iceberg tables with; this crate supplies the catalog it
//! loads the table's metadata from. Manifest lists and manifests are read as
//! whole objects over the io_uring ring ([`object_storage::load_objects`]),
//! and deletion vectors as their blob's range of its Puffin file, so they
//! pass through the compressed cache and the disk cache exactly as data
//! does: a restarted server finds them on local disk. Position-delete files
//! are Parquet, read by the engine like a data file. Which delete files apply
//! to a data file is decided when a scan is selected, from what the delete
//! manifests list of the file's partition, with no delete file read; the
//! positions a deletion vector or a position-delete file deletes are read
//! by the scan when it reaches a data file they may delete from, and held
//! only while it reads the file's row groups. A position-delete file that
//! may name several data files is read once for each of them. A filtered
//! query reads only the footers of the files whose partition values and
//! column bounds
//! admit its predicates, and of the delete manifests whose partition
//! summaries do, the delete files of the partitions it reads a data file
//! of. Data files are Parquet, read by the same engine that reads
//! every other datastore, with row-group pruning, late materialization and
//! dynamic filters. Columns are matched to each file by Parquet field id, so renamed
//! columns read correctly and a column added after a file was written reads
//! as NULL for that file.
//!
//! Iceberg bounds leave NaNs out, and Parquet bounds may. A filter a NaN may
//! satisfy skips a file by its bounds only where the manifest counts no NaN
//! of the column in it, and a row group by its bounds only where its footer
//! counts none. A row group whose footer has no NaN count is skipped only
//! where the manifest of every file the scan reads counts no NaN of the
//! column.
//!
//! # Credentials
//!
//! Every table load asks the catalog to vend storage credentials
//! (`X-Iceberg-Access-Delegation: vended-credentials`). A catalog that does
//! answers with credentials in the table's storage properties, S3 keys for a
//! table on S3 or an OAuth2 token for one on GCS, and the table's store
//! authenticates its requests with them. They are usually a session's,
//! short-lived, and scoped to the table, so every refresh loads the table
//! again and renews the credentials of its store in place: a query that
//! outlives the ones it started with sends its next request with the new
//! ones. The refresh interval must therefore stay shorter than their
//! lifetime. A catalog that vends nothing for the table's backend leaves the
//! store to the factory the datastore was opened with, the process's own
//! credential policy. Only the flat `s3.*` and `gcs.oauth2.*` forms are read;
//! the per-prefix `storage-credentials` list is not.
//!
//! A table's files are read through one store, the bucket its metadata file
//! is in. The managed catalogs keep a table in one bucket; a table split
//! across buckets is refused rather than read through the wrong store.
//!
//! # What is refused
//!
//! A table is refused, with an error naming the reason, rather than served
//! partially or wrongly: encryption, a snapshot that carries delete files
//! other than deletion vectors and Parquet position-delete files
//! (equality-delete files are not applied), data files that are not Parquet,
//! and a column whose Iceberg
//! type has no Pivot type or whose initial default would require synthesizing
//! values for older files.

mod aws;
mod binding;
pub mod env;
mod rest_catalog;
mod rest_metadata_store;
mod storage;
mod table_ddl;
mod table_store;
/// The object-store test harness, re-exported for this crate's integration
/// tests. Gated behind the `test-support` feature so it never enters a
/// normal build.
#[cfg(feature = "test-support")]
pub mod test_support;
mod write;

pub use crate::aws::AwsSigningScope;
pub use crate::rest_catalog::{IcebergCatalogAuth, IcebergCatalogConfig};
/// The cache [`IcebergDatastore::open`] takes, and its default byte budget.
pub use iceberg_tables::table_metadata_cache::{
    DEFAULT_TABLE_METADATA_CACHE_BYTES, TableMetadataCache,
};

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use catalog::StagedCommit;
use catalog::datastore::{Datastore, DatastoreTableMetadata, DatastoreTransaction};
use dispatch::DataFlowDispatcher;
use iceberg::table::Table as SpecTable;
use iceberg::{Catalog, ErrorKind};
use iceberg_catalog_rest::RestCatalog;
use object_storage::{ExternalStoreFactory, ObjectStore};
use parquet_engine::ParquetTableBinding;
use planner::catalog::{
    BoundTable, CreateTableRequest, DropTableRequest, Error as CatalogError,
    Result as CatalogResult, SchemaQualifiedTableName, TableCreation, TableDrop, TableReference,
    TableRevision,
};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::binding::BoundIcebergTable;
use crate::rest_metadata_store::RestMetadataStore;
use crate::storage::PivotStorageFactory;
use crate::table_ddl::{
    IcebergTableCreation, IcebergTableDrop, PendingTableCreation, PendingTableDrop,
    widen_to_native_columns,
};

use iceberg_tables::table_metadata_cache::TableCacheSlot;
use iceberg_tables::{MetadataFile, MetadataStore, Table, TableLocation, check_partition_terms};

use crate::table_store::{fetch_manifest_list_size, open_table_store, renew_table_store};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Iceberg REST catalog: {0}")]
    Catalog(#[from] Box<iceberg::Error>),
    #[error("table `{table}` could not be indexed at the last refresh: {message}")]
    TableUnavailable { table: String, message: String },
    #[error("table `{0}` already exists")]
    TableExists(String),
    #[error("table `{0}` does not exist")]
    TableNotFound(String),
    #[error("schema `{0}` does not exist")]
    SchemaNotFound(String),
    #[error("`{option}` is not a table option; a catalog table takes no options")]
    UnknownOption { option: String },
    #[error("SORTED BY column `{column}` is not a declared column of the table")]
    UnknownSortColumn { column: String },
    #[error(
        "table `{table}` column `{column}` is declared {declared}, whose values above the signed 64-bit range Iceberg's `long` cannot hold; declare it BIGINT, or DECIMAL(20, 0) for the full unsigned range"
    )]
    UnsignedBigintColumn {
        table: String,
        column: String,
        declared: String,
    },
    #[error(
        "`{location}` is outside `{root}`, the root the table's file IO was opened on; a table's files must all live in one bucket"
    )]
    LocationOutsideRoot { location: String, root: String },
    /// An error from the shared table crate: mapping a schema's field ids
    /// onto the declared columns, locating a file under the table's store.
    #[error(transparent)]
    Tables(#[from] iceberg_tables::Error),
    #[error("table `{table}` metadata object `{path}` is not in the store")]
    MissingMetadataObject { table: String, path: String },
    #[error("the catalog vended an S3 access key without its secret key, or the reverse")]
    IncompleteVendedCredentials,
    #[error(
        "table `{table}` partition spec id changed from {bound} to {current} while the insert ran; its files were cut by the previous spec"
    )]
    PartitionSpecChanged {
        table: String,
        bound: i32,
        current: i32,
    },
    #[error(transparent)]
    Store(#[from] object_storage::StoreError),
    #[error(
        "catalog `{uri}` is served by AWS, which takes only requests signed with AWS keys: {reason}"
    )]
    UnsignableAwsCatalog { uri: String, reason: String },
    #[error(
        "catalog `{uri}` is served by AWS, whose signed requests are sent only over https; write its URI with `https://`"
    )]
    InsecureAwsCatalog { uri: String },
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Whether the commit this error ended may have succeeded. The table may
    /// then reference the files the commit wrote, so none may be deleted.
    pub fn may_have_committed(&self) -> bool {
        matches!(self, Self::Tables(error) if error.may_have_committed())
    }
}

impl From<Error> for CatalogError {
    fn from(error: Error) -> Self {
        CatalogError::Other(Box::new(error))
    }
}

/// The tables of one REST catalog, as the catalog last reported them.
pub struct IcebergDatastore {
    /// The client every refresh and every commit asks the catalog through,
    /// built once: the catalog is the source of truth for what exists and
    /// where each table's current metadata lives, and the client's OAuth2
    /// token, when it has one, is renewed by its own session before it
    /// expires. The file IO of every table it loads goes over the stores
    /// `store_factory` opens or the credentials the catalog vended.
    catalog: Arc<RestCatalog>,
    /// The catalog as the keeper of its tables' metadata versions: the one
    /// store every table this datastore loads refreshes from and commits
    /// through.
    metadata_store: Arc<dyn MetadataStore>,
    /// The catalog's URI, which stands in for a data path: every file location
    /// a table reports is absolute.
    catalog_uri: String,
    /// Opens the object store a table's files live in (a bucket, the local
    /// filesystem), applying the process's credential policy. Each refresh
    /// opens every table's store through it, so credentials are resolved every
    /// interval rather than pinned for the process, and the catalog's vended
    /// credentials take its place for a table it vended for.
    store_factory: Arc<dyn ExternalStoreFactory>,
    /// The worker pool a table's metadata (manifest list, manifests, footers)
    /// is read through when it loads. Held by the datastore because a resolve
    /// drives its own dataflows, with no dispatcher passed in.
    dispatcher: DataFlowDispatcher,
    /// The cache every table this datastore builds keeps its footers and
    /// the parts of its manifests in, under the table's UUID. Whoever
    /// opened the datastore made it, and may have handed it to other
    /// datastores too.
    table_metadata_cache: Arc<TableMetadataCache>,
    /// The catalog's schemas and tables as of the last refresh: what every
    /// bind resolves against. Replaced whole by each refresh; a query holds
    /// the `Arc` it started with, so a refresh never moves a table under a
    /// query in flight.
    index: RwLock<Arc<DatastoreIndex>>,
    /// How often the background refresh asks the catalog again.
    refresh_interval: Duration,
    /// Whether the refresh task has been told to stop. Once true it stays
    /// so, and a task [`start`](Datastore::start) spawns from then on ends
    /// before its first refresh.
    stop_requested: watch::Sender<bool>,
    /// The refresh task [`start`](Datastore::start) spawned, until
    /// [`stop`](Datastore::stop) takes it to wait for it.
    refresh_task: Mutex<Option<JoinHandle<()>>>,
}

/// The datastore's index, built from one answer of the catalog and shaped as
/// the catalog is: its schemas (the catalog's top-level namespaces), each
/// holding its tables by name.
#[derive(Clone, Default)]
struct DatastoreIndex {
    schemas: HashMap<String, SchemaEntry>,
}

impl DatastoreIndex {
    /// The entry of the table `name`, or `None` when the catalog listed no
    /// such schema or table.
    fn table_entry(&self, name: &SchemaQualifiedTableName) -> Option<&Result<TableEntry, String>> {
        self.schemas.get(&name.schema)?.tables.get(&name.table)
    }

    /// Whether the catalog lists the table `name`, loadable or not.
    fn contains_table(&self, name: &SchemaQualifiedTableName) -> bool {
        self.table_entry(name).is_some()
    }
}

/// One schema's tables. A table the catalog listed but that could not be
/// indexed (it would not load, or its manifest list could not be sized) is
/// entered with the reason, so a query over it reports that reason rather
/// than "no such table".
#[derive(Clone, Default)]
struct SchemaEntry {
    tables: HashMap<String, Result<TableEntry, String>>,
}

/// One table's entry in the index: the table's metadata and where it is, as
/// the catalog last answered or as a commit of this process left it, with
/// what building the table needs that the answer does not say: the store
/// its files are read through, signing with the credentials the catalog
/// vended, and the size of the current snapshot's manifest list.
#[derive(Clone)]
struct TableEntry {
    metadata_file: MetadataFile,
    /// Opened on the root of the table's metadata location: when this
    /// version was entered, or for an earlier entry of the table, its keys
    /// renewed at every refresh since.
    store: Arc<dyn ObjectStore>,
    /// Iceberg names the manifest list without a length, and a ring read needs
    /// one, so the store is asked once, at refresh, and the answer kept here
    /// rather than asked again by every query. Ugly, but off the query path.
    /// `None` for a table with no current snapshot.
    manifest_list_size: Option<u64>,
}

/// Two entries hold different tables under the same name, one dropped and
/// another created, so their versions are not ordered against each other.
#[derive(Debug, PartialEq, Eq)]
struct DifferentTable;

impl TableEntry {
    /// The entry of `table`, the version a commit of this process just
    /// produced or built on: read through its store, with the size of its
    /// manifest list as the load of that version read it.
    fn of_version(table: &Table) -> Self {
        Self {
            metadata_file: table.metadata_file().as_ref().clone(),
            store: Arc::clone(table.location().store()),
            manifest_list_size: table.manifest_list_size(),
        }
    }

    /// Where this entry's version stands against `other`'s, by
    /// [`version`](Self::version): a later commit is greater, as is a
    /// metadata change on top of the same commit.
    fn compare_version(&self, other: &TableEntry) -> Result<Ordering, DifferentTable> {
        if self.metadata_file.metadata.uuid() != other.metadata_file.metadata.uuid() {
            return Err(DifferentTable);
        }
        Ok(self.version().cmp(&other.version()))
    }

    fn manifest_list_path(&self) -> Option<&str> {
        self.metadata_file
            .metadata
            .current_snapshot()
            .map(|snapshot| snapshot.manifest_list())
    }

    /// Where this entry's version stands among the table's, which orders two
    /// answers of the catalog about it: a later commit has a higher sequence
    /// number, and a metadata change without a commit a later update time.
    fn version(&self) -> (i64, i64) {
        (
            self.metadata_file.metadata.last_sequence_number(),
            self.metadata_file.metadata.last_updated_ms(),
        )
    }
}

impl std::fmt::Debug for IcebergDatastore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcebergDatastore")
            .field("catalog_uri", &self.catalog_uri)
            .finish_non_exhaustive()
    }
}

impl IcebergDatastore {
    /// Open the datastore over the catalog `config` describes, fetching every
    /// table it holds; a catalog that cannot be reached fails the open, as a
    /// store that cannot be read fails a pivotlake datastore's.
    /// `store_factory` opens the object stores the tables' files live in, so
    /// their credentials follow the same policy as every other datastore's;
    /// `refresh_interval` is how often the catalog is asked again once
    /// [`start`](Datastore::start) is called. `table_metadata_cache` is the
    /// cache the caller made for the Iceberg tables of every datastore it
    /// opens: what a query reads of this catalog's tables is kept in it.
    pub async fn open(
        config: &IcebergCatalogConfig,
        store_factory: Arc<dyn ExternalStoreFactory>,
        dispatcher: &DataFlowDispatcher,
        refresh_interval: Duration,
        table_metadata_cache: Arc<TableMetadataCache>,
    ) -> Result<Arc<Self>> {
        let file_io_factory = Arc::new(PivotStorageFactory::new(store_factory.clone()));
        let catalog = Arc::new(config.build_client(file_io_factory).await?);
        let datastore = Self {
            metadata_store: Arc::new(RestMetadataStore::new(catalog.clone())),
            catalog,
            catalog_uri: config.uri.clone(),
            store_factory,
            dispatcher: dispatcher.clone(),
            table_metadata_cache,
            index: RwLock::new(Arc::new(DatastoreIndex::default())),
            refresh_interval,
            stop_requested: watch::Sender::new(false),
            refresh_task: Mutex::new(None),
        };
        datastore.refresh().await?;
        Ok(Arc::new(datastore))
    }

    /// Ask the catalog for everything it holds and replace the index with the
    /// answer. A failure leaves the index as it was. A table this process
    /// committed to while the answer was in flight keeps the committed
    /// version, which is later than the answer's.
    pub async fn refresh(&self) -> Result<()> {
        let mut fetched = self.fetch_index().await?;
        let mut index = self.index.write().unwrap();
        for (schema, held_schema) in &index.schemas {
            let Some(fetched_schema) = fetched.schemas.get_mut(schema) else {
                continue;
            };
            for (table, held_entry) in &held_schema.tables {
                let (Ok(held_entry), Some(Ok(fetched_entry))) =
                    (held_entry, fetched_schema.tables.get_mut(table))
                else {
                    continue;
                };
                match held_entry.compare_version(fetched_entry) {
                    Ok(Ordering::Greater) => *fetched_entry = held_entry.clone(),
                    Ok(Ordering::Less | Ordering::Equal) => {}
                    Err(DifferentTable) => {
                        tracing::info!(%schema, %table, "the table was dropped and created again");
                    }
                }
            }
        }
        *index = Arc::new(fetched);
        Ok(())
    }

    /// Replace the table `name`'s entry with `entry`, the version a commit
    /// just produced or loaded to build on, so the next query sees it before
    /// the next refresh. An entry no older than `entry` stays.
    pub(crate) fn publish_entry(&self, name: &SchemaQualifiedTableName, entry: TableEntry) {
        let mut index = self.index.write().unwrap();
        let held = index.table_entry(name).and_then(|held| held.as_ref().ok());
        if held.is_some_and(|held| held.compare_version(&entry) != Ok(Ordering::Less)) {
            return;
        }
        let mut updated = (**index).clone();
        updated
            .schemas
            .entry(name.schema.clone())
            .or_default()
            .tables
            .insert(name.table.clone(), Ok(entry));
        *index = Arc::new(updated);
    }

    /// The index as the catalog would have it now: a schema per top-level
    /// namespace, and every table of theirs. Namespaces nested below the top
    /// level are not schemas of this datastore and are not listed.
    async fn fetch_index(&self) -> Result<DatastoreIndex> {
        let previous = self.index();
        let mut index = DatastoreIndex::default();
        let namespaces = self.catalog.list_namespaces(None).await.map_err(Box::new)?;
        for namespace in namespaces {
            let listed = self
                .catalog
                .list_tables(&namespace)
                .await
                .map_err(Box::new)?;
            // Listed under no parent, the namespace is a top-level one: a
            // single identifier, which is its schema name.
            let schema = namespace
                .inner()
                .pop()
                .expect("a namespace has at least one level");
            let mut tables = HashMap::new();
            for ident in listed {
                let name = SchemaQualifiedTableName::new(schema.clone(), ident.name.clone());
                let entry = match self.catalog.load_table(&ident).await {
                    Ok(table) => {
                        // Opening a store and looking up the manifest list size can block.
                        let previous = previous.table_entry(&name).cloned();
                        let factory = Arc::clone(&self.store_factory);
                        tokio::task::spawn_blocking(move || {
                            Self::build_table_entry(&*factory, &name, table, previous.as_ref())
                        })
                        .await
                        .expect("building the Iceberg table entry panicked")
                        .map_err(|error| error.to_string())
                    }
                    // A table dropped between the listing and its load is
                    // simply not there any more.
                    Err(error)
                        if matches!(
                            error.kind(),
                            ErrorKind::TableNotFound | ErrorKind::NamespaceNotFound
                        ) =>
                    {
                        continue;
                    }
                    // A table the catalog lists but will not hand over (a
                    // permission it lacks; a view it lists among tables) is
                    // entered with the catalog's reason, so a query naming it
                    // reports that rather than "no such table", and so it
                    // does not keep every other table from refreshing.
                    Err(error) => {
                        tracing::warn!(
                            table = %name,
                            error = %error,
                            "a table the catalog lists could not be loaded from it"
                        );
                        Err(error.to_string())
                    }
                };
                tables.insert(ident.name, entry);
            }
            index.schemas.insert(schema, SchemaEntry { tables });
        }
        Ok(index)
    }

    /// `table`'s entry: with its store, `previous`'s renewed with the
    /// credentials the catalog just vended when it takes them, else opened
    /// now; and its manifest list's size, the one `previous` learned when
    /// the snapshot is the one it entered, else asked of the store now.
    /// `previous`, the entry held under the table's name, counts only when
    /// it is this table's: one dropped and created again under the name is
    /// another table, whose credentials the store of the first is not given,
    /// so a query still reading the first keeps the ones it has.
    /// Nothing of the table is read.
    fn build_table_entry(
        store_factory: &dyn ExternalStoreFactory,
        name: &SchemaQualifiedTableName,
        table: SpecTable,
        previous: Option<&Result<TableEntry, String>>,
    ) -> Result<TableEntry> {
        let metadata_file = MetadataFile::try_from(&table)?;
        let previous = previous
            .and_then(|previous| previous.as_ref().ok())
            .filter(|previous| {
                previous.metadata_file.metadata.uuid() == metadata_file.metadata.uuid()
            });
        let storage_properties = table.file_io().config().props();
        let store = match previous {
            Some(previous)
                if renew_table_store(
                    &*previous.store,
                    storage_properties,
                    &metadata_file.location,
                )? =>
            {
                Arc::clone(&previous.store)
            }
            _ => open_table_store(storage_properties, &metadata_file.location, store_factory)?,
        };
        let path = table
            .metadata()
            .current_snapshot()
            .map(|snapshot| snapshot.manifest_list());
        let unchanged =
            previous.filter(|previous| path.is_some() && previous.manifest_list_path() == path);
        let manifest_list_size = match unchanged.and_then(|previous| previous.manifest_list_size) {
            Some(size) => Some(size),
            None => fetch_manifest_list_size(name, &metadata_file, &*store)?,
        };
        Ok(TableEntry {
            metadata_file,
            store,
            manifest_list_size,
        })
    }

    /// The index as of now: the `Arc` a query pins for its lifetime, so the
    /// refresh's swap moves nothing under it.
    fn index(&self) -> Arc<DatastoreIndex> {
        self.index.read().unwrap().clone()
    }

    /// The table `name` as `index` has it, its schema being the namespace,
    /// built for the caller; or `None` when the catalog listed no such
    /// table. Every table built for it, from this entry or from another of
    /// the table read the same way, finds in the datastore's cache the
    /// partitions the others indexed: an index is brought to this version
    /// by the manifests that joined and left the manifest list, and only
    /// those are read.
    fn load_table(
        &self,
        index: &DatastoreIndex,
        name: &SchemaQualifiedTableName,
    ) -> Result<Option<Arc<Table>>> {
        let Some(entry) = index.table_entry(name) else {
            return Ok(None);
        };
        let entry = entry.as_ref().map_err(|message| Error::TableUnavailable {
            table: name.to_string(),
            message: message.clone(),
        })?;
        let table = self.load_entry(name, entry)?;
        Ok(Some(Arc::new(table)))
    }

    /// The table `name` at the version `entry` holds: its manifest list is
    /// read, over the ring when its size is known, and parsed under the
    /// entry's metadata.
    fn load_entry(&self, name: &SchemaQualifiedTableName, entry: &TableEntry) -> Result<Table> {
        let location =
            TableLocation::of_catalog_table(name, Arc::clone(&entry.store), &entry.metadata_file)?;
        let loaded = Table::at(
            &self.dispatcher,
            Arc::clone(&self.metadata_store),
            location,
            name,
            TableCacheSlot {
                cache: Arc::clone(&self.table_metadata_cache),
                table_id: entry.metadata_file.metadata.uuid(),
            },
            entry.metadata_file.clone(),
            entry.manifest_list_size,
        )?;
        Ok(loaded)
    }

    /// Every table `index` has that the catalog handed over. A table the
    /// catalog lists but would not hand over (Unity Catalog lists its
    /// `information_schema` views, which are not Iceberg tables) is not
    /// served, so it is not listed; a query naming it reports why.
    fn load_all_tables(&self, index: &DatastoreIndex) -> Result<Vec<Table>> {
        let mut tables = Vec::new();
        for (schema, schema_entry) in &index.schemas {
            for (table, entry) in &schema_entry.tables {
                let Ok(entry) = entry else {
                    continue;
                };
                let name = SchemaQualifiedTableName::new(schema.clone(), table.clone());
                tables.push(self.load_entry(&name, entry)?);
            }
        }
        Ok(tables)
    }
}

#[async_trait]
impl Datastore for IcebergDatastore {
    fn begin_transaction(self: Arc<Self>) -> Arc<dyn DatastoreTransaction> {
        let index = self.index();
        Arc::new(IcebergTransaction {
            staged: StagedCommit::new(self.clone()),
            datastore: self,
            index,
            loaded_tables: Mutex::new(HashMap::new()),
        })
    }

    fn kind(&self) -> &'static str {
        "iceberg"
    }

    /// The catalog's URI: every file path a table reports is a full location
    /// of its own, since Iceberg names files absolutely.
    fn data_path(&self) -> String {
        self.catalog_uri.clone()
    }

    /// Refresh the index every `refresh_interval`, on the ambient runtime. A
    /// refresh that fails is logged and the index kept, so an unreachable
    /// catalog degrades to stale tables rather than none.
    ///
    /// The task holds the datastore and runs until [`stop`](Self::stop) or
    /// [`request_stop`](Self::request_stop) ends it.
    fn start(self: Arc<Self>) {
        // Held from before the task is spawned until it is stored, so a
        // concurrent stop finds the task to wait for.
        let mut refresh_task = self.refresh_task.lock().unwrap();
        let mut stop_requested = self.stop_requested.subscribe();
        let datastore = Arc::clone(&self);
        let interval = self.refresh_interval;
        *refresh_task = Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // The catalog was just fetched at open, so skip the interval's
            // immediate first tick and refresh one full interval from now.
            tick.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = stop_requested.wait_for(|requested| *requested) => return,
                    _ = tick.tick() => {}
                }
                // A panic in one refresh must not stop future sweeps.
                let refreshing = Arc::clone(&datastore);
                match tokio::spawn(async move { refreshing.refresh().await }).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => tracing::warn!(%error, "Iceberg catalog refresh failed"),
                    Err(error) => tracing::warn!(%error, "Iceberg catalog refresh panicked"),
                }
            }
        }));
    }

    /// Tell the refresh task to stop and wait for it to return: a refresh in
    /// flight finishes first. A second call finds no task to wait for.
    async fn stop(&self) {
        self.stop_requested.send_replace(true);
        let refresh_task = self.refresh_task.lock().unwrap().take();
        if let Some(refresh_task) = refresh_task
            && let Err(error) = refresh_task.await
        {
            tracing::warn!(error = %error, "Iceberg catalog refresh task panicked");
        }
    }

    /// Tell the refresh task to stop, waiting for nothing.
    fn request_stop(&self) {
        self.stop_requested.send_replace(true);
    }
}

/// One query's view of the catalog: the index as it was when the query began,
/// which every schema check and bind of the query resolves against, so a
/// refresh landing mid-query moves nothing under it. A table is built the
/// first time the query touches it, from its entry in that index, and held
/// for the query's lifetime, so its manifest list is read once however many
/// times the query binds it, and a plan's scan and its late materialize see
/// the same table.
///
/// What the query writes is staged on the transaction as commit actions
/// (the files an INSERT uploaded, the tables it created or dropped) and
/// is applied at commit, in the order it was staged.
pub struct IcebergTransaction {
    datastore: Arc<IcebergDatastore>,
    index: Arc<DatastoreIndex>,
    loaded_tables: Mutex<HashMap<SchemaQualifiedTableName, Option<Arc<Table>>>>,
    staged: StagedCommit<IcebergDatastore>,
}

impl std::fmt::Debug for IcebergTransaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcebergTransaction")
            .field("datastore", &self.datastore)
            .finish_non_exhaustive()
    }
}

impl IcebergTransaction {
    fn resolve_table(&self, name: &SchemaQualifiedTableName) -> Result<Option<Arc<Table>>> {
        if let Some(table) = self.loaded_tables.lock().unwrap().get(name) {
            return Ok(table.clone());
        }
        let table = self.datastore.load_table(&self.index, name)?;
        self.loaded_tables
            .lock()
            .unwrap()
            .insert(name.clone(), table.clone());
        Ok(table)
    }
}

#[async_trait]
impl DatastoreTransaction for IcebergTransaction {
    /// Whether the catalog had a top-level namespace named `schema` when the
    /// query began.
    fn does_schema_exist(&self, schema: &str) -> CatalogResult<bool> {
        Ok(self.index.schemas.contains_key(schema))
    }

    fn bind_table(
        &self,
        datastore: &str,
        name: &SchemaQualifiedTableName,
    ) -> CatalogResult<Option<Box<dyn BoundTable>>> {
        let Some(table) = self.resolve_table(name)? else {
            return Ok(None);
        };
        let reference = TableReference {
            datastore: datastore.to_string(),
            schema: name.schema.clone(),
            table: name.table.clone(),
        };
        Ok(Some(Box::new(ParquetTableBinding::new(
            reference,
            BoundIcebergTable::new(table, self.staged.queue()),
            self.datastore.dispatcher.clone(),
        ))))
    }

    /// Resolve a `CREATE TABLE` against the catalog as the query sees it: the
    /// statement must give no option, the namespace must exist, the name
    /// must be free unless `IF NOT EXISTS`, each `PARTITIONED BY` term must
    /// be a column or a transform of one that an INSERT can compute, and
    /// each `SORTED BY` column must be a declared column. The columns are
    /// resolved to the types the table will declare them with, which are
    /// the ones the partition terms are checked against.
    fn bind_create_table(
        &self,
        request: CreateTableRequest,
    ) -> CatalogResult<Box<dyn TableCreation>> {
        let name = request.schema_qualified_name();
        // A catalog assigns the table's location, and adopting files is not
        // offered, so a catalog table takes no option.
        if let Some(option) = request.options.keys().min() {
            return Err(Error::UnknownOption {
                option: option.clone(),
            }
            .into());
        }
        if !self.index.schemas.contains_key(&name.schema) {
            return Err(Error::SchemaNotFound(name.schema).into());
        }
        if !request.if_not_exists && self.index.contains_table(&name) {
            return Err(Error::TableExists(name.to_string()).into());
        }
        if let Some(column) = request.find_undeclared_sort_column() {
            return Err(Error::UnknownSortColumn {
                column: column.to_string(),
            }
            .into());
        }
        let columns = widen_to_native_columns(&name.to_string(), request.columns)?;
        check_partition_terms(&name.to_string(), &columns, &request.partitioned_by)
            .map_err(Error::from)?;
        Ok(Box::new(IcebergTableCreation {
            commit_actions: self.staged.queue(),
            creation: PendingTableCreation {
                name,
                columns,
                partition_by: request.partitioned_by,
                sort_by: request.sorted_by,
                if_not_exists: request.if_not_exists,
            },
        }))
    }

    fn bind_drop_table(&self, request: DropTableRequest) -> CatalogResult<Box<dyn TableDrop>> {
        let name = request.schema_qualified_name();
        if !request.if_exists {
            if !self.index.schemas.contains_key(&name.schema) {
                return Err(Error::SchemaNotFound(name.schema).into());
            }
            if !self.index.contains_table(&name) {
                return Err(Error::TableNotFound(name.to_string()).into());
            }
        }
        Ok(Box::new(IcebergTableDrop {
            commit_actions: self.staged.queue(),
            drop: PendingTableDrop {
                name,
                if_exists: request.if_exists,
            },
        }))
    }

    /// Apply staged changes in order. A read-only transaction finishes inline.
    async fn commit(&self) -> CatalogResult<u64> {
        self.staged.commit().await
    }

    fn rollback(&self) {
        self.staged.rollback();
    }

    fn table_revision(
        &self,
        name: &SchemaQualifiedTableName,
    ) -> CatalogResult<Option<TableRevision>> {
        Ok(self.resolve_table(name)?.map(|table| table.revision()))
    }

    fn tables(&self) -> CatalogResult<Vec<DatastoreTableMetadata>> {
        let described = self
            .datastore
            .load_all_tables(&self.index)?
            .iter()
            .map(|table| {
                let name_file =
                    |path: &object_storage::ObjectPath| table.location().build_uri_for_path(path);
                Ok(table.describe(table.name().clone(), table.uuid().to_string(), &name_file)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(described)
    }
}
