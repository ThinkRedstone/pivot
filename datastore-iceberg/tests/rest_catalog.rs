//! End-to-end tests against a real Iceberg REST catalog: the
//! `apache/iceberg-rest-fixture` image, storing its tables in the MinIO the
//! object-storage harness starts, both in Docker. Tables are written through
//! the iceberg crate's own writer and read back through a Pivot catalog and
//! planner, exactly as a query would; what a Pivot `INSERT` writes is read
//! back through the iceberg crate's own scan. Every test skips when Docker is
//! not reachable, like the other object-store tests.

mod support;
use support::ReadLog;

use std::collections::{BTreeSet, HashMap};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float64Type, Int64Type};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, Scalar, StringArray,
    TimestampMicrosecondArray, new_null_array,
};
use catalog::metastore::{DEFAULT_USER_NAME, Metastore, UserAuth};
use catalog::{Datastore, PivotCatalog};
use datastore_iceberg::{IcebergCatalogConfig, IcebergDatastore};
use dispatch::{DataFlowDispatcher, Dispatch};
use futures::TryStreamExt;
use iceberg::arrow::schema_to_arrow_schema;
use iceberg::expr::{Predicate, Reference};
use iceberg::spec::{
    DataFile, DataFileFormat, Datum, FormatVersion, ListType, Literal, Manifest,
    ManifestContentType, ManifestList, ManifestListWriter, ManifestWriterBuilder, MapType,
    NestedField, NestedFieldRef, NullOrder, Operation, PartitionKey, PrimitiveLiteral,
    PrimitiveType, Schema, Snapshot, SnapshotReference, SnapshotRetention, SortDirection,
    SortField, SortOrder, Struct, StructType, Summary, Transform, Type, UnboundPartitionSpec,
    VariantType,
};
use iceberg::table::Table as SpecTable;
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::transform::create_transform_function;
use iceberg::writer::base_writer::data_file_writer::DataFileWriterBuilder;
use iceberg::writer::file_writer::ParquetWriterBuilder;
use iceberg::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use iceberg::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use iceberg::writer::{IcebergWriter, IcebergWriterBuilder};
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation, TableIdent, TableUpdate};
use iceberg_catalog_rest::{RestCatalog, RestCatalogBuilder};
use iceberg_storage_opendal::OpenDalStorageFactory;
use iceberg_tables::table_metadata_cache::{
    DEFAULT_TABLE_METADATA_CACHE_BYTES, TableMetadataCache,
};
use object_storage::{
    AmbientExternalStoreFactory, ExternalStoreFactory, ObjectStore, StoreError, test_support,
};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use planner::Planner;
use planner::catalog::{BoundTable, CatalogTransaction, SchemaQualifiedTableName};
use planner::expression::{Compare, CompareType, Expression, Ref};
use testcontainers::core::{
    CmdWaitFor, ContainerPort, ExecCommand, Host, IntoContainerPort, Mount, WaitFor,
};
use testcontainers::runners::SyncRunner;
use testcontainers::{Container, GenericImage, ImageExt};

/// The name the Pivot catalog serves the REST catalog's tables under.
const DATASTORE: &str = "lake";
/// The bucket the object-storage harness creates, which the fixture stores
/// its warehouse in.
const WAREHOUSE: &str = "s3://pivot-it/iceberg-warehouse";
/// How often the datastore under test asks the catalog again: short, so a
/// test that commits after opening waits little for the commit to be seen.
const REFRESH_INTERVAL: Duration = Duration::from_millis(200);
/// How long a test waits for a refresh to show a change before giving up.
const REFRESH_TIMEOUT: Duration = Duration::from_secs(15);
/// The Spark that writes what the iceberg crate's writer cannot, and the
/// Iceberg it loads; the Spark major and Scala version are in the
/// runtime's name.
const SPARK_IMAGE_TAG: &str = "3.5.9";
const ICEBERG_VERSION: &str = "1.10.1";
/// The Docker volume Spark's Maven downloads are kept in between runs.
const SPARK_IVY_VOLUME: &str = "pivot-tests-spark-ivy";

/// The REST fixture, the writer's view of it, and the pool the reads run on.
/// One per test binary. Tests serialize their use of the catalog because a
/// refresh or system-table listing observes every test's namespaces.
struct Harness {
    _fixture: Container<GenericImage>,
    catalog_uri: String,
    writer: RestCatalog,
    runtime: tokio::runtime::Runtime,
    dispatch: Dispatch,
}

/// Stop background refreshes when a test releases its catalog.
struct TestCatalog {
    catalog: PivotCatalog,
    /// The runtime the refresh task runs on.
    runtime: tokio::runtime::Handle,
}

impl Deref for TestCatalog {
    type Target = PivotCatalog;

    fn deref(&self) -> &Self::Target {
        &self.catalog
    }
}

impl Drop for TestCatalog {
    fn drop(&mut self) {
        self.runtime.block_on(self.catalog.stop());
    }
}

fn harness() -> Option<MutexGuard<'static, Harness>> {
    static HARNESS: OnceLock<Option<Mutex<Harness>>> = OnceLock::new();
    HARNESS
        .get_or_init(|| start().map(Mutex::new))
        .as_ref()
        .map(|harness| {
            harness
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        })
}

/// Bring the fixture up against the harness's MinIO, or `None` (with a note)
/// when Docker is not available, so the tests skip rather than fail.
fn start() -> Option<Harness> {
    let Some(_backend) = test_support::s3("iceberg-harness") else {
        eprintln!("[rest_catalog] skipping: MinIO unavailable");
        return None;
    };
    // The harness points the process's `AWS_*` variables at MinIO; the fixture
    // reaches the same endpoint through the Docker host gateway.
    let s3_endpoint = std::env::var("AWS_ENDPOINT_URL").expect("the S3 harness sets its endpoint");
    let access_key = std::env::var("AWS_ACCESS_KEY_ID").unwrap();
    let secret_key = std::env::var("AWS_SECRET_ACCESS_KEY").unwrap();
    let region = std::env::var("AWS_REGION").unwrap();
    let minio_port = url::Url::parse(&s3_endpoint)
        .unwrap()
        .port()
        .expect("the harness endpoint names its port");

    let fixture = GenericImage::new("apache/iceberg-rest-fixture", "1.9.1")
        .with_exposed_port(ContainerPort::Tcp(8181))
        .with_wait_for(WaitFor::message_on_stderr("Started Server@"))
        // The fixture's connection pool needs a database shared by connections.
        .with_env_var("CATALOG_URI", "jdbc:sqlite:/tmp/iceberg-catalog.db")
        .with_env_var("CATALOG_WAREHOUSE", WAREHOUSE)
        .with_env_var("CATALOG_IO__IMPL", "org.apache.iceberg.aws.s3.S3FileIO")
        .with_env_var(
            "CATALOG_S3_ENDPOINT",
            format!("http://host.docker.internal:{minio_port}"),
        )
        .with_env_var("CATALOG_S3_PATH__STYLE__ACCESS", "true")
        .with_env_var("AWS_ACCESS_KEY_ID", &access_key)
        .with_env_var("AWS_SECRET_ACCESS_KEY", &secret_key)
        .with_env_var("AWS_REGION", &region)
        .with_host("host.docker.internal", Host::HostGateway);
    let fixture = fixture.start().expect("start the Iceberg REST fixture");
    let port = fixture.get_host_port_ipv4(8181.tcp()).unwrap();
    let catalog_uri = format!("http://localhost:{port}");
    wait_for_catalog(&catalog_uri);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let writer = runtime
        .block_on(async {
            RestCatalogBuilder::default()
                .with_storage_factory(Arc::new(OpenDalStorageFactory::S3 {
                    customized_credential_load: None,
                }))
                .load(
                    "writer",
                    HashMap::from([
                        ("uri".to_string(), catalog_uri.clone()),
                        ("s3.endpoint".to_string(), s3_endpoint),
                        ("s3.access-key-id".to_string(), access_key),
                        ("s3.secret-access-key".to_string(), secret_key),
                        ("s3.region".to_string(), region),
                        ("s3.path-style-access".to_string(), "true".to_string()),
                    ]),
                )
                .await
        })
        .expect("build the writer catalog");
    Some(Harness {
        _fixture: fixture,
        catalog_uri,
        writer,
        runtime,
        dispatch: Dispatch::spin_up(2, 64, None),
    })
}

/// Poll the catalog's config endpoint until it answers: the container's log
/// says it started a moment before it accepts requests.
fn wait_for_catalog(uri: &str) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if ureq::get(&format!("{uri}/v1/config")).call().is_ok() {
            return;
        }
        assert!(Instant::now() < deadline, "the REST catalog never answered");
        std::thread::sleep(Duration::from_millis(250));
    }
}

impl Harness {
    fn dispatcher(&self) -> &DataFlowDispatcher {
        self.dispatch.dispatcher()
    }

    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        self.runtime.block_on(future)
    }

    /// A namespace of the test's own, with one table created in it.
    fn namespace(&self, name: &str, table: &str, schema: Schema) -> NamespaceIdent {
        let namespace = NamespaceIdent::new(name.to_string());
        self.block_on(self.writer.create_namespace(&namespace, HashMap::new()))
            .expect("create namespace");
        self.create_table(&namespace, table, schema);
        namespace
    }

    fn create_table(&self, namespace: &NamespaceIdent, table: &str, schema: Schema) {
        let creation = TableCreation::builder()
            .name(table.to_string())
            .schema(schema)
            .build();
        self.block_on(self.writer.create_table(namespace, creation))
            .expect("create table");
    }

    /// A namespace of the test's own, with the table `creation` describes
    /// created in it.
    fn namespace_for(&self, name: &str, creation: TableCreation) -> NamespaceIdent {
        let namespace = NamespaceIdent::new(name.to_string());
        self.block_on(self.writer.create_namespace(&namespace, HashMap::new()))
            .expect("create namespace");
        self.block_on(self.writer.create_table(&namespace, creation))
            .expect("create table");
        namespace
    }

    /// A namespace of the test's own with one table of Iceberg format
    /// version 3.
    fn v3_namespace(&self, name: &str, table: &str, schema: Schema) -> NamespaceIdent {
        let namespace = NamespaceIdent::new(name.to_string());
        self.block_on(self.writer.create_namespace(&namespace, HashMap::new()))
            .expect("create namespace");
        let creation = TableCreation::builder()
            .name(table.to_string())
            .schema(schema)
            .properties(HashMap::from([(
                "format-version".to_string(),
                "3".to_string(),
            )]))
            .build();
        self.block_on(self.writer.create_table(&namespace, creation))
            .expect("create table");
        namespace
    }

    /// A namespace of the test's own with one table, partitioned by
    /// `transform` of the field `partition_field_id`, the partition field
    /// named `partition_name`.
    fn partitioned_namespace(
        &self,
        name: &str,
        table: &str,
        schema: Schema,
        partition_field_id: i32,
        partition_name: &str,
        transform: Transform,
    ) -> NamespaceIdent {
        let namespace = NamespaceIdent::new(name.to_string());
        self.block_on(self.writer.create_namespace(&namespace, HashMap::new()))
            .expect("create namespace");
        let spec = UnboundPartitionSpec::builder()
            .with_spec_id(0)
            .add_partition_field(partition_field_id, partition_name, transform)
            .unwrap()
            .build();
        let creation = TableCreation::builder()
            .name(table.to_string())
            .schema(schema)
            .partition_spec(spec)
            .build();
        self.block_on(self.writer.create_table(&namespace, creation))
            .expect("create table");
        namespace
    }

    fn drop_table(&self, namespace: &NamespaceIdent, table: &str) {
        let ident = TableIdent::new(namespace.clone(), table.to_string());
        self.block_on(self.writer.drop_table(&ident))
            .expect("drop table");
    }

    fn drop_namespace(&self, namespace: &NamespaceIdent) {
        self.block_on(self.writer.drop_namespace(namespace))
            .expect("drop namespace");
    }

    fn load(&self, namespace: &NamespaceIdent, table: &str) -> SpecTable {
        let ident = TableIdent::new(namespace.clone(), table.to_string());
        self.block_on(self.writer.load_table(&ident))
            .expect("load table")
    }

    /// Write `batch` as one data file of `table` and commit it as a new
    /// snapshot, the way an engine appends. The batch's schema is the arrow
    /// form of the table's current schema.
    fn append(&self, namespace: &NamespaceIdent, table: &str, batch: RecordBatch) {
        self.append_to_partition(namespace, table, batch, None, WriterProperties::default());
    }

    /// [`append`](Self::append), writing the file in row groups of
    /// `rows_per_group` rows, so one file holds several row groups with
    /// footer statistics of their own.
    fn append_in_row_groups(
        &self,
        namespace: &NamespaceIdent,
        table: &str,
        batch: RecordBatch,
        rows_per_group: usize,
    ) {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_group))
            .build();
        self.append_to_partition(namespace, table, batch, None, properties);
    }

    /// [`append`](Self::append) into the partition whose values are
    /// `partition`, for a partitioned table; every row of `batch` must belong
    /// to it. The files are written with `properties`.
    fn append_to_partition(
        &self,
        namespace: &NamespaceIdent,
        table: &str,
        batch: RecordBatch,
        partition: Option<Vec<Option<Literal>>>,
        properties: WriterProperties,
    ) {
        let table = self.load(namespace, table);
        let partition_key = partition.map(|values| {
            PartitionKey::new(
                table.metadata().default_partition_spec().as_ref().clone(),
                table.metadata().current_schema().clone(),
                Struct::from_iter(values),
            )
        });
        self.block_on(async {
            let files = self
                .write_data_files(&table, batch, partition_key, properties)
                .await;
            let transaction = Transaction::new(&table);
            let transaction = transaction
                .fast_append()
                .add_data_files(files)
                .apply(transaction)
                .unwrap();
            transaction.commit(&self.writer).await.unwrap();
        });
    }

    /// Write `batch` into `table`'s location as data files, uncommitted, the
    /// way the iceberg writer does: what an append and a compaction commit.
    async fn write_data_files(
        &self,
        table: &SpecTable,
        batch: RecordBatch,
        partition_key: Option<PartitionKey>,
        properties: WriterProperties,
    ) -> Vec<DataFile> {
        let location_generator = DefaultLocationGenerator::new(table.metadata()).unwrap();
        static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
        let file_name_generator = DefaultFileNameGenerator::new(
            format!("part-{}", NEXT_FILE.fetch_add(1, Ordering::Relaxed)),
            None,
            DataFileFormat::Parquet,
        );
        let parquet_writer =
            ParquetWriterBuilder::new(properties, table.metadata().current_schema().clone());
        let rolling_writer = RollingFileWriterBuilder::new_with_default_file_size(
            parquet_writer,
            table.file_io().clone(),
            location_generator,
            file_name_generator,
        );
        let mut writer = DataFileWriterBuilder::new(rolling_writer)
            .build(partition_key)
            .await
            .unwrap();
        writer.write(batch).await.unwrap();
        writer.close().await.unwrap()
    }

    /// Rewrite every live data file of `table` into one file holding `merged`
    /// and commit that as a `replace` snapshot, the way a compaction does: the
    /// new snapshot's manifest retires the old files and adds the new one.
    /// `merged` must hold exactly the rows of the files it replaces.
    fn compact(&self, namespace: &NamespaceIdent, table: &str, merged: RecordBatch) {
        let loaded = self.load(namespace, table);
        let metadata = loaded.metadata();
        let file_io = loaded.file_io();
        let current = metadata
            .current_snapshot()
            .expect("a table with data has a snapshot");
        let snapshot_id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        let sequence_number = metadata.last_sequence_number() + 1;
        let new_snapshot = self.block_on(async {
            let list_bytes = file_io
                .new_input(current.manifest_list())
                .unwrap()
                .read()
                .await
                .unwrap();
            let list =
                ManifestList::parse_with_version(&list_bytes, metadata.format_version()).unwrap();
            let manifest_path = format!("{}/metadata/{snapshot_id}-m0.avro", metadata.location());
            let mut writer = ManifestWriterBuilder::new(
                file_io.new_output(&manifest_path).unwrap(),
                Some(snapshot_id),
                metadata.current_schema().clone(),
                metadata.default_partition_spec().as_ref().clone(),
            )
            .build_v2_data();
            for manifest_file in list.entries() {
                let manifest_bytes = file_io
                    .new_input(&manifest_file.manifest_path)
                    .unwrap()
                    .read()
                    .await
                    .unwrap();
                let manifest = Manifest::parse_avro(&manifest_bytes).unwrap();
                for entry in manifest.entries().iter().filter(|entry| entry.is_alive()) {
                    // An added entry inherits the sequence numbers of its manifest.
                    writer
                        .add_delete_file(
                            entry.data_file().clone(),
                            entry
                                .sequence_number()
                                .unwrap_or(manifest_file.sequence_number),
                            entry
                                .file_sequence_number
                                .or(Some(manifest_file.sequence_number)),
                        )
                        .unwrap();
                }
            }
            for data_file in self
                .write_data_files(&loaded, merged, None, WriterProperties::default())
                .await
            {
                writer.add_file(data_file, sequence_number).unwrap();
            }
            let manifest = writer.write_manifest_file().await.unwrap();
            let list_path = format!("{}/metadata/snap-{snapshot_id}-1.avro", metadata.location());
            let mut list_writer = ManifestListWriter::v2(
                file_io
                    .new_output(&list_path)
                    .unwrap()
                    .writer()
                    .await
                    .unwrap(),
                snapshot_id,
                Some(current.snapshot_id()),
                sequence_number,
            );
            list_writer
                .add_manifests(vec![manifest].into_iter())
                .unwrap();
            list_writer.close().await.unwrap();
            Snapshot::builder()
                .with_snapshot_id(snapshot_id)
                .with_parent_snapshot_id(Some(current.snapshot_id()))
                .with_sequence_number(sequence_number)
                .with_timestamp_ms(
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_millis() as i64,
                )
                .with_manifest_list(list_path)
                .with_summary(Summary {
                    operation: Operation::Replace,
                    additional_properties: HashMap::new(),
                })
                .with_schema_id(metadata.current_schema_id())
                .build()
        });
        let updates = [
            TableUpdate::AddSnapshot {
                snapshot: new_snapshot,
            },
            TableUpdate::SetSnapshotRef {
                ref_name: "main".to_string(),
                reference: SnapshotReference::new(
                    snapshot_id,
                    SnapshotRetention::branch(None, None, None),
                ),
            },
        ];
        let body = serde_json::json!({
            "requirements": [
                {"type": "assert-ref-snapshot-id", "ref": "main", "snapshot-id": current.snapshot_id()}
            ],
            "updates": updates.iter().map(|update| serde_json::to_value(update).unwrap()).collect::<Vec<_>>(),
        });
        ureq::post(&format!(
            "{}/v1/namespaces/{}/tables/{table}",
            self.catalog_uri,
            namespace.to_url_string()
        ))
        .send_json(body)
        .expect("commit the compaction");
    }

    /// The current snapshot's manifest list.
    fn manifest_list(&self, namespace: &NamespaceIdent, table: &str) -> ManifestList {
        let loaded = self.load(namespace, table);
        let metadata = loaded.metadata();
        let current = metadata
            .current_snapshot()
            .expect("a table with data has a snapshot");
        self.block_on(async {
            let bytes = loaded
                .file_io()
                .new_input(current.manifest_list())
                .unwrap()
                .read()
                .await
                .unwrap();
            ManifestList::parse_with_version(&bytes, metadata.format_version()).unwrap()
        })
    }

    /// The live delete files the delete manifests of `table`'s current
    /// snapshot name.
    fn list_delete_files(&self, namespace: &NamespaceIdent, table: &str) -> Vec<DataFile> {
        let file_io = self.load(namespace, table).file_io().clone();
        let manifest_list = self.manifest_list(namespace, table);
        let delete_manifests = manifest_list
            .entries()
            .iter()
            .filter(|manifest| manifest.content == ManifestContentType::Deletes);
        self.block_on(async {
            let mut delete_files = Vec::new();
            for manifest in delete_manifests {
                let input = file_io.new_input(&manifest.manifest_path).unwrap();
                let manifest = Manifest::parse_avro(&input.read().await.unwrap()).unwrap();
                let live = manifest.entries().iter().filter(|entry| entry.is_alive());
                delete_files.extend(live.map(|entry| entry.data_file().clone()));
            }
            delete_files
        })
    }

    /// Run `sql` against the catalog with Spark, the reference Iceberg
    /// writer, in a container of its own: what an engine writing the table
    /// does, for the operations the iceberg crate's writer lacks. The catalog
    /// is registered as `c` and is the default, so `sql` names tables as
    /// `namespace.table`. Spark fetches the Iceberg runtime from Maven into
    /// a Docker volume that outlives the container, so only the first run on
    /// a machine downloads it.
    fn spark_sql(&self, sql: &str) {
        self.query_spark(sql);
    }

    /// Run `sql` with Spark as [`spark_sql`](Self::spark_sql) does, and
    /// hand back the rows its queries print, one line each, a row's
    /// columns separated by tabs. Ivy prints where its settings come from
    /// beside them, in a line that begins with `::`.
    fn query_spark(&self, sql: &str) -> Vec<String> {
        let host_port = |uri: &str| {
            url::Url::parse(uri)
                .unwrap()
                .port()
                .expect("a harness endpoint names its port")
        };
        let catalog_port = host_port(&self.catalog_uri);
        let minio_port = host_port(&std::env::var("AWS_ENDPOINT_URL").unwrap());
        let spark = GenericImage::new("apache/spark", SPARK_IMAGE_TAG)
            .with_entrypoint("sleep")
            .with_cmd(["infinity"])
            .with_host("host.docker.internal", Host::HostGateway)
            .with_mount(Mount::volume_mount(SPARK_IVY_VOLUME, "/ivy"))
            // A new volume is root's; the image's own user could not fill it.
            .with_user("root")
            .with_working_dir("/tmp")
            .start()
            .expect("start Spark");
        let catalog = |setting: &str, value: String| {
            [
                "--conf".to_string(),
                format!("spark.sql.catalog.c{setting}={value}"),
            ]
        };
        let mut command = vec![
            "/opt/spark/bin/spark-sql".to_string(),
            "--master".to_string(),
            "local[2]".to_string(),
            "--packages".to_string(),
            format!(
                "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:{ICEBERG_VERSION},org.apache.iceberg:iceberg-aws-bundle:{ICEBERG_VERSION}"
            ),
            "--conf".to_string(),
            "spark.jars.ivy=/ivy".to_string(),
            "--conf".to_string(),
            "spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions"
                .to_string(),
            "--conf".to_string(),
            "spark.sql.defaultCatalog=c".to_string(),
            "--conf".to_string(),
            "spark.eventLog.enabled=false".to_string(),
        ];
        for (setting, value) in [
            ("", "org.apache.iceberg.spark.SparkCatalog".to_string()),
            (".type", "rest".to_string()),
            (
                ".uri",
                format!("http://host.docker.internal:{catalog_port}"),
            ),
            (".io-impl", "org.apache.iceberg.aws.s3.S3FileIO".to_string()),
            (
                ".s3.endpoint",
                format!("http://host.docker.internal:{minio_port}"),
            ),
            (".s3.path-style-access", "true".to_string()),
            (
                ".s3.access-key-id",
                std::env::var("AWS_ACCESS_KEY_ID").unwrap(),
            ),
            (
                ".s3.secret-access-key",
                std::env::var("AWS_SECRET_ACCESS_KEY").unwrap(),
            ),
            (".client.region", std::env::var("AWS_REGION").unwrap()),
        ] {
            command.extend(catalog(setting, value));
        }
        command.extend(["-e".to_string(), sql.to_string()]);
        let mut run = spark
            .exec(ExecCommand::new(command).with_cmd_ready_condition(CmdWaitFor::exit()))
            .expect("run spark-sql");
        let exit_code = run.exit_code().unwrap();
        assert_eq!(
            exit_code,
            Some(0),
            "spark-sql failed:\n{}",
            String::from_utf8_lossy(&run.stderr_to_vec().unwrap())
        );
        let printed = String::from_utf8(run.stdout_to_vec().unwrap()).unwrap();
        let rows = printed.lines();
        let rows = rows.filter(|line| !line.is_empty() && !line.starts_with("::"));
        rows.map(str::to_string).collect()
    }

    /// Replace `table`'s current schema through the REST protocol, as an
    /// engine's `ALTER TABLE` does: the fixture assigns the new schema its id
    /// and makes it current in one commit.
    fn set_schema(&self, namespace: &NamespaceIdent, table: &str, schema: &Schema) {
        let loaded = self.load(namespace, table);
        let body = serde_json::json!({
            "requirements": [
                {"type": "assert-table-uuid", "uuid": loaded.metadata().uuid().to_string()}
            ],
            "updates": [
                {
                    "action": "add-schema",
                    "schema": serde_json::to_value(schema).unwrap(),
                    "last-column-id": schema.highest_field_id(),
                },
                {"action": "set-current-schema", "schema-id": -1}
            ]
        });
        ureq::post(&format!(
            "{}/v1/namespaces/{}/tables/{table}",
            self.catalog_uri,
            namespace.to_url_string()
        ))
        .send_json(body)
        .expect("update the table's schema");
    }

    /// Set `table`'s property `key` to `value`, as an engine's `ALTER TABLE
    /// ... SET TBLPROPERTIES` does.
    fn set_property(&self, namespace: &NamespaceIdent, table: &str, key: &str, value: &str) {
        let loaded = self.load(namespace, table);
        let transaction = Transaction::new(&loaded);
        let transaction = transaction
            .update_table_properties()
            .set(key.to_string(), value.to_string())
            .apply(transaction)
            .unwrap();
        self.block_on(transaction.commit(&self.writer)).unwrap();
    }

    fn set_partition_spec(
        &self,
        namespace: &NamespaceIdent,
        table: &str,
        spec: UnboundPartitionSpec,
    ) {
        ureq::post(&format!(
            "{}/v1/namespaces/{}/tables/{table}",
            self.catalog_uri,
            namespace.to_url_string()
        ))
        .send_json(serde_json::json!({
            "requirements": [],
            "updates": [
                {"action": "add-spec", "spec": spec},
                {"action": "set-default-spec", "spec-id": -1}
            ]
        }))
        .expect("update the table's partition spec");
    }

    /// The Pivot side: a fresh datastore over the fixture, served as the
    /// default datastore of a one-datastore catalog, with a planner over it.
    fn pivot(&self) -> (TestCatalog, Planner) {
        self.pivot_with(HashMap::new(), Arc::new(AmbientExternalStoreFactory))
    }

    /// A Pivot catalog over the fixture, with `properties` passed to the REST
    /// client and `store_factory` opening the roots no credentials were
    /// vended for.
    fn pivot_with(
        &self,
        properties: HashMap<String, String>,
        store_factory: Arc<dyn ExternalStoreFactory>,
    ) -> (TestCatalog, Planner) {
        self.pivot_over(self.open_datastore(properties, store_factory))
    }

    /// A datastore over the fixture, with `properties` passed to the REST
    /// client, `store_factory` opening the roots no credentials were
    /// vended for, and a table metadata cache of its own.
    fn open_datastore(
        &self,
        properties: HashMap<String, String>,
        store_factory: Arc<dyn ExternalStoreFactory>,
    ) -> Arc<IcebergDatastore> {
        let config = IcebergCatalogConfig {
            uri: self.catalog_uri.clone(),
            properties,
            ..IcebergCatalogConfig::default()
        };
        self.block_on(IcebergDatastore::open(
            &config,
            store_factory,
            self.dispatcher(),
            REFRESH_INTERVAL,
            TableMetadataCache::new(DEFAULT_TABLE_METADATA_CACHE_BYTES),
        ))
        .expect("open the iceberg datastore")
    }

    /// A Pivot catalog serving `datastore`, with its background refresh
    /// started.
    fn pivot_over(&self, datastore: Arc<IcebergDatastore>) -> (TestCatalog, Planner) {
        let catalog = PivotCatalog::new(
            HashMap::from([(DATASTORE.to_string(), datastore as Arc<dyn Datastore>)]),
            DATASTORE.to_string(),
            Arc::new(TrustMetastore),
        )
        .unwrap();
        // The refresh task spawns onto the ambient runtime, as on the server.
        let _runtime = self.runtime.enter();
        catalog.start();
        let planner =
            Planner::from_datastore_names(vec![DATASTORE.to_string()], DATASTORE.to_string())
                .unwrap();
        let catalog = TestCatalog {
            catalog,
            runtime: self.runtime.handle().clone(),
        };
        (catalog, planner)
    }

    fn query(&self, catalog: &PivotCatalog, planner: &mut Planner, sql: &str) -> Vec<RecordBatch> {
        self.try_query(catalog, planner, sql).unwrap()
    }

    fn try_query(
        &self,
        catalog: &PivotCatalog,
        planner: &mut Planner,
        sql: &str,
    ) -> Result<Vec<RecordBatch>, String> {
        let transaction = catalog.begin_transaction();
        planner
            .plan(sql, transaction.clone())
            .map_err(|error| error.to_string())?
            .compile(self.dispatcher(), transaction.as_ref())
            .map_err(|error| error.to_string())?
            .collect()
            .map_err(|error| error.to_string())
    }

    /// Run `sql` until it fails to plan with an error naming `missing`, and
    /// return the error; panic once [`REFRESH_TIMEOUT`] passes: how a test
    /// waits for a background refresh to notice a table or a schema is gone.
    /// A refresh can land between two drops, so an error naming something
    /// else is not the one to stop at.
    fn plan_error_naming_until(
        &self,
        catalog: &PivotCatalog,
        planner: &mut Planner,
        sql: &str,
        missing: &str,
    ) -> String {
        let deadline = Instant::now() + REFRESH_TIMEOUT;
        loop {
            let result = self.try_query(catalog, planner, sql);
            if let Err(error) = &result
                && error.contains(missing)
            {
                return result.unwrap_err();
            }
            assert!(
                Instant::now() < deadline,
                "`{sql}` did not fail naming {missing} within {REFRESH_TIMEOUT:?}: {result:?}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Run `sql` until its result satisfies `is_seen`, or panic once
    /// [`REFRESH_TIMEOUT`] passes: how a test waits for a background refresh
    /// to pick up a change made after the datastore opened.
    fn query_until(
        &self,
        catalog: &PivotCatalog,
        planner: &mut Planner,
        sql: &str,
        is_seen: impl Fn(&[RecordBatch]) -> bool,
    ) -> Vec<RecordBatch> {
        let deadline = Instant::now() + REFRESH_TIMEOUT;
        loop {
            let result = self.try_query(catalog, planner, sql);
            if let Ok(batches) = &result
                && is_seen(batches)
            {
                return result.unwrap();
            }
            assert!(
                Instant::now() < deadline,
                "`{sql}` did not see the change within {REFRESH_TIMEOUT:?}: {result:?}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn plan_error(&self, catalog: &PivotCatalog, planner: &mut Planner, sql: &str) -> String {
        let transaction = catalog.begin_transaction();
        match planner.plan(sql, transaction) {
            Ok(_) => panic!("`{sql}` planned, but should have failed"),
            Err(error) => error.to_string(),
        }
    }

    /// Run a writing statement through to its commit: what an INSERT, a
    /// CREATE TABLE or a DROP TABLE needs that a query does not. The commit
    /// lands on the harness runtime, since it hops to the blocking pool.
    fn execute(
        &self,
        catalog: &PivotCatalog,
        planner: &mut Planner,
        sql: &str,
    ) -> Result<Vec<RecordBatch>, String> {
        let transaction = catalog.begin_transaction();
        let batches = planner
            .plan(sql, transaction.clone())
            .map_err(|error| error.to_string())?
            .compile(self.dispatcher(), transaction.as_ref())
            .map_err(|error| error.to_string())?
            .collect()
            .map_err(|error| error.to_string())?;
        self.block_on(transaction.commit())
            .map_err(|error| error.to_string())?;
        Ok(batches)
    }

    /// The live data files of `table`'s current snapshot as the catalog has
    /// it, read through the writer's own file IO: each file's full location
    /// with its record count and partition values.
    fn live_data_files(&self, namespace: &NamespaceIdent, table: &str) -> Vec<DataFile> {
        let loaded = self.load(namespace, table);
        let metadata = loaded.metadata();
        let Some(current) = metadata.current_snapshot() else {
            return Vec::new();
        };
        let file_io = loaded.file_io();
        self.block_on(async {
            let list_bytes = file_io
                .new_input(current.manifest_list())
                .unwrap()
                .read()
                .await
                .unwrap();
            let list =
                ManifestList::parse_with_version(&list_bytes, metadata.format_version()).unwrap();
            let mut files = Vec::new();
            for manifest_file in list.entries() {
                let manifest_bytes = file_io
                    .new_input(&manifest_file.manifest_path)
                    .unwrap()
                    .read()
                    .await
                    .unwrap();
                let manifest = Manifest::parse_avro(&manifest_bytes).unwrap();
                files.extend(
                    manifest
                        .entries()
                        .iter()
                        .filter(|entry| entry.is_alive())
                        .map(|entry| entry.data_file().clone()),
                );
            }
            files
        })
    }

    /// The shredded leaves of each live data file of `table`, by their path
    /// in the file's schema: each file's sorted, and the files sorted by
    /// theirs.
    fn shredded_leaves(&self, namespace: &NamespaceIdent, table: &str) -> Vec<Vec<String>> {
        let loaded = self.load(namespace, table);
        let mut files: Vec<Vec<String>> = self
            .live_data_files(namespace, table)
            .iter()
            .map(|file| {
                let input = loaded.file_io().new_input(file.file_path()).unwrap();
                let bytes = self.block_on(input.read()).unwrap();
                let footer = SerializedFileReader::new(bytes).unwrap();
                let schema = footer.metadata().file_metadata().schema_descr();
                let mut leaves: Vec<String> = schema
                    .columns()
                    .iter()
                    .map(|leaf| leaf.path().string())
                    .filter(|path| path.ends_with("typed_value"))
                    .collect();
                leaves.sort();
                leaves
            })
            .collect();
        files.sort();
        files
    }

    /// The `id`s the iceberg crate's own scan of `table` reads under
    /// `predicate`: planned from the manifests and read through the writer's
    /// file IO, so what this datastore recorded about each file is read back
    /// by the reference reader every other engine trusts.
    fn scan_ids(&self, namespace: &NamespaceIdent, table: &str, predicate: Predicate) -> Vec<i64> {
        let mut ids = self.scan_ids_in_read_order(namespace, table, predicate);
        ids.sort();
        ids
    }

    /// The `id`s of [`scan_ids`](Self::scan_ids), in the order the files
    /// hold them.
    fn scan_ids_in_read_order(
        &self,
        namespace: &NamespaceIdent,
        table: &str,
        predicate: Predicate,
    ) -> Vec<i64> {
        let loaded = self.load(namespace, table);
        let batches: Vec<RecordBatch> = self.block_on(async {
            loaded
                .scan()
                .with_filter(predicate)
                .select(["id"])
                .build()
                .unwrap()
                .to_arrow()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap()
        });
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    }

    fn object_exists(&self, namespace: &NamespaceIdent, table: &str, location: &str) -> bool {
        let loaded = self.load(namespace, table);
        self.block_on(loaded.file_io().exists(location)).unwrap()
    }
    /// Run `sql`, a writing statement, on `transaction` without committing
    /// it: its files are uploaded and its commit action staged.
    fn stage(&self, planner: &mut Planner, transaction: &Arc<dyn CatalogTransaction>, sql: &str) {
        planner
            .plan(sql, transaction.clone())
            .unwrap()
            .compile(self.dispatcher(), transaction.as_ref())
            .unwrap()
            .collect()
            .unwrap();
    }

    /// The objects under `table`'s `data/` directory, whether or not a
    /// snapshot names them.
    fn data_objects(&self, namespace: &NamespaceIdent, table: &str) -> Vec<String> {
        let location = self
            .load(namespace, table)
            .metadata()
            .location()
            .to_string();
        data_objects_under(&location)
    }
}

/// The objects under the `data/` directory of the table at `location`.
fn data_objects_under(location: &str) -> Vec<String> {
    object_storage::open_store(location)
        .unwrap()
        .list(&object_storage::ObjectPath::new("data"))
        .unwrap()
        .objects
        .into_iter()
        .map(|object| object.file.path.as_str().to_string())
        .collect()
}

/// The first partition value of each of `files`, in a stable order.
fn first_partition_values(files: &[DataFile]) -> Vec<Option<PrimitiveLiteral>> {
    let mut values: Vec<Option<PrimitiveLiteral>> = files
        .iter()
        .map(|file| match file.partition().fields().first() {
            Some(Some(Literal::Primitive(value))) => Some(value.clone()),
            Some(None) => None,
            other => panic!("a primitive partition value: {other:?}"),
        })
        .collect();
    values.sort_by_key(|value| format!("{value:?}"));
    values
}

/// What `transform` makes of `input`, by the iceberg crate's own transform.
fn transformed(transform: &Transform, input: &Datum) -> PrimitiveLiteral {
    create_transform_function(transform)
        .unwrap()
        .transform_literal(input)
        .unwrap()
        .expect("the input has a transformed value")
        .literal()
        .clone()
}

/// A store factory that opens nothing: what a load falls back to when the
/// catalog vended no credentials, so a test passes only when the credentials
/// in the table's storage properties were the ones used.
#[derive(Debug)]
struct NoStoreFactory;

impl ExternalStoreFactory for NoStoreFactory {
    fn open(&self, root_uri: &str) -> object_storage::Result<Arc<dyn ObjectStore>> {
        Err(StoreError::Config(format!(
            "no credentials were vended for `{root_uri}`"
        )))
    }
}

/// A metastore serving no datastores and only the built-in trusted user: the
/// catalog under test is built directly from an already-open datastore.
#[derive(Debug)]
struct TrustMetastore;

#[async_trait::async_trait]
impl Metastore for TrustMetastore {
    async fn open_datastores(
        &self,
        _dispatcher: &DataFlowDispatcher,
    ) -> catalog::metastore::Result<HashMap<String, Arc<dyn Datastore>>> {
        Ok(HashMap::new())
    }

    fn default_datastore_name(&self) -> &str {
        DATASTORE
    }

    fn user_auth(&self, username: &str) -> Option<UserAuth> {
        (username == DEFAULT_USER_NAME).then_some(UserAuth::Trust)
    }
}

/// An optional top-level field of a primitive type.
fn field(id: i32, name: &str, primitive: PrimitiveType) -> NestedFieldRef {
    Arc::new(NestedField::optional(id, name, Type::Primitive(primitive)))
}

/// A schema of `fields` under `schema_id`, its first field required (the
/// table's key).
fn schema(schema_id: i32, fields: Vec<NestedFieldRef>) -> Schema {
    let mut fields = fields;
    let key = fields.remove(0);
    fields.insert(
        0,
        Arc::new(NestedField::required(
            key.id,
            &key.name,
            *key.field_type.clone(),
        )),
    );
    Schema::builder()
        .with_schema_id(schema_id)
        .with_fields(fields)
        .build()
        .unwrap()
}

/// `id BIGINT NOT NULL, customer VARCHAR, amount DOUBLE`, with field ids 1..3.
fn orders_schema() -> Schema {
    schema(
        0,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(2, "customer", PrimitiveType::String),
            field(3, "amount", PrimitiveType::Double),
        ],
    )
}

/// Rows of [`orders_schema`], in its arrow form (with field ids), ready for
/// the iceberg writer.
fn orders(ids: &[i64], customers: &[&str], amounts: &[f64]) -> RecordBatch {
    let schema = Arc::new(schema_to_arrow_schema(&orders_schema()).unwrap());
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(customers.to_vec())),
            Arc::new(Float64Array::from(amounts.to_vec())),
        ],
    )
    .unwrap()
}

/// `id BIGINT NOT NULL, at TIMESTAMP`, with field ids 1..2.
fn events_schema() -> Schema {
    schema(
        0,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(2, "at", PrimitiveType::Timestamp),
        ],
    )
}

/// Rows of [`events_schema`], `at` in microseconds since the epoch, in its
/// arrow form ready for the iceberg writer.
fn events(ids: &[i64], at_micros: &[i64]) -> RecordBatch {
    let schema = Arc::new(schema_to_arrow_schema(&events_schema()).unwrap());
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(TimestampMicrosecondArray::from(at_micros.to_vec())),
        ],
    )
    .unwrap()
}

/// The bucket `transform`, a bucket transform, puts `id` in.
fn bucket_of(transform: &Transform, id: i64) -> i32 {
    let bucket = create_transform_function(transform)
        .unwrap()
        .transform_literal(&Datum::long(id))
        .unwrap()
        .expect("a long has a bucket");
    let PrimitiveLiteral::Int(bucket) = *bucket.literal() else {
        panic!("a bucket is an int");
    };
    bucket
}

fn total_rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

/// Column `column` of `batches`, as one value per row.
fn column<T: ArrowPrimitiveType>(batches: &[RecordBatch], column: usize) -> Vec<Option<T::Native>> {
    batches
        .iter()
        .flat_map(|batch| batch.column(column).as_primitive::<T>().iter())
        .collect()
}

fn int64_column(batches: &[RecordBatch], column_index: usize) -> Vec<Option<i64>> {
    column::<Int64Type>(batches, column_index)
}

fn float64_column(batches: &[RecordBatch], column_index: usize) -> Vec<Option<f64>> {
    column::<Float64Type>(batches, column_index)
}

fn string_column(batches: &[RecordBatch], column: usize) -> Vec<Option<String>> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(column)
                .as_string_view()
                .iter()
                .map(|value| value.map(str::to_string))
        })
        .collect()
}

/// Spark deletes rows of a format version 3 table by deletion vector, a
/// second delete merging into the first file's vector. The datastore leaves
/// the deleted rows out of a scan, of the count and bounds it answers from
/// metadata, and of a late-materialized read; the file holds several row
/// groups, so the deletes land on more than one.
#[test]
fn rows_spark_deleted_by_deletion_vector_are_not_read() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("dv", "orders", orders_schema());
    let ids: Vec<i64> = (1..=10).collect();
    let customers: Vec<String> = ids.iter().map(|id| format!("customer-{id}")).collect();
    let customer_names: Vec<&str> = customers.iter().map(String::as_str).collect();
    let amounts: Vec<f64> = ids.iter().map(|id| *id as f64).collect();
    harness.append_in_row_groups(
        &namespace,
        "orders",
        orders(&ids, &customer_names, &amounts),
        4,
    );
    harness.spark_sql(
        "ALTER TABLE dv.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM dv.orders WHERE id IN (2, 5, 10);
         DELETE FROM dv.orders WHERE id = 6;",
    );
    let (catalog, mut planner) = harness.pivot();

    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM dv.orders ORDER BY id",
    );
    let counted = harness.query(&catalog, &mut planner, "SELECT COUNT(*) FROM dv.orders");
    let bounded = harness.query(
        &catalog,
        &mut planner,
        "SELECT MIN(id), MAX(id) FROM dv.orders",
    );
    let limited = harness.query(
        &catalog,
        &mut planner,
        "SELECT customer FROM dv.orders LIMIT 3",
    );

    assert_eq!(
        int64_column(&scanned, 0),
        [Some(1), Some(3), Some(4), Some(7), Some(8), Some(9)]
    );
    assert_eq!(int64_column(&counted, 0), [Some(6)]);
    assert_eq!(int64_column(&bounded, 0), [Some(1)]);
    assert_eq!(int64_column(&bounded, 1), [Some(9)]);
    let limited = string_column(&limited, 0);
    assert_eq!(limited.len(), 3);
    for customer in limited.into_iter().flatten() {
        assert!(
            !["customer-2", "customer-5", "customer-6", "customer-10"].contains(&customer.as_str()),
            "{customer} was deleted"
        );
    }
}

/// Spark writes both the data file and its deletion vector under `s3a://`
/// while the catalog keeps the table's metadata under `s3://`.
#[test]
fn a_deletion_vector_applies_when_the_table_spells_the_bucket_differently() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("dv_alias", "orders", orders_schema());
    let data_path = WAREHOUSE.replacen("s3://", "s3a://", 1);
    harness.spark_sql(&format!(
        "ALTER TABLE dv_alias.orders SET TBLPROPERTIES (
             'write.data.path' = '{data_path}/dv_alias/data', 'write.delete.mode' = 'merge-on-read');
         INSERT INTO dv_alias.orders SELECT id, 'ann', 1.0D FROM range(1, 4, 1, 1);
         DELETE FROM dv_alias.orders WHERE id = 2;"
    ));
    let files = harness.live_data_files(&namespace, "orders");
    let reference = files
        .iter()
        .find_map(DataFile::referenced_data_file)
        .unwrap();
    assert!(reference.starts_with("s3a://"), "{reference}");
    assert!(files.iter().any(|file| file.file_path() == reference));
    let (catalog, mut planner) = harness.pivot();

    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM dv_alias.orders ORDER BY id",
    );
    let counted = harness.query(
        &catalog,
        &mut planner,
        "SELECT COUNT(*) FROM dv_alias.orders",
    );

    assert_eq!(int64_column(&scanned, 0), [Some(1), Some(3)]);
    assert_eq!(int64_column(&counted, 0), [Some(2)]);
}

/// An INSERT into a table Spark deleted from by deletion vector appends to
/// it: the snapshot it adds lists the delete manifest as it was, so the
/// deleted row stays deleted.
#[test]
fn an_insert_into_a_table_with_a_deletion_vector_keeps_the_delete() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("dv_appended", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.spark_sql(
        "ALTER TABLE dv_appended.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM dv_appended.orders WHERE id = 2;",
    );
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO dv_appended.orders VALUES (3, 'cy', 3.0)",
        )
        .unwrap();
    let sql = "SELECT id FROM dv_appended.orders ORDER BY id";
    let rows = harness.query(&catalog, &mut planner, sql);
    let (reopened_catalog, mut reopened_planner) = harness.pivot();
    let rows_as_committed = harness.query(&reopened_catalog, &mut reopened_planner, sql);

    assert_eq!(int64_column(&rows, 0), [Some(1), Some(3)]);
    assert_eq!(int64_column(&rows_as_committed, 0), [Some(1), Some(3)]);
}

/// A scan marks the rows a deletion vector deletes on row groups of its
/// own, and the footer kept for the scans after it stays as the file has
/// it: once the table is rolled back to the snapshot before the delete, the
/// same file reads with every row.
#[test]
fn a_file_scanned_with_a_deletion_vector_reads_whole_at_a_version_without_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("dv_undone", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2, 3], &["ann", "bob", "cy"], &[1.0, 2.0, 3.0]),
    );
    let appended = harness
        .load(&namespace, "orders")
        .metadata()
        .current_snapshot()
        .unwrap()
        .snapshot_id();
    harness.spark_sql(
        "ALTER TABLE dv_undone.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM dv_undone.orders WHERE id = 2;",
    );
    let (catalog, mut planner) = harness.pivot();
    let sql = "SELECT id FROM dv_undone.orders ORDER BY id";
    let with_the_delete = harness.query(&catalog, &mut planner, sql);

    harness.spark_sql(&format!(
        "CALL c.system.rollback_to_snapshot('dv_undone.orders', {appended})"
    ));
    let rolled_back = harness.query_until(&catalog, &mut planner, sql, |batches| {
        total_rows(batches) == 3
    });

    assert_eq!(int64_column(&with_the_delete, 0), [Some(1), Some(3)]);
    assert_eq!(int64_column(&rolled_back, 0), [Some(1), Some(2), Some(3)]);
}

/// Spark compacts a table deleted from by deletion vector: the rewritten
/// file holds the live rows only and the vector is removed, which leaves a
/// delete manifest with nothing live in the manifest list. The datastore
/// reads the rewritten file with no vector applied.
#[test]
fn a_table_spark_compacted_after_its_deletion_vectors_reads_the_rewritten_file() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("rewritten", "orders", orders_schema());
    let ids: Vec<i64> = (1..=10).collect();
    let customers: Vec<String> = ids.iter().map(|id| format!("customer-{id}")).collect();
    let customer_names: Vec<&str> = customers.iter().map(String::as_str).collect();
    let amounts: Vec<f64> = ids.iter().map(|id| *id as f64).collect();
    harness.append_in_row_groups(
        &namespace,
        "orders",
        orders(&ids, &customer_names, &amounts),
        4,
    );
    harness.spark_sql(
        "ALTER TABLE rewritten.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM rewritten.orders WHERE id IN (2, 5, 10);
         CALL c.system.rewrite_data_files(table => 'rewritten.orders', options => map('rewrite-all', 'true'));",
    );
    let manifest_list = harness.manifest_list(&namespace, "orders");
    let delete_manifests: Vec<_> = manifest_list
        .entries()
        .iter()
        .filter(|manifest| manifest.content == ManifestContentType::Deletes)
        .collect();
    assert!(
        !delete_manifests.is_empty()
            && delete_manifests
                .iter()
                .all(|manifest| !manifest.has_added_files() && !manifest.has_existing_files()),
        "the compaction leaves a delete manifest with nothing live: {delete_manifests:?}"
    );
    let (catalog, mut planner) = harness.pivot();

    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM rewritten.orders ORDER BY id",
    );
    let counted = harness.query(
        &catalog,
        &mut planner,
        "SELECT COUNT(*) FROM rewritten.orders",
    );

    assert_eq!(
        int64_column(&scanned, 0),
        [
            Some(1),
            Some(3),
            Some(4),
            Some(6),
            Some(7),
            Some(8),
            Some(9)
        ]
    );
    assert_eq!(int64_column(&counted, 0), [Some(7)]);
}

/// The orders with `ids`, each with a customer and an amount of its id.
fn orders_with_ids(ids: &[i64]) -> RecordBatch {
    let customers: Vec<String> = ids.iter().map(|id| format!("customer-{id}")).collect();
    let customer_names: Vec<&str> = customers.iter().map(String::as_str).collect();
    let amounts: Vec<f64> = ids.iter().map(|id| *id as f64).collect();
    orders(ids, &customer_names, &amounts)
}

/// Spark deletes from a table of format version 2 by position-delete file: a
/// first delete spans two data files and a second deletes again from the
/// first file. The datastore leaves the deleted rows out of a scan, of the
/// count and bounds, and of a late-materialized read.
#[test]
fn rows_spark_deleted_by_position_delete_file_are_not_read() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("legacy", "orders", orders_schema());
    let first_ids: Vec<i64> = (1..=10).collect();
    harness.append_in_row_groups(&namespace, "orders", orders_with_ids(&first_ids), 4);
    harness.append(&namespace, "orders", orders_with_ids(&[11, 12, 13, 14, 15]));
    harness.spark_sql(
        "ALTER TABLE legacy.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM legacy.orders WHERE id IN (2, 5, 10, 12);
         DELETE FROM legacy.orders WHERE id = 6;",
    );
    let (catalog, mut planner) = harness.pivot();

    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM legacy.orders ORDER BY id",
    );
    let counted = harness.query(&catalog, &mut planner, "SELECT COUNT(*) FROM legacy.orders");
    let bounded = harness.query(
        &catalog,
        &mut planner,
        "SELECT MIN(id), MAX(id) FROM legacy.orders",
    );
    let limited = harness.query(
        &catalog,
        &mut planner,
        "SELECT customer FROM legacy.orders LIMIT 3",
    );

    assert_eq!(
        harness
            .load(&namespace, "orders")
            .metadata()
            .format_version(),
        FormatVersion::V2
    );
    assert_eq!(
        int64_column(&scanned, 0),
        [1, 3, 4, 7, 8, 9, 11, 13, 14, 15].map(Some)
    );
    assert_eq!(int64_column(&counted, 0), [Some(10)]);
    assert_eq!(int64_column(&bounded, 0), [Some(1)]);
    assert_eq!(int64_column(&bounded, 1), [Some(15)]);
    let limited = string_column(&limited, 0);
    assert_eq!(limited.len(), 3);
    for customer in limited.into_iter().flatten() {
        let deleted = ["2", "5", "6", "10", "12"].map(|id| format!("customer-{id}"));
        assert!(!deleted.contains(&customer), "{customer} was deleted");
    }
}

/// A position-delete file deletes only from the data files its commit saw:
/// rows appended after Spark's delete, one of them under the deleted id,
/// have a higher sequence number and are all read.
#[test]
fn rows_appended_after_a_position_delete_are_read() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("reinserted", "orders", orders_schema());
    harness.append(&namespace, "orders", orders_with_ids(&[1, 2, 3]));
    harness.spark_sql(
        "ALTER TABLE reinserted.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM reinserted.orders WHERE id = 2;",
    );
    harness.append(&namespace, "orders", orders_with_ids(&[2, 4]));
    let (catalog, mut planner) = harness.pivot();

    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM reinserted.orders ORDER BY id",
    );
    let counted = harness.query(
        &catalog,
        &mut planner,
        "SELECT COUNT(*) FROM reinserted.orders",
    );

    assert_eq!(int64_column(&scanned, 0), [1, 2, 3, 4].map(Some));
    assert_eq!(int64_column(&counted, 0), [Some(4)]);
}

/// Spark SQL that registers the harness's catalog once more, as `name`: a
/// client of its own, which plans from a table as it last loaded it.
fn register_catalog_again(name: &str) -> String {
    let settings = [
        "type",
        "uri",
        "io-impl",
        "s3.endpoint",
        "s3.path-style-access",
        "s3.access-key-id",
        "s3.secret-access-key",
        "client.region",
    ];
    let copied: String = settings
        .iter()
        .map(|setting| {
            let copied = format!("${{system:spark.sql.catalog.c.{setting}}}");
            format!("SET `spark.sql.catalog.{name}.{setting}`=`{copied}`;")
        })
        .collect();
    format!("SET spark.sql.catalog.{name}=org.apache.iceberg.spark.SparkCatalog;{copied}")
}

/// Two Spark clients delete the same row of a format version 2 table, the
/// second planning from the table as it was before the first committed, so
/// each writes a position-delete file holding the row's position. Spark then
/// rewrites the two as one file, whose entry counts a row more than the file
/// deletes, and reads the table without the one row. So does the datastore,
/// which counts the rows it reads.
#[test]
fn a_position_spark_rewrote_from_two_delete_files_into_one_is_deleted_once() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("deleted_twice", "orders", orders_schema());
    harness.append(&namespace, "orders", orders_with_ids(&[1, 2, 3]));
    harness.spark_sql(&format!(
        "{}
         ALTER TABLE deleted_twice.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         SELECT count(*) FROM second.deleted_twice.orders;
         DELETE FROM deleted_twice.orders WHERE id = 2;
         DELETE FROM second.deleted_twice.orders WHERE id = 2;
         CALL second.system.rewrite_position_delete_files(
             table => 'deleted_twice.orders', options => map('rewrite-all', 'true'));
         SELECT assert_true(count(*) = 2) FROM second.deleted_twice.orders;",
        register_catalog_again("second")
    ));
    let (catalog, mut planner) = harness.pivot();

    let delete_files = harness.list_delete_files(&namespace, "orders");
    let scanned = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM deleted_twice.orders ORDER BY id",
    );
    let counted = harness.query(
        &catalog,
        &mut planner,
        "SELECT COUNT(*) FROM deleted_twice.orders",
    );

    let counted_positions: Vec<u64> = delete_files.iter().map(DataFile::record_count).collect();
    assert_eq!(counted_positions, [2]);
    assert_eq!(int64_column(&scanned, 0), [1, 3].map(Some));
    assert_eq!(int64_column(&counted, 0), [Some(2)]);
}

/// A table with a position-delete file is counted by a scan, which reads
/// the file, and with no scan once one cached the rows the file deletes. The
/// position Spark's rewrite names twice is counted once either way.
#[test]
fn a_position_deleted_twice_is_counted_once_with_no_scan_after_a_scan_cached_the_deleted_rows() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("counted_twice", "orders", orders_schema());
    harness.append(&namespace, "orders", orders_with_ids(&[1, 2, 3]));
    harness.spark_sql(&format!(
        "{}
         ALTER TABLE counted_twice.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         SELECT count(*) FROM second.counted_twice.orders;
         DELETE FROM counted_twice.orders WHERE id = 2;
         DELETE FROM second.counted_twice.orders WHERE id = 2;
         CALL second.system.rewrite_position_delete_files(
             table => 'counted_twice.orders', options => map('rewrite-all', 'true'));",
        register_catalog_again("second")
    ));
    let (catalog, mut planner) = harness.pivot();
    let count = "SELECT COUNT(*) FROM counted_twice.orders";

    let uncounted = bind_orders(&catalog, "counted_twice").row_count().unwrap();
    let scanned = harness.query(&catalog, &mut planner, count);
    let counted = bind_orders(&catalog, "counted_twice").row_count().unwrap();
    let repeated = harness.query(&catalog, &mut planner, count);

    assert_eq!(uncounted, None);
    assert_eq!(int64_column(&scanned, 0), [Some(2)]);
    assert_eq!(counted, Some(2));
    assert_eq!(int64_column(&repeated, 0), [Some(2)]);
}

/// Spark writes one position-delete file per data file it deletes from, and
/// bounds the file's path column by that data file alone. A scan whose
/// filter rules a data file out applies the delete file of each file it
/// does read.
#[test]
fn a_filtered_scan_applies_the_position_delete_file_bounded_to_each_file_it_reads() {
    /// The field id the spec reserves for a position-delete file's path
    /// column.
    const FILE_PATH_FIELD_ID: i32 = 2147483546;
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("bounded", "orders", orders_schema());
    harness.append(&namespace, "orders", orders_with_ids(&[1, 2, 3]));
    harness.append(&namespace, "orders", orders_with_ids(&[4, 5, 6]));
    harness.spark_sql(
        "ALTER TABLE bounded.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM bounded.orders WHERE id IN (2, 5);",
    );
    let (catalog, mut planner) = harness.pivot();

    let delete_files = harness.list_delete_files(&namespace, "orders");
    let low = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM bounded.orders WHERE id <= 3 ORDER BY id",
    );
    let high = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM bounded.orders WHERE id > 3 ORDER BY id",
    );

    let mut named_data_files: Vec<_> = delete_files
        .iter()
        .map(|file| {
            let lowest = &file.lower_bounds()[&FILE_PATH_FIELD_ID];
            assert_eq!(lowest, &file.upper_bounds()[&FILE_PATH_FIELD_ID]);
            lowest.to_string()
        })
        .collect();
    named_data_files.dedup();
    assert_eq!(named_data_files.len(), 2);
    assert_eq!(int64_column(&low, 0), [1, 3].map(Some));
    assert_eq!(int64_column(&high, 0), [4, 6].map(Some));
}

/// A customer and an id of each row of an `orders` table, in the order of
/// the ids.
type CustomerIds = Vec<(Option<String>, Option<i64>)>;

/// The table `orders` of the format version `format_version`, partitioned by
/// customer in a namespace `name` of its own, as Spark leaves it: it deletes
/// a row, partitions the table by the tens of `id` as well, inserts again,
/// and deletes a row of a file written under each of the two specs, one of
/// them from the file it deleted from before. With the namespace, the rows
/// Spark reads of the table afterwards.
fn delete_with_spark_under_two_partition_specs(
    harness: &Harness,
    name: &str,
    format_version: &str,
) -> (NamespaceIdent, CustomerIds) {
    let by_customer = UnboundPartitionSpec::builder()
        .with_spec_id(0)
        .add_partition_field(2, "customer", Transform::Identity)
        .unwrap()
        .build();
    let format_version = ("format-version".to_string(), format_version.to_string());
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(orders_schema())
        .partition_spec(by_customer)
        .properties(HashMap::from([format_version]))
        .build();
    let namespace = harness.namespace_for(name, creation);
    let printed = harness.query_spark(&format!(
        "ALTER TABLE {name}.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         INSERT INTO {name}.orders VALUES
             (1, 'ann', 1.0D), (2, 'ann', 2.0D), (3, 'bob', 3.0D), (4, 'bob', 4.0D), (5, 'cy', 5.0D);
         DELETE FROM {name}.orders WHERE id = 2;
         ALTER TABLE {name}.orders ADD PARTITION FIELD truncate(10, id);
         INSERT INTO {name}.orders VALUES
             (11, 'ann', 1.0D), (12, 'bob', 2.0D), (13, 'bob', 3.0D), (14, 'cy', 4.0D);
         DELETE FROM {name}.orders WHERE id IN (1, 4, 12);
         SELECT customer, id FROM {name}.orders ORDER BY id;"
    ));
    let rows = printed.iter().map(|row| {
        let (customer, id) = row.split_once('\t').expect("a customer and an id");
        (Some(customer.to_string()), Some(id.parse().unwrap()))
    });
    (namespace, rows.collect())
}

/// The partition specs the delete manifests that hold a live file of
/// `orders` in `namespace` were written under, and the formats of those
/// files.
fn list_delete_specs_and_formats(
    harness: &Harness,
    namespace: &NamespaceIdent,
) -> (BTreeSet<i32>, BTreeSet<String>) {
    let manifest_list = harness.manifest_list(namespace, "orders");
    let delete_manifests = manifest_list.entries().iter().filter(|manifest| {
        manifest.content == ManifestContentType::Deletes
            && (manifest.has_added_files() || manifest.has_existing_files())
    });
    let spec_ids = delete_manifests.map(|manifest| manifest.partition_spec_id);
    let delete_files = harness.list_delete_files(namespace, "orders");
    let formats = delete_files
        .iter()
        .map(|file| file.file_format().to_string());
    (spec_ids.collect(), formats.collect())
}

/// What Pivot reads of the `orders` table of the namespace `name`: its rows,
/// the ids of the customer `bob`, whose files are in a partition of each of
/// the table's specs, and the count of its rows.
fn read_orders_by_partition(harness: &Harness, name: &str) -> (CustomerIds, Vec<Option<i64>>, i64) {
    let (catalog, mut planner) = harness.pivot();
    let mut query = |sql: String| harness.query(&catalog, &mut planner, &sql);
    let scanned = query(format!(
        "SELECT customer, id FROM {name}.orders ORDER BY id"
    ));
    let of_bob = query(format!(
        "SELECT id FROM {name}.orders WHERE customer = 'bob' ORDER BY id"
    ));
    let counted = query(format!("SELECT COUNT(*) FROM {name}.orders"));
    let customers = string_column(&scanned, 0).into_iter();
    (
        customers.zip(int64_column(&scanned, 1)).collect(),
        int64_column(&of_bob, 0),
        int64_column(&counted, 0)[0].unwrap(),
    )
}

/// The ids among `rows` of the customer `bob`.
fn list_ids_of_bob(rows: &CustomerIds) -> Vec<Option<i64>> {
    let of_bob = rows
        .iter()
        .filter(|(customer, _)| customer.as_deref() == Some("bob"));
    of_bob.map(|(_, id)| *id).collect()
}

/// Spark files a position-delete file under the partition of the data file
/// it deletes from, in a delete manifest of that file's spec, also once the
/// table is written under another spec. A scan applies to each data file
/// the delete files of its own partition: it reads the rows Spark reads.
#[test]
fn position_deletes_spark_wrote_under_two_partition_specs_leave_the_rows_spark_reads() {
    let Some(harness) = harness() else { return };
    let (namespace, spark_rows) =
        delete_with_spark_under_two_partition_specs(&harness, "pd_specs", "2");

    let (scanned, of_bob, counted) = read_orders_by_partition(&harness, "pd_specs");

    let (delete_specs, delete_formats) = list_delete_specs_and_formats(&harness, &namespace);
    assert_eq!(delete_specs, BTreeSet::from([0, 1]));
    assert_eq!(delete_formats, BTreeSet::from(["parquet".to_string()]));
    assert_eq!(spark_rows.len(), 5);
    assert_eq!(scanned, spark_rows);
    assert_eq!(of_bob, list_ids_of_bob(&spark_rows));
    assert_eq!(counted, 5);
}

/// Spark files a deletion vector under the partition of its data file, in a
/// delete manifest of that file's spec, also when it writes the vector once
/// the table is written under another spec. A scan applies to each data
/// file the vector of its own partition: it reads the rows Spark reads.
#[test]
fn deletion_vectors_spark_wrote_under_two_partition_specs_leave_the_rows_spark_reads() {
    let Some(harness) = harness() else { return };
    let (namespace, spark_rows) =
        delete_with_spark_under_two_partition_specs(&harness, "dv_specs", "3");

    let (scanned, of_bob, counted) = read_orders_by_partition(&harness, "dv_specs");

    let (delete_specs, delete_formats) = list_delete_specs_and_formats(&harness, &namespace);
    assert_eq!(delete_specs, BTreeSet::from([0, 1]));
    assert_eq!(delete_formats, BTreeSet::from(["puffin".to_string()]));
    assert_eq!(spark_rows.len(), 5);
    assert_eq!(scanned, spark_rows);
    assert_eq!(of_bob, list_ids_of_bob(&spark_rows));
    assert_eq!(counted, 5);
}

#[test]
fn a_catalog_table_reads_through_a_pivot_query() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("sales", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2, 3], &["ann", "bob", "cy"], &[10.0, 20.0, 30.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[4, 5], &["dee", "eve"], &[40.0, 50.0]),
    );
    let (catalog, mut planner) = harness.pivot();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), sum(amount) FROM sales.orders WHERE customer <> 'bob'",
    );

    assert_eq!(int64_column(&batches, 0), [Some(4)]);
    assert_eq!(float64_column(&batches, 1), [Some(130.0)]);
}

#[test]
fn a_commit_after_the_first_query_is_read_once_the_catalog_refreshes() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("growing", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot();
    let before = harness.query(&catalog, &mut planner, "SELECT id FROM growing.orders");

    harness.append(
        &namespace,
        "orders",
        orders(&[2, 3], &["bob", "cy"], &[2.0, 3.0]),
    );
    let after = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM growing.orders ORDER BY id",
        |batches| total_rows(batches) == 3,
    );

    assert_eq!(total_rows(&before), 1);
    assert_eq!(int64_column(&after, 0), [Some(1), Some(2), Some(3)]);
}

#[test]
fn a_table_created_after_the_datastore_opened_is_served_once_the_catalog_refreshes() {
    let Some(harness) = harness() else { return };
    let (catalog, mut planner) = harness.pivot();
    let namespace = harness.namespace("late", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));

    let batches = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM late.orders",
        |batches| total_rows(batches) == 1,
    );

    assert_eq!(int64_column(&batches, 0), [Some(1)]);
}

#[test]
fn renamed_and_added_columns_read_by_field_id() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("evolving", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    // `customer` becomes `buyer`, `amount` is dropped, and `score` is added,
    // all under the field ids the first file was written with.
    let evolved = schema(
        1,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(2, "buyer", PrimitiveType::String),
            field(4, "score", PrimitiveType::Long),
        ],
    );
    harness.set_schema(&namespace, "orders", &evolved);
    let evolved_arrow = Arc::new(schema_to_arrow_schema(&evolved).unwrap());
    harness.append(
        &namespace,
        "orders",
        RecordBatch::try_new(
            evolved_arrow,
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(StringArray::from(vec!["cy"])),
                Arc::new(Int64Array::from(vec![7])),
            ],
        )
        .unwrap(),
    );
    let (catalog, mut planner) = harness.pivot();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT id, buyer, score FROM evolving.orders ORDER BY id",
    );

    assert_eq!(int64_column(&batches, 0), [Some(1), Some(2), Some(3)]);
    assert_eq!(
        string_column(&batches, 1),
        [
            Some("ann".to_string()),
            Some("bob".to_string()),
            Some("cy".to_string())
        ]
    );
    assert_eq!(int64_column(&batches, 2), [None, None, Some(7)]);
}

/// A footer is kept as it was reconciled with the columns the table
/// declared when a query read it. A query after the schema changed reads
/// the same file by the columns declared now.
#[test]
fn a_file_read_before_a_schema_change_reads_by_the_new_columns_after_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("reshaped", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let (catalog, mut planner) = harness.pivot();
    let before = harness.query(
        &catalog,
        &mut planner,
        "SELECT customer FROM reshaped.orders ORDER BY id",
    );

    // `customer` becomes `buyer`, `amount` is dropped, and `score` is added.
    let evolved = schema(
        1,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(2, "buyer", PrimitiveType::String),
            field(4, "score", PrimitiveType::Long),
        ],
    );
    harness.set_schema(&namespace, "orders", &evolved);
    let after = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT buyer, score FROM reshaped.orders ORDER BY id",
        |batches| total_rows(batches) == 2,
    );

    let customers = [Some("ann".to_string()), Some("bob".to_string())];
    assert_eq!(string_column(&before, 0), customers);
    assert_eq!(string_column(&after, 0), customers);
    assert_eq!(int64_column(&after, 1), [None, None]);
}

#[test]
fn a_v3_table_reads_with_null_for_a_column_its_older_files_predate() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("v3", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let evolved = schema(
        1,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(2, "customer", PrimitiveType::String),
            field(3, "amount", PrimitiveType::Double),
            field(4, "score", PrimitiveType::Long),
        ],
    );
    harness.set_schema(&namespace, "orders", &evolved);
    let evolved_arrow = Arc::new(schema_to_arrow_schema(&evolved).unwrap());
    harness.append(
        &namespace,
        "orders",
        RecordBatch::try_new(
            evolved_arrow,
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(StringArray::from(vec!["cy"])),
                Arc::new(Float64Array::from(vec![3.0])),
                Arc::new(Int64Array::from(vec![9])),
            ],
        )
        .unwrap(),
    );
    let (catalog, mut planner) = harness.pivot();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT id, score FROM v3.orders ORDER BY id",
    );

    assert_eq!(
        harness
            .load(&namespace, "orders")
            .metadata()
            .format_version(),
        FormatVersion::V3
    );
    assert_eq!(int64_column(&batches, 0), [Some(1), Some(2), Some(3)]);
    assert_eq!(int64_column(&batches, 1), [None, None, Some(9)]);
}

#[test]
fn a_column_with_an_initial_default_refuses_the_table_by_name() {
    let Some(harness) = harness() else { return };
    let scored = schema(
        0,
        vec![
            field(1, "id", PrimitiveType::Long),
            Arc::new(
                NestedField::optional(2, "score", Type::Primitive(PrimitiveType::Long))
                    .with_initial_default(Literal::long(7)),
            ),
        ],
    );
    let namespace = harness.v3_namespace("defaults", "orders", scored);
    let (catalog, mut planner) = harness.pivot();

    let error = harness.plan_error(&catalog, &mut planner, "SELECT id FROM defaults.orders");
    harness.drop_table(&namespace, "orders");

    assert!(
        error.contains("score") && error.contains("initial default"),
        "{error}"
    );
}

#[test]
fn a_query_over_only_a_newer_column_returns_null_for_older_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("widened", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let mut fields = orders_schema().as_struct().fields().to_vec();
    fields.push(field(4, "score", PrimitiveType::Long));
    let widened = schema(1, fields);
    harness.set_schema(&namespace, "orders", &widened);
    let (catalog, mut planner) = harness.pivot();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), count(score) FROM widened.orders",
    );

    assert_eq!(int64_column(&batches, 0), [Some(2)]);
    assert_eq!(int64_column(&batches, 1), [Some(0)]);
}

#[test]
fn a_predicate_on_an_added_column_keeps_the_files_that_predate_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("evolved", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let mut fields = orders_schema().as_struct().fields().to_vec();
    fields.push(field(4, "score", PrimitiveType::Long));
    let widened = schema(1, fields);
    harness.set_schema(&namespace, "orders", &widened);
    let widened_arrow = Arc::new(schema_to_arrow_schema(&widened).unwrap());
    harness.append(
        &namespace,
        "orders",
        RecordBatch::try_new(
            widened_arrow,
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(StringArray::from(vec!["cy"])),
                Arc::new(Float64Array::from(vec![3.0])),
                Arc::new(Int64Array::from(vec![9])),
            ],
        )
        .unwrap(),
    );
    let (catalog, mut planner) = harness.pivot();

    // The first file's manifest knows nothing of `score`: no bound and no
    // null count. It reads as NULL there, so a comparison finds only the
    // newer file's row, IS NULL finds the older rows, and the extremes come
    // from the one file that holds the column.
    let above = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM evolved.orders WHERE score > 5",
    );
    let missing = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM evolved.orders WHERE score IS NULL ORDER BY id",
    );
    let extremes = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(score), max(score), count(score) FROM evolved.orders",
    );

    assert_eq!(int64_column(&above, 0), [Some(3)]);
    assert_eq!(int64_column(&missing, 0), [Some(1), Some(2)]);
    assert_eq!(int64_column(&extremes, 0), [Some(9)]);
    assert_eq!(int64_column(&extremes, 1), [Some(9)]);
    assert_eq!(int64_column(&extremes, 2), [Some(1)]);
}

/// Spark names the schema a manifest was written under only inside the
/// schema the manifest holds, and the files it adds after `ALTER TABLE` hold
/// the new column: a comparison with it finds their rows, beside an older
/// file that reads as NULL.
#[test]
fn a_predicate_on_a_column_spark_added_finds_the_rows_spark_inserted() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("spark_evolved", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.spark_sql(
        "ALTER TABLE spark_evolved.orders ADD COLUMN region STRING;
         INSERT INTO spark_evolved.orders VALUES (2, 'bob', 2.0, 'eu'), (3, 'cy', 3.0, 'us');",
    );
    let (catalog, mut planner) = harness.pivot();

    let [in_europe, with_region, without_region] =
        ["region = 'eu'", "region IS NOT NULL", "region IS NULL"].map(|condition| {
            let sql = format!("SELECT id FROM spark_evolved.orders WHERE {condition} ORDER BY id");
            int64_column(&harness.query(&catalog, &mut planner, &sql), 0)
        });

    assert_eq!(in_europe, [Some(2)]);
    assert_eq!(with_region, [Some(2), Some(3)]);
    assert_eq!(without_region, [Some(1)]);
}

#[test]
fn missing_tables_and_nested_namespaces_do_not_bind() {
    let Some(harness) = harness() else { return };
    let _namespace = harness.namespace("present", "orders", orders_schema());
    let nested = NamespaceIdent::from_strs(["present", "inner"]).unwrap();
    harness
        .block_on(harness.writer.create_namespace(&nested, HashMap::new()))
        .unwrap();
    harness
        .block_on(
            harness.writer.create_table(
                &nested,
                TableCreation::builder()
                    .name("orders".to_string())
                    .schema(orders_schema())
                    .build(),
            ),
        )
        .unwrap();
    let (catalog, mut planner) = harness.pivot();

    let missing_table = harness.plan_error(&catalog, &mut planner, "SELECT * FROM present.nope");
    let nested_namespace = harness.plan_error(
        &catalog,
        &mut planner,
        r#"SELECT * FROM "present.inner".orders"#,
    );
    let present = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM present.orders",
    );

    assert!(missing_table.contains("nope"), "{missing_table}");
    assert!(
        nested_namespace.contains("present.inner"),
        "{nested_namespace}"
    );
    assert_eq!(int64_column(&present, 0), [Some(0)]);
}

/// `id BIGINT NOT NULL` beside one column of every kind no scan reads: a
/// list, a map, a struct, a uuid and a binary.
fn unreadable_columns_schema() -> Schema {
    // The ids are the ones a catalog assigns: the columns first, then the
    // fields nested in them.
    let string = || Type::Primitive(PrimitiveType::String);
    let tags = ListType::new(Arc::new(NestedField::list_element(7, string(), true)));
    let labels = MapType::new(
        Arc::new(NestedField::map_key_element(8, string())),
        Arc::new(NestedField::map_value_element(9, string(), true)),
    );
    let origin = StructType::new(vec![field(10, "city", PrimitiveType::String)]);
    schema(
        0,
        vec![
            field(1, "id", PrimitiveType::Long),
            Arc::new(NestedField::optional(2, "tags", Type::List(tags))),
            Arc::new(NestedField::optional(3, "labels", Type::Map(labels))),
            Arc::new(NestedField::optional(4, "origin", Type::Struct(origin))),
            field(5, "token", PrimitiveType::Uuid),
            field(6, "payload", PrimitiveType::Binary),
        ],
    )
}

/// Rows of [`unreadable_columns_schema`] with the given ids, every other
/// column NULL.
fn rows_with_unreadable_columns(ids: &[i64]) -> RecordBatch {
    let schema = Arc::new(schema_to_arrow_schema(&unreadable_columns_schema()).unwrap());
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(ids.to_vec()))];
    for field in &schema.fields()[1..] {
        columns.push(new_null_array(field.data_type(), ids.len()));
    }
    RecordBatch::try_new(schema, columns).unwrap()
}

#[test]
fn a_table_holding_columns_no_scan_reads_serves_its_other_columns() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("odd", "events", unreadable_columns_schema());
    harness.append(&namespace, "events", rows_with_unreadable_columns(&[1, 2]));
    let (catalog, mut planner) = harness.pivot();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM odd.events ORDER BY id",
    );

    harness.drop_table(&namespace, "events");
    harness.drop_namespace(&namespace);

    assert_eq!(int64_column(&rows, 0), [Some(1), Some(2)]);
}

#[test]
fn a_query_reading_a_column_no_scan_reads_is_refused_naming_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("odder", "events", unreadable_columns_schema());
    let (catalog, mut planner) = harness.pivot();

    let errors: Vec<String> = ["tags", "labels", "origin", "token", "payload"]
        .iter()
        .map(|column| format!("SELECT {column} FROM odder.events"))
        .map(|sql| harness.plan_error(&catalog, &mut planner, &sql))
        .collect();

    harness.drop_table(&namespace, "events");
    harness.drop_namespace(&namespace);

    assert!(
        errors[0].contains("\"tags\" has type VARCHAR[]"),
        "{errors:?}"
    );
    assert!(
        errors[1].contains("\"labels\" has type MAP(VARCHAR, VARCHAR)"),
        "{errors:?}"
    );
    assert!(
        errors[2].contains("\"origin\" has type STRUCT("),
        "{errors:?}"
    );
    assert!(errors[3].contains("\"token\" has type UUID"), "{errors:?}");
    assert!(
        errors[4].contains("\"payload\" has type BLOB"),
        "{errors:?}"
    );
}

#[test]
fn a_column_no_scan_reads_is_named_under_a_limit_and_in_a_filter() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("oddly", "events", unreadable_columns_schema());
    harness.append(&namespace, "events", rows_with_unreadable_columns(&[1, 2]));
    let (catalog, mut planner) = harness.pivot();

    let errors: Vec<String> = [
        "SELECT tags FROM oddly.events ORDER BY id LIMIT 1",
        "SELECT origin.city FROM oddly.events ORDER BY id LIMIT 1",
        "SELECT id FROM oddly.events WHERE token IS NOT NULL",
    ]
    .iter()
    .map(|sql| harness.plan_error(&catalog, &mut planner, sql))
    .collect();

    harness.drop_table(&namespace, "events");
    harness.drop_namespace(&namespace);

    assert!(errors[0].contains("\"tags\" has type"), "{errors:?}");
    assert!(errors[1].contains("\"origin\" has type"), "{errors:?}");
    assert!(errors[2].contains("\"token\" has type"), "{errors:?}");
}

#[test]
fn an_insert_into_a_table_holding_a_column_no_writer_encodes_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("oddest", "events", unreadable_columns_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness.plan_error(
        &catalog,
        &mut planner,
        "INSERT INTO oddest.events (id) VALUES (1)",
    );

    harness.drop_table(&namespace, "events");
    harness.drop_namespace(&namespace);

    assert!(
        error.contains("cannot write") && error.contains("tags"),
        "{error}"
    );
}

#[test]
fn s3_keys_in_the_tables_storage_properties_open_its_stores() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("vended", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    // The fixture vends nothing, so the keys enter the same merged storage
    // properties through the client's own configuration instead.
    let keys = HashMap::from([
        (
            "s3.access-key-id".to_string(),
            std::env::var("AWS_ACCESS_KEY_ID").unwrap(),
        ),
        (
            "s3.secret-access-key".to_string(),
            std::env::var("AWS_SECRET_ACCESS_KEY").unwrap(),
        ),
        (
            "s3.region".to_string(),
            std::env::var("AWS_REGION").unwrap(),
        ),
        (
            "s3.endpoint".to_string(),
            std::env::var("AWS_ENDPOINT_URL").unwrap(),
        ),
    ]);
    let (catalog, mut planner) = harness.pivot_with(keys, Arc::new(NoStoreFactory));

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM vended.orders ORDER BY id",
    );

    assert_eq!(int64_column(&batches, 0), [Some(1), Some(2)]);
}

#[test]
fn without_vended_credentials_the_store_factory_opens_the_roots() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unvended", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(NoStoreFactory));

    let error = harness.plan_error(&catalog, &mut planner, "SELECT id FROM unvended.orders");

    assert!(error.contains("no credentials were vended"), "{error}");
}

#[test]
fn the_datastore_describes_its_tables_to_the_system_catalog() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("described", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2, 3], &["ann", "bob", "cy"], &[1.0, 2.0, 3.0]),
    );
    let (catalog, _) = harness.pivot();
    let datastore = catalog.get_datastore(DATASTORE).unwrap().clone();

    let tables = datastore.begin_transaction().tables().unwrap();

    let orders = tables
        .iter()
        .find(|table| table.name == SchemaQualifiedTableName::new("described", "orders"))
        .expect("the described namespace's table is listed");
    assert_eq!(orders.total_rows, 3);
    assert_eq!(orders.files.len(), 1);
    assert!(
        orders.files[0].path.starts_with(WAREHOUSE),
        "{}",
        orders.files[0].path
    );
    assert_eq!(
        orders
            .columns
            .iter()
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>(),
        ["id", "customer", "amount"]
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&orders.files[0].min_max_stats).unwrap(),
        serde_json::json!({
            "id": { "min": 1, "max": 3 },
            "customer": { "min": "ann", "max": "cy" },
            "amount": { "min": 1.0, "max": 3.0 },
        })
    );
}

#[test]
fn a_dropped_table_is_gone_once_the_catalog_refreshes() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("dropping", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot();
    let before = harness.query(&catalog, &mut planner, "SELECT id FROM dropping.orders");

    harness.drop_table(&namespace, "orders");
    let error = harness.plan_error_naming_until(
        &catalog,
        &mut planner,
        "SELECT id FROM dropping.orders",
        "orders",
    );

    assert_eq!(total_rows(&before), 1);
    assert!(error.contains("orders"), "{error}");
}

#[test]
fn a_dropped_schema_is_gone_once_the_catalog_refreshes() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("vanishing", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let before = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM vanishing.orders",
    );

    harness.drop_table(&namespace, "orders");
    harness.drop_namespace(&namespace);
    let error = harness.plan_error_naming_until(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM vanishing.orders",
        "vanishing",
    );

    assert_eq!(int64_column(&before, 0), [Some(0)]);
    assert!(error.contains("vanishing"), "{error}");
}

#[test]
fn a_table_that_could_not_be_indexed_is_left_out_of_the_listing() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unindexed", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    // Every table's store fails to open, so none is indexed.
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(NoStoreFactory));
    let datastore = catalog.get_datastore(DATASTORE).unwrap().clone();

    let listed = datastore.begin_transaction().tables().unwrap();
    let error = harness.plan_error(&catalog, &mut planner, "SELECT id FROM unindexed.orders");

    assert!(
        !listed
            .iter()
            .any(|table| table.name == SchemaQualifiedTableName::new("unindexed", "orders")),
        "an unindexed table was listed"
    );
    assert!(error.contains("no credentials were vended"), "{error}");
}

#[test]
fn a_filter_prunes_across_several_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("multi", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[5, 6], &["ed", "flo"], &[5.0, 6.0]),
    );
    let (catalog, mut planner) = harness.pivot();

    let above = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), CAST(sum(id) AS BIGINT) FROM multi.orders WHERE id > 2",
    );
    let middle = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM multi.orders WHERE id BETWEEN 3 AND 4 ORDER BY id",
    );

    assert_eq!(int64_column(&above, 0), [Some(4)]);
    assert_eq!(int64_column(&above, 1), [Some(18)]);
    assert_eq!(int64_column(&middle, 0), [Some(3), Some(4)]);
}

#[test]
fn a_predicate_no_file_can_match_returns_an_empty_result_with_its_columns() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nomatch", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    // Every file's `id` bounds sit below 100, so the manifests prune them all
    // and no footer is read; the scan still shapes the projected columns.
    let count = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM nomatch.orders WHERE id > 100",
    );
    let transaction = catalog.begin_transaction();
    let plan = planner
        .plan(
            "SELECT id, customer FROM nomatch.orders WHERE id > 100",
            transaction.clone(),
        )
        .unwrap();
    let rows = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();

    assert!(reads.take().iter().all(|path| !path.ends_with(".parquet")));
    assert_eq!(int64_column(&count, 0), [Some(0)]);
    assert_eq!(total_rows(&rows), 0);
    assert_eq!(plan.output_names, ["id", "customer"]);
}

#[test]
fn a_predicate_keeping_one_file_reads_it_and_late_materializes_from_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("onefile", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[5, 6], &["ed", "flo"], &[5.0, 6.0]),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    // Equality admits only the third file. The ordered limit admits two files
    // and materializes its row using the scan's row-group indexes.
    let one = harness.query(
        &catalog,
        &mut planner,
        "SELECT customer FROM onefile.orders WHERE id = 5",
    );
    let first_reads = reads.take();
    let transaction = catalog.begin_transaction();
    let plan = planner
        .plan(
            "SELECT customer FROM onefile.orders WHERE id > 2 ORDER BY id LIMIT 1",
            transaction.clone(),
        )
        .unwrap();
    let plan_text = plan.to_string();
    let ranked = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let ranked_reads = reads.take();

    assert!(plan_text.contains("Materialize"), "{plan_text}");
    assert_eq!(
        first_reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1
    );
    let footers = ranked_reads
        .iter()
        .filter(|path| path.ends_with(".parquet"))
        .collect::<Vec<_>>();
    assert_eq!(footers.len(), 2, "{ranked_reads:?}");
    let mut unique_footers = footers.clone();
    unique_footers.sort_unstable();
    unique_footers.dedup();
    assert_eq!(unique_footers.len(), 2, "{ranked_reads:?}");
    for path in unique_footers {
        assert_eq!(footers.iter().filter(|&footer| *footer == path).count(), 1);
    }

    assert_eq!(string_column(&one, 0), [Some("ed".to_string())]);
    assert_eq!(string_column(&ranked, 0), [Some("cy".to_string())]);
}

#[test]
fn late_materialization_preserves_row_indexes_across_files_and_row_groups() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("ordered_groups", "orders", orders_schema());
    for (ids, customers) in [
        ([1, 4], ["ann", "di"]),
        ([2, 5], ["bob", "ed"]),
        ([3, 6], ["cy", "flo"]),
    ] {
        harness.append_in_row_groups(
            &namespace,
            "orders",
            orders(&ids, &customers, &[1.0, 2.0]),
            1,
        );
    }
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let transaction = catalog.begin_transaction();

    // Prepare a narrower binding before independently preparing the wider scan.
    let first = planner
        .plan(
            "SELECT customer FROM ordered_groups.orders WHERE id = 5",
            transaction.clone(),
        )
        .unwrap()
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let plan = planner
        .plan(
            "SELECT customer FROM ordered_groups.orders WHERE id >= 2 ORDER BY id DESC LIMIT 5",
            transaction.clone(),
        )
        .unwrap();
    let plan_text = plan.to_string();
    let rows = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let reads = reads.take();

    assert!(plan_text.contains("Materialize"), "{plan_text}");
    assert_eq!(string_column(&first, 0), [Some("ed".to_string())]);
    assert_eq!(
        string_column(&rows, 0),
        ["flo", "ed", "di", "cy", "bob"].map(|name| Some(name.to_string()))
    );
    assert_eq!(
        reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        5,
        "{reads:?}"
    );
}

#[test]
fn min_and_max_return_exact_values_across_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("bounds", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[5, 6], &["ed", "flo"], &[5.0, 6.0]),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let extremes = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id), min(customer), max(customer), min(amount), max(amount) \
         FROM bounds.orders",
    );

    assert_eq!(int64_column(&extremes, 0), [Some(1)]);
    assert_eq!(int64_column(&extremes, 1), [Some(6)]);
    assert_eq!(string_column(&extremes, 2), [Some("ann".to_string())]);
    assert_eq!(string_column(&extremes, 3), [Some("flo".to_string())]);
    assert_eq!(float64_column(&extremes, 4), [Some(1.0)]);
    assert_eq!(float64_column(&extremes, 5), [Some(6.0)]);
    assert_eq!(
        reads
            .take()
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        3,
        "the scan fallback must reuse metadata loaded for the integer aggregates"
    );
}

#[test]
fn multiple_column_aggregates_load_metadata_once() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("cached_bounds", "events", events_schema());
    harness.append(&namespace, "events", events(&[1, 2], &[30, 40]));
    harness.append(&namespace, "events", events(&[3, 4], &[10, 20]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        r#"SELECT min(id), max(id), min("at"), max("at") FROM cached_bounds.events"#,
    );
    let paths = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(int64_column(&rows, 1), [Some(4)]);
    assert_eq!(
        column::<arrow_array::types::TimestampMicrosecondType>(&rows, 2),
        [Some(10)]
    );
    assert_eq!(
        column::<arrow_array::types::TimestampMicrosecondType>(&rows, 3),
        [Some(40)]
    );
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        2,
        "{paths:?}"
    );
    assert_eq!(
        paths.iter().filter(|path| path.ends_with(".avro")).count(),
        3,
        "one list and two manifests: {paths:?}"
    );
}

#[test]
fn missing_statistics_reuse_loaded_metadata_for_the_scan() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("missing_bounds", "orders", orders_schema());
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[1, 60, 100], &["ann", "bob", "cy"], &[1.0, 2.0, 3.0]),
        None,
        WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
            .build(),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id) FROM missing_bounds.orders",
    );
    let paths = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(int64_column(&rows, 1), [Some(100)]);
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{paths:?}"
    );
}

#[test]
fn concurrent_clones_share_one_metadata_load() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("concurrent_bounds", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let reads = ReadLog::default();
    let (catalog, _) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let transaction = catalog.begin_transaction();
    let reference = planner::catalog::TableReference {
        datastore: DATASTORE.to_string(),
        schema: "concurrent_bounds".to_string(),
        table: "orders".to_string(),
    };
    let binding = transaction.bind_table(&reference).unwrap().unwrap();
    let bindings: Vec<_> = (0..8).map(|_| binding.clone_box()).collect();
    let barrier = std::sync::Barrier::new(bindings.len());
    reads.take();

    let bounds = std::thread::scope(|scope| {
        let tasks: Vec<_> = bindings
            .iter()
            .map(|binding| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    let (lower, upper) = binding.column_min_max(0).unwrap();
                    (
                        lower.into_inner().as_primitive::<Int64Type>().value(0),
                        upper.into_inner().as_primitive::<Int64Type>().value(0),
                    )
                })
            })
            .collect();
        tasks
            .into_iter()
            .map(|task| task.join().unwrap())
            .collect::<Vec<_>>()
    });
    let paths = reads.take();

    assert_eq!(bounds, vec![(1, 2); 8]);
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{paths:?}"
    );
    assert_eq!(
        paths.iter().filter(|path| path.ends_with(".avro")).count(),
        1,
        "the clones read the table's one manifest once between them: {paths:?}"
    );
}

#[test]
fn a_table_bound_after_concurrent_queries_missed_a_manifest_reads_it_no_more() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("separate_queries", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let reads = ReadLog::default();
    let (catalog, _) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let bindings: Vec<_> = (0..8)
        .map(|_| bind_orders(&catalog, "separate_queries"))
        .collect();
    let barrier = std::sync::Barrier::new(bindings.len());
    reads.take();

    std::thread::scope(|scope| {
        for binding in &bindings {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                binding.column_min_max(0).unwrap();
            });
        }
    });
    let concurrent_reads = reads.take();
    bind_orders(&catalog, "separate_queries")
        .column_min_max(0)
        .unwrap();
    let later_reads = reads.take();

    // Queries that miss a manifest at the same time each read it, once.
    let mut manifests_read = list_manifests_among(&concurrent_reads);
    assert!(
        manifests_read.len() <= bindings.len(),
        "{concurrent_reads:?}"
    );
    manifests_read.dedup();
    assert_eq!(manifests_read.len(), 1, "{concurrent_reads:?}");
    assert!(
        list_manifests_among(&later_reads).is_empty(),
        "{later_reads:?}"
    );
}

#[test]
fn failed_metadata_loads_can_be_retried() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("retry_metadata", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let transaction = catalog.begin_transaction();
    let plan = planner
        .plan("SELECT id FROM retry_metadata.orders", transaction.clone())
        .unwrap();
    reads.fail_next_footer();

    let error = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .err()
        .expect("the first load must fail");
    let rows = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let loaded_paths = reads.take();
    let repeated = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();

    assert!(
        error.to_string().contains("injected footer read failure"),
        "{error}"
    );
    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(int64_column(&repeated, 0), [Some(1)]);
    assert_eq!(
        loaded_paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        2,
        "one failure and one successful load: {loaded_paths:?}"
    );
    assert!(
        reads.take().is_empty(),
        "the successful retry must be cached"
    );
}

#[test]
fn min_and_max_under_a_filter_come_from_the_pruned_scan() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("filtered", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[5, 6], &["ed", "flo"], &[5.0, 6.0]),
    );
    let (catalog, mut planner) = harness.pivot();

    // The surviving [3, 4] row group has minimum 3, but the filter admits only 4.
    // Its metadata cannot answer the filtered aggregate directly.
    let above = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id), count(*) FROM filtered.orders WHERE id > 3",
    );
    let one_file = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id), min(customer) FROM filtered.orders WHERE id BETWEEN 3 AND 4",
    );
    let none = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id), count(*) FROM filtered.orders WHERE id > 100",
    );

    assert_eq!(int64_column(&above, 0), [Some(4)]);
    assert_eq!(int64_column(&above, 1), [Some(6)]);
    assert_eq!(int64_column(&above, 2), [Some(3)]);
    assert_eq!(int64_column(&one_file, 0), [Some(3)]);
    assert_eq!(int64_column(&one_file, 1), [Some(4)]);
    assert_eq!(string_column(&one_file, 2), [Some("cy".to_string())]);
    assert_eq!(int64_column(&none, 0), [None]);
    assert_eq!(int64_column(&none, 1), [None]);
    assert_eq!(int64_column(&none, 2), [Some(0)]);
}

#[test]
fn row_groups_of_a_surviving_file_are_pruned_by_their_own_stats() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("grouped", "orders", orders_schema());
    // One file of three row groups, two rows each: its manifest bounds span
    // ids 1 to 6, so no filter below prunes the file itself; only its row
    // groups' footer statistics can narrow what is read.
    harness.append_in_row_groups(
        &namespace,
        "orders",
        orders(
            &[1, 2, 3, 4, 5, 6],
            &["ann", "bob", "cy", "di", "ed", "flo"],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ),
        2,
    );
    let (catalog, mut planner) = harness.pivot();

    let all = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), min(id), max(id) FROM grouped.orders",
    );
    let middle = harness.query(
        &catalog,
        &mut planner,
        "SELECT id, customer FROM grouped.orders WHERE id BETWEEN 3 AND 4 ORDER BY id",
    );
    let top = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), min(id), min(customer) FROM grouped.orders WHERE id > 4",
    );

    assert_eq!(int64_column(&all, 0), [Some(6)]);
    assert_eq!(int64_column(&all, 1), [Some(1)]);
    assert_eq!(int64_column(&all, 2), [Some(6)]);
    assert_eq!(int64_column(&middle, 0), [Some(3), Some(4)]);
    assert_eq!(
        string_column(&middle, 1),
        [Some("cy".to_string()), Some("di".to_string())]
    );
    assert_eq!(int64_column(&top, 0), [Some(2)]);
    assert_eq!(int64_column(&top, 1), [Some(5)]);
    assert_eq!(string_column(&top, 2), [Some("ed".to_string())]);
}

#[test]
fn an_ordered_limit_reads_the_row_it_selects_across_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("ranked", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 9.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    let (catalog, mut planner) = harness.pivot();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT id, customer FROM ranked.orders ORDER BY amount DESC LIMIT 1",
    );

    assert_eq!(int64_column(&batches, 0), [Some(2)]);
    assert_eq!(string_column(&batches, 1), [Some("bob".to_string())]);
}

#[test]
fn a_partitioned_table_reports_its_partition_and_reads_by_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "parted",
        "orders",
        orders_schema(),
        2,
        "customer",
        Transform::Identity,
    );
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "ann"], &[1.0, 2.0]),
        Some(vec![Some(Literal::string("ann"))]),
        WriterProperties::default(),
    );
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[3], &["bob"], &[3.0]),
        Some(vec![Some(Literal::string("bob"))]),
        WriterProperties::default(),
    );
    let (catalog, mut planner) = harness.pivot();
    let datastore = catalog.get_datastore(DATASTORE).unwrap().clone();

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM parted.orders WHERE customer = 'ann'",
    );
    let tables = datastore.begin_transaction().tables().unwrap();

    assert_eq!(int64_column(&batches, 0), [Some(2)]);
    let orders = tables
        .iter()
        .find(|table| table.name == SchemaQualifiedTableName::new("parted", "orders"))
        .expect("the partitioned table is listed");
    assert_eq!(orders.partition_by, ["customer"]);
    let mut partitions: Vec<&str> = orders
        .files
        .iter()
        .map(|file| file.partition.as_str())
        .collect();
    partitions.sort_unstable();
    assert_eq!(partitions, ["customer=ann", "customer=bob"]);
    assert!(
        orders
            .columns
            .iter()
            .any(|column| column.name == "customer" && column.is_partition_key),
        "customer is the partition key"
    );
}

#[test]
fn a_compacted_table_reads_only_the_rewritten_file() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("compacted", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.append(
        &namespace,
        "orders",
        orders(&[3, 4], &["cy", "di"], &[3.0, 4.0]),
    );
    let (catalog, mut planner) = harness.pivot();
    let datastore = catalog.get_datastore(DATASTORE).unwrap().clone();
    let name = SchemaQualifiedTableName::new("compacted", "orders");
    let files_of = |datastore: &Arc<dyn Datastore>| {
        let tables = datastore.clone().begin_transaction().tables().unwrap();
        let table = tables.iter().find(|table| table.name == name).unwrap();
        table.files.len()
    };
    let before = files_of(&datastore);

    harness.compact(
        &namespace,
        "orders",
        orders(
            &[1, 2, 3, 4],
            &["ann", "bob", "cy", "di"],
            &[1.0, 2.0, 3.0, 4.0],
        ),
    );
    let deadline = Instant::now() + REFRESH_TIMEOUT;
    while files_of(&datastore) != 1 {
        assert!(Instant::now() < deadline, "the compaction was not seen");
        std::thread::sleep(Duration::from_millis(50));
    }
    let after = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*), CAST(sum(id) AS BIGINT) FROM compacted.orders",
    );

    assert_eq!(before, 2);
    assert_eq!(int64_column(&after, 0), [Some(4)]);
    assert_eq!(int64_column(&after, 1), [Some(10)]);
}

#[test]
fn a_bucket_partition_prunes_files_by_the_constants_bucket() {
    let Some(harness) = harness() else { return };
    let buckets = Transform::Bucket(8);
    let namespace = harness.partitioned_namespace(
        "bucketed",
        "orders",
        orders_schema(),
        1,
        "id_bucket",
        buckets,
    );
    let bucket_of_5 = bucket_of(&buckets, 5);
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[5], &["ann"], &[5.0]),
        Some(vec![Some(Literal::int(bucket_of_5))]),
        WriterProperties::default(),
    );
    let other_bucket = (1..=4)
        .map(|id| bucket_of(&buckets, id))
        .find(|bucket| *bucket != bucket_of_5)
        .unwrap();
    let below = (1..=4)
        .find(|id| bucket_of(&buckets, *id) == other_bucket)
        .unwrap();
    let above = (6..100)
        .find(|id| bucket_of(&buckets, *id) == other_bucket)
        .unwrap();
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[below, above], &["bob", "cy"], &[1.0, 6.0]),
        Some(vec![Some(Literal::int(other_bucket))]),
        WriterProperties::default(),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let equal = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM bucketed.orders WHERE id = 5",
    );
    let equal_reads = reads.take();
    let range = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM bucketed.orders WHERE id > 0",
    );

    assert_eq!(
        equal_reads
            .iter()
            .filter(|path| path.ends_with(".avro"))
            .count(),
        2,
        "the list and the manifest of the constant's bucket: {equal_reads:?}"
    );
    assert_eq!(
        equal_reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1
    );
    assert_eq!(int64_column(&equal, 0), [Some(1)]);
    // A bucket carries no range, so the range reads both files.
    assert_eq!(int64_column(&range, 0), [Some(3)]);
}

#[test]
fn a_day_partition_keeps_the_file_holding_the_boundary_row() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "daily",
        "events",
        events_schema(),
        2,
        "at_day",
        Transform::Day,
    );
    const MICROS_PER_DAY: i64 = 86_400_000_000;
    const MICROS_PER_HOUR: i64 = 3_600_000_000;
    let (jan_1, jan_2) = (18_262, 18_263);
    let day = |days: i32| Some(vec![Some(Literal::Primitive(PrimitiveLiteral::Int(days)))]);
    let midnight = |days: i32| i64::from(days) * MICROS_PER_DAY;
    harness.append_to_partition(
        &namespace,
        "events",
        events(
            &[1, 2],
            &[midnight(jan_1), midnight(jan_1) + MICROS_PER_HOUR],
        ),
        day(jan_1),
        WriterProperties::default(),
    );
    harness.append_to_partition(
        &namespace,
        "events",
        events(
            &[3, 4],
            &[midnight(jan_2), midnight(jan_2) + MICROS_PER_HOUR],
        ),
        day(jan_2),
        WriterProperties::default(),
    );
    let (catalog, mut planner) = harness.pivot();
    let count_where = |planner: &mut Planner, condition: &str| {
        let batches = harness.query(
            &catalog,
            planner,
            &format!(r#"SELECT count(*) FROM daily.events WHERE "at" {condition}"#),
        );
        int64_column(&batches, 0)[0]
    };

    let before_jan_2 = count_where(&mut planner, "< TIMESTAMP '2020-01-02 00:00:00'");
    let up_to_jan_2 = count_where(&mut planner, "<= TIMESTAMP '2020-01-02 00:00:00'");
    let from_jan_2 = count_where(&mut planner, ">= TIMESTAMP '2020-01-02 00:00:00'");
    let after_jan_1_one_am = count_where(&mut planner, "> TIMESTAMP '2020-01-01 01:00:00'");

    assert_eq!(before_jan_2, Some(2));
    assert_eq!(up_to_jan_2, Some(3));
    assert_eq!(from_jan_2, Some(2));
    assert_eq!(after_jan_1_one_am, Some(2));
}

#[test]
fn partition_values_prune_files_with_overlapping_bounds_in_one_manifest() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "partition_files",
        "orders",
        orders_schema(),
        2,
        "customer",
        Transform::Identity,
    );
    let table = harness.load(&namespace, "orders");
    harness.block_on(async {
        let mut files = Vec::new();
        for customer in ["ann", "bob"] {
            let key = PartitionKey::new(
                table.metadata().default_partition_spec().as_ref().clone(),
                table.metadata().current_schema().clone(),
                Struct::from_iter([Some(Literal::string(customer))]),
            );
            // Disabling column statistics makes the partition tuple the only
            // way to distinguish these files before reading their footers.
            let properties = WriterProperties::builder()
                .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
                .build();
            files.extend(
                harness
                    .write_data_files(
                        &table,
                        orders(&[1], &[customer], &[1.0]),
                        Some(key),
                        properties,
                    )
                    .await,
            );
        }
        let transaction = Transaction::new(&table);
        transaction
            .fast_append()
            .add_data_files(files)
            .apply(transaction)
            .unwrap()
            .commit(&harness.writer)
            .await
            .unwrap();
    });
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM partition_files.orders WHERE customer = 'ann'",
    );
    let reads = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(
        reads.iter().filter(|path| path.ends_with(".avro")).count(),
        2,
        "{reads:?}"
    );
    assert_eq!(
        reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{reads:?}"
    );
}

#[test]
fn a_scan_of_many_partitions_reads_the_one_manifest_recording_their_files_once() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "many_partitions",
        "orders",
        orders_schema(),
        1,
        "id",
        Transform::Identity,
    );
    let (writer, mut writer_planner) = harness.pivot();
    let orders: Vec<String> = (0..40).map(|id| format!("({id}, 'ann', 1.0)")).collect();
    let insert = format!(
        "INSERT INTO many_partitions.orders VALUES {}",
        orders.join(", ")
    );
    harness
        .execute(&writer, &mut writer_planner, &insert)
        .unwrap();
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM many_partitions.orders WHERE id >= 0 AND id < 40",
    );
    let reads = reads.take();

    assert_eq!(total_rows(&rows), 40);
    assert_eq!(
        harness.manifest_list(&namespace, "orders").entries().len(),
        1
    );
    assert_eq!(
        reads.iter().filter(|path| path.ends_with(".avro")).count(),
        2,
        "the manifest list and the manifest, each read once: {reads:?}"
    );
}

#[test]
fn separate_bindings_keep_their_own_filters() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("independent", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[2], &["ann"], &[2.0]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(&catalog, &mut planner,
        "SELECT a.id, b.id FROM independent.orders a JOIN independent.orders b ON a.customer = b.customer WHERE a.id = 1 AND b.id = 2");
    let reads = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(int64_column(&rows, 1), [Some(2)]);
    assert_eq!(
        reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        2,
        "{reads:?}"
    );
}

#[test]
fn overlapping_bindings_share_the_file_index_and_keep_independent_row_group_filters() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("overlapping", "orders", orders_schema());
    for ids in [[1, 2], [3, 4]] {
        harness.append_in_row_groups(
            &namespace,
            "orders",
            orders(&ids, &["ann", "ann"], &[1.0, 2.0]),
            1,
        );
    }
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT a.id, b.id FROM overlapping.orders a
         JOIN overlapping.orders b ON a.customer = b.customer
         WHERE a.id <= 3 AND b.id >= 2 ORDER BY a.id, b.id",
    );
    let reads = reads.take();

    assert_eq!(
        int64_column(&rows, 0),
        [1, 1, 1, 2, 2, 2, 3, 3, 3].map(Some)
    );
    assert_eq!(
        int64_column(&rows, 1),
        [2, 3, 4, 2, 3, 4, 2, 3, 4].map(Some)
    );
    assert_eq!(
        reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        4,
        "each reference reads the footers of both files: {reads:?}"
    );
    assert_eq!(
        reads.iter().filter(|path| path.ends_with(".avro")).count(),
        3,
        "one list and both manifests, read once: {reads:?}"
    );
}

#[test]
fn floating_point_predicates_prune_files_without_nans() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("float_files", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[3], &["bob"], &[3.0]));

    for (predicate, expected) in [
        ("= 1", 1),
        ("<> 1", 3),
        ("< 2", 1),
        ("<= 1", 1),
        ("> 2", 3),
        (">= 3", 3),
    ] {
        // A catalog of its own per predicate: one holds the footers its
        // earlier queries read.
        let reads = ReadLog::default();
        let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
        let rows = harness.query(
            &catalog,
            &mut planner,
            &format!("SELECT id FROM float_files.orders WHERE amount {predicate}"),
        );
        let paths = reads.take();

        assert_eq!(int64_column(&rows, 0), [Some(expected)], "{predicate}");
        assert_eq!(
            paths
                .iter()
                .filter(|path| path.ends_with(".parquet"))
                .count(),
            1,
            "{predicate}: {paths:?}"
        );
    }
}

/// Parquet and Iceberg bounds leave a NaN out, and SQL orders it above every
/// number: the scan reads the files and row groups that may hold one.
#[test]
fn a_nan_outside_a_files_bounds_is_found_by_the_comparisons_it_satisfies() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nan_files", "orders", orders_schema());
    harness.append_in_row_groups(
        &namespace,
        "orders",
        orders(
            &[1, 2, 3, 4],
            &["ann", "bob", "cy", "dee"],
            &[2.0, f64::NAN, 2.0, 2.0],
        ),
        2,
    );
    harness.append(&namespace, "orders", orders(&[5], &["eve"], &[50.0]));
    let (catalog, mut planner) = harness.pivot();

    for (condition, expected) in [
        ("amount > 100", vec![2]),
        ("amount >= 100", vec![2]),
        ("amount <> 2", vec![2, 5]),
        ("amount = 'nan'::DOUBLE", vec![2]),
        ("NOT amount <= 100", vec![2]),
        ("amount IN (3, 'nan'::DOUBLE)", vec![2]),
        ("amount < 3", vec![1, 3, 4]),
        ("amount BETWEEN 40 AND 60", vec![5]),
    ] {
        let sql = format!("SELECT id FROM nan_files.orders WHERE {condition} ORDER BY id");
        let rows = harness.query(&catalog, &mut planner, &sql);

        let expected: Vec<_> = expected.into_iter().map(Some).collect();
        assert_eq!(int64_column(&rows, 0), expected, "{condition}");
    }
}

#[test]
fn a_nan_outside_a_row_groups_bounds_leads_a_descending_top_n() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nan_top_n", "orders", orders_schema());
    let ids: Vec<i64> = (0..2_000).collect();
    let mut amounts: Vec<f64> = ids.iter().map(|id| -(*id as f64)).collect();
    amounts[1_999] = f64::NAN;
    harness.append_in_row_groups(
        &namespace,
        "orders",
        orders(&ids, &["ann"; 2_000], &amounts),
        2,
    );
    let (catalog, mut planner) = harness.pivot();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM nan_top_n.orders ORDER BY amount DESC LIMIT 1",
    );

    assert_eq!(int64_column(&rows, 0), [Some(1_999)]);
}

#[test]
fn a_nan_outside_a_files_bounds_is_the_maximum() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nan_max", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, f64::NAN]),
    );
    let (catalog, mut planner) = harness.pivot();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(amount), max(amount) FROM nan_max.orders",
    );

    assert_eq!(float64_column(&rows, 0), [Some(1.0)]);
    assert!(float64_column(&rows, 1)[0].unwrap().is_nan());
}

#[test]
fn a_delete_by_spark_keeps_the_nan_in_a_file_pivot_wrote() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nan_delete", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO nan_delete.orders
             VALUES (1, 'ann', 1.0), (2, 'bob', 'nan'::DOUBLE), (3, 'cy', 2.0)",
        )
        .unwrap();
    let written = harness.live_data_files(&namespace, "orders");

    // Spark's vectorized reader has no decoder for the encoding Pivot writes
    // strings in.
    harness.spark_sql(
        "ALTER TABLE nan_delete.orders
         SET TBLPROPERTIES ('read.parquet.vectorization.enabled' = 'false');
         DELETE FROM nan_delete.orders WHERE amount < 10;",
    );

    assert_eq!(*written[0].nan_value_counts(), HashMap::from([(3, 1)]));
    assert_eq!(
        harness.scan_ids(&namespace, "orders", Predicate::AlwaysTrue),
        [2]
    );
}

#[test]
fn a_nan_among_low_values_in_a_file_spark_wrote_is_found() {
    let Some(harness) = harness() else { return };
    let _namespace = harness.namespace("spark_nan", "orders", orders_schema());
    // Many small row groups, which a Top-N skips by their bounds.
    harness.spark_sql(
        "ALTER TABLE spark_nan.orders SET TBLPROPERTIES (
             'write.parquet.row-group-size-bytes' = '1',
             'write.parquet.row-group-check-min-record-count' = '2',
             'write.parquet.row-group-check-max-record-count' = '2');
         INSERT INTO spark_nan.orders
         SELECT /*+ COALESCE(1) */ id, 'ann', if(id = 1999, double('nan'), double(-id))
         FROM range(2000);",
    );
    let (catalog, mut planner) = harness.pivot();

    let found = [
        "SELECT id FROM spark_nan.orders WHERE amount > 100",
        "SELECT id FROM spark_nan.orders ORDER BY amount DESC LIMIT 1",
    ]
    .map(|sql| int64_column(&harness.query(&catalog, &mut planner, sql), 0));

    assert_eq!(found, [[Some(1_999)], [Some(1_999)]]);
}

#[test]
fn floating_partition_values_prune_files_without_nans() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "float_partitions",
        "orders",
        orders_schema(),
        3,
        "amount_partition",
        Transform::Identity,
    );
    for value in [1, 3] {
        harness.append_to_partition(
            &namespace,
            "orders",
            orders(&[value], &["ann"], &[value as f64]),
            Some(vec![Some(Literal::Primitive(PrimitiveLiteral::Double(
                (value as f64).into(),
            )))]),
            WriterProperties::default(),
        );
    }
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM float_partitions.orders WHERE amount > 2",
    );
    let paths = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(3)]);
    assert_eq!(
        paths.iter().filter(|path| path.ends_with(".avro")).count(),
        2,
        "one list and the manifest the filter keeps: {paths:?}"
    );
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{paths:?}"
    );
}

#[test]
fn loose_manifest_bounds_do_not_answer_exact_min_and_max() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("loose_bounds", "orders", orders_schema());
    let table = harness.load(&namespace, "orders");
    harness.block_on(async {
        let files = harness
            .write_data_files(
                &table,
                orders(&[5], &["ann"], &[1.0]),
                None,
                WriterProperties::default(),
            )
            .await;
        let original = &files[0];
        let loose = iceberg::spec::DataFileBuilder::default()
            .content(iceberg::spec::DataContentType::Data)
            .file_path(original.file_path().to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(original.file_size_in_bytes())
            .record_count(original.record_count())
            .lower_bounds(HashMap::from([(1, iceberg::spec::Datum::long(0))]))
            .upper_bounds(HashMap::from([(1, iceberg::spec::Datum::long(10))]))
            .build()
            .unwrap();
        let transaction = Transaction::new(&table);
        transaction
            .fast_append()
            .add_data_files([loose])
            .apply(transaction)
            .unwrap()
            .commit(&harness.writer)
            .await
            .unwrap();
    });
    let (catalog, mut planner) = harness.pivot();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT min(id), max(id) FROM loose_bounds.orders",
    );

    assert_eq!(int64_column(&rows, 0), [Some(5)]);
    assert_eq!(int64_column(&rows, 1), [Some(5)]);
}

#[test]
fn a_table_without_a_snapshot_preserves_its_empty_scan_schema() {
    let Some(harness) = harness() else { return };
    let _namespace = harness.namespace("no_snapshot", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let transaction = catalog.begin_transaction();
    let plan = planner
        .plan(
            "SELECT id, customer FROM no_snapshot.orders",
            transaction.clone(),
        )
        .unwrap();
    let rows = plan
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let count = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM no_snapshot.orders",
    );

    assert_eq!(total_rows(&rows), 0);
    assert_eq!(plan.output_names, ["id", "customer"]);
    assert_eq!(int64_column(&count, 0), [Some(0)]);
}

#[test]
fn an_unfiltered_count_reads_no_data_file() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("count_metadata", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let count = harness.query(
        &catalog,
        &mut planner,
        "SELECT count(*) FROM count_metadata.orders",
    );
    let reads = reads.take();

    assert_eq!(int64_column(&count, 0), [Some(2)]);
    assert!(
        reads.iter().all(|path| path.ends_with(".avro")),
        "{reads:?}"
    );
}

#[test]
fn a_dropped_partition_source_keeps_its_historical_spec_readable() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "evolved_partition",
        "orders",
        orders_schema(),
        2,
        "customer",
        Transform::Identity,
    );
    harness.append_to_partition(
        &namespace,
        "orders",
        orders(&[1], &["ann"], &[1.0]),
        Some(vec![Some(Literal::string("ann"))]),
        WriterProperties::default(),
    );
    harness.set_partition_spec(
        &namespace,
        "orders",
        UnboundPartitionSpec::builder().with_spec_id(1).build(),
    );
    harness.set_schema(
        &namespace,
        "orders",
        &schema(
            1,
            vec![
                field(1, "id", PrimitiveType::Long),
                field(3, "amount", PrimitiveType::Double),
            ],
        ),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM evolved_partition.orders WHERE id = 1",
    );

    assert_eq!(int64_column(&batches, 0), [Some(1)]);
    assert_eq!(
        reads
            .take()
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1
    );
}

#[test]
fn decimal_constants_prune_using_their_unscaled_value() {
    let Some(harness) = harness() else { return };
    let prices = schema(
        0,
        vec![field(
            1,
            "price",
            PrimitiveType::Decimal {
                precision: 10,
                scale: 2,
            },
        )],
    );
    let arrow_schema = Arc::new(schema_to_arrow_schema(&prices).unwrap());
    let namespace = harness.namespace("decimal_bounds", "prices", prices);
    for values in [vec![100, 200], vec![500, 600]] {
        let prices = arrow_array::Decimal128Array::from(values)
            .with_precision_and_scale(10, 2)
            .unwrap();
        harness.append(
            &namespace,
            "prices",
            RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(prices)]).unwrap(),
        );
    }
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let batches = harness.query(
        &catalog,
        &mut planner,
        "SELECT CAST(price AS BIGINT) FROM decimal_bounds.prices WHERE price = 5.00",
    );

    assert_eq!(int64_column(&batches, 0), [Some(5)]);
    assert_eq!(
        reads
            .take()
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1
    );
}

#[test]
fn promoted_partition_bounds_skip_older_files_before_reading_their_footers() {
    let Some(harness) = harness() else { return };
    let original = schema(0, vec![field(1, "id", PrimitiveType::Int)]);
    let namespace = harness.partitioned_namespace(
        "promoted_partition",
        "numbers",
        original.clone(),
        1,
        "id_partition",
        Transform::Identity,
    );
    let batch = RecordBatch::try_new(
        Arc::new(schema_to_arrow_schema(&original).unwrap()),
        vec![Arc::new(arrow_array::Int32Array::from(vec![5]))],
    )
    .unwrap();
    harness.append_to_partition(
        &namespace,
        "numbers",
        batch,
        Some(vec![Some(Literal::int(5))]),
        WriterProperties::default(),
    );
    let promoted = schema(1, vec![field(1, "id", PrimitiveType::Long)]);
    harness.set_schema(&namespace, "numbers", &promoted);
    let large = i64::from(i32::MAX) + 1;
    let batch = RecordBatch::try_new(
        Arc::new(schema_to_arrow_schema(&promoted).unwrap()),
        vec![Arc::new(Int64Array::from(vec![large]))],
    )
    .unwrap();
    harness.append_to_partition(
        &namespace,
        "numbers",
        batch,
        Some(vec![Some(Literal::long(large))]),
        WriterProperties::default(),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM promoted_partition.numbers WHERE id > 2147483647",
    );
    let objects = reads.take();
    // Catalog-wide descriptions would try to read the old file, whose physical
    // type promotion is not supported by the Parquet reader.
    harness.drop_table(&namespace, "numbers");

    assert_eq!(int64_column(&rows, 0), [Some(large)]);
    assert_eq!(
        objects
            .iter()
            .filter(|path| path.ends_with(".avro"))
            .count(),
        2,
        "the list and the manifest of the partition the filter keeps: {objects:?}"
    );
    assert_eq!(
        objects
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{objects:?}"
    );
}

#[test]
fn one_metadata_batch_reads_month_day_and_unpartitioned_files_together() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "mixed_layouts",
        "events",
        events_schema(),
        2,
        "at_month",
        Transform::Month,
    );
    const DAY: i64 = 86_400_000_000;
    for (id, day, month) in [(1, 18_262, 600), (2, 18_293, 601)] {
        harness.append_to_partition(
            &namespace,
            "events",
            events(&[id], &[day * DAY]),
            Some(vec![Some(Literal::int(month))]),
            WriterProperties::default(),
        );
    }
    harness.set_partition_spec(
        &namespace,
        "events",
        UnboundPartitionSpec::builder()
            .with_spec_id(1)
            .add_partition_field(2, "at_day", Transform::Day)
            .unwrap()
            .build(),
    );
    for (id, day) in [(3, 18_263), (4, 18_262)] {
        harness.append_to_partition(
            &namespace,
            "events",
            events(&[id], &[i64::from(day) * DAY + DAY / 2]),
            Some(vec![Some(Literal::int(day))]),
            WriterProperties::default(),
        );
    }
    harness.set_partition_spec(
        &namespace,
        "events",
        UnboundPartitionSpec::builder().with_spec_id(2).build(),
    );
    // An empty partition key still carries the evolved spec ID. Omitting the
    // key makes the SDK writer default to spec 0 even after evolution.
    harness.append_to_partition(
        &namespace,
        "events",
        events(&[5], &[18_262 * DAY]),
        Some(vec![]),
        WriterProperties::default(),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let before = harness.query(&catalog, &mut planner,
        r#"SELECT id FROM mixed_layouts.events WHERE "at" < TIMESTAMP '2020-01-02 00:00:00' ORDER BY id"#);
    assert_eq!(int64_column(&before, 0), [Some(1), Some(4), Some(5)]);
    let before_reads = reads.take();
    // One manifest list plus the three manifests whose partitions may hold
    // a row before the bound.
    assert_eq!(
        before_reads
            .iter()
            .filter(|path| path.ends_with(".avro"))
            .count(),
        4,
        "{before_reads:?}"
    );
    assert_eq!(
        before_reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        3,
        "{before_reads:?}"
    );
    let after = harness.query(&catalog, &mut planner,
        r#"SELECT id FROM mixed_layouts.events WHERE "at" >= TIMESTAMP '2020-01-02 00:00:00' ORDER BY id"#);
    assert_eq!(int64_column(&after, 0), [Some(2), Some(3)]);
}

#[test]
fn an_in_list_and_an_or_read_only_the_files_they_can_match() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("listed", "orders", orders_schema());
    for id in [1, 3, 5] {
        harness.append(&namespace, "orders", orders(&[id], &["ann"], &[1.0]));
    }

    for predicate in ["id IN (1, 5)", "id = 1 OR id = 5"] {
        // A catalog of its own per predicate: one holds the footers its
        // earlier queries read.
        let reads = ReadLog::default();
        let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
        let rows = harness.query(
            &catalog,
            &mut planner,
            &format!("SELECT id FROM listed.orders WHERE {predicate} ORDER BY id"),
        );
        let paths = reads.take();

        assert_eq!(int64_column(&rows, 0), [Some(1), Some(5)], "{predicate}");
        assert_eq!(
            paths
                .iter()
                .filter(|path| path.ends_with(".parquet"))
                .count(),
            2,
            "{predicate}: {paths:?}"
        );
    }
}

#[test]
fn a_timestamp_column_compared_with_a_timestamptz_constant_prunes_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("zoned", "events", events_schema());
    const MICROS_PER_DAY: i64 = 86_400_000_000;
    let (jan_1, jan_2) = (18_262, 18_263);
    harness.append(
        &namespace,
        "events",
        events(&[1], &[jan_1 * MICROS_PER_DAY]),
    );
    harness.append(
        &namespace,
        "events",
        events(&[2], &[jan_2 * MICROS_PER_DAY]),
    );
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        r#"SELECT id FROM zoned.events WHERE "at" >= TIMESTAMPTZ '2020-01-02 00:00:00+00'"#,
    );
    let paths = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(2)]);
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{paths:?}"
    );
}

#[test]
fn create_table_registers_a_v3_table_of_native_iceberg_types() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("made", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE made.readings (tiny TINYINT, big BIGINT, name VARCHAR) SORTED BY (big) PARTITIONED BY (name)",
        )
        .unwrap();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO made.readings VALUES (7, 70, 'a'), (8, 80, 'b')",
        )
        .unwrap();
    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT tiny, big FROM made.readings WHERE name = 'b'",
    );

    let table = harness.load(&namespace, "readings");
    let metadata = table.metadata();
    assert_eq!(metadata.format_version(), FormatVersion::V3);
    let names: Vec<&str> = metadata
        .current_schema()
        .as_struct()
        .fields()
        .iter()
        .map(|field| field.name.as_str())
        .collect();
    assert_eq!(names, ["tiny", "big", "name"]);
    assert!(!metadata.properties().contains_key("pivot.logical-types"));
    assert_eq!(
        metadata
            .default_partition_spec()
            .fields()
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["name"]
    );
    assert_eq!(metadata.default_sort_order().fields.len(), 1);
    assert_eq!(
        rows[0].column(0).data_type(),
        &arrow_schema::DataType::Int32
    );
    assert_eq!(int64_column(&rows, 1), [Some(80)]);
}

#[test]
fn create_table_widens_narrow_and_unsigned_integers_to_the_types_iceberg_has() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("widened_integers", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE widened_integers.counts (small SMALLINT, tiny UTINYINT, short USMALLINT, wide UINTEGER)",
        )
        .unwrap();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO widened_integers.counts VALUES (-7, 255, 65535, 4294967295)",
        )
        .unwrap();
    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT small, tiny, short, wide FROM widened_integers.counts",
    );

    let table = harness.load(&namespace, "counts");
    let metadata = table.metadata();
    let declared: Vec<Type> = metadata
        .current_schema()
        .as_struct()
        .fields()
        .iter()
        .map(|field| *field.field_type.clone())
        .collect();
    assert_eq!(
        declared,
        [
            Type::Primitive(PrimitiveType::Int),
            Type::Primitive(PrimitiveType::Int),
            Type::Primitive(PrimitiveType::Int),
            Type::Primitive(PrimitiveType::Long),
        ]
    );
    assert!(!metadata.properties().contains_key("pivot.logical-types"));
    let read: Vec<&arrow_schema::DataType> = rows[0]
        .columns()
        .iter()
        .map(|column| column.data_type())
        .collect();
    assert_eq!(
        read,
        [
            &arrow_schema::DataType::Int32,
            &arrow_schema::DataType::Int32,
            &arrow_schema::DataType::Int32,
            &arrow_schema::DataType::Int64,
        ]
    );
    assert_eq!(int64_column(&rows, 3), [Some(4294967295)]);
}

#[test]
fn create_table_refuses_an_unsigned_bigint_column_and_creates_nothing() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unsigned_totals", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE unsigned_totals.totals (id BIGINT, total UBIGINT)",
        )
        .unwrap_err();

    assert!(error.contains("`total`"), "{error}");
    assert!(error.contains("UBIGINT"), "{error}");
    assert!(error.contains("DECIMAL(20, 0)"), "{error}");
    let listed = harness
        .block_on(harness.writer.list_tables(&namespace))
        .unwrap();
    let names: Vec<&str> = listed.iter().map(|ident| ident.name()).collect();
    assert_eq!(names, ["orders"]);
}

#[test]
fn a_table_whose_property_records_a_narrow_integer_is_read_with_the_recorded_type() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace(
        "recorded_narrow",
        "readings",
        schema(
            0,
            vec![
                field(1, "id", PrimitiveType::Long),
                field(2, "level", PrimitiveType::Int),
            ],
        ),
    );
    harness.set_property(
        &namespace,
        "readings",
        "pivot.logical-types",
        r#"{"2":"Int8"}"#,
    );
    let (catalog, mut planner) = harness.pivot();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO recorded_narrow.readings VALUES (1, 7)",
        )
        .unwrap();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT level FROM recorded_narrow.readings",
    );

    assert_eq!(rows[0].column(0).data_type(), &arrow_schema::DataType::Int8);
}

/// A table created with a transform among its partition terms is partitioned
/// by it in the catalog: an INSERT cuts its files by the transformed values,
/// and Pivot and the reference reader both find a row by its source column.
#[test]
fn create_table_records_partition_transforms_and_an_insert_cuts_its_files_by_them() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("transformed", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE transformed.events (id BIGINT, ts TIMESTAMP, region VARCHAR) \
             PARTITIONED BY (day(ts), region)",
        )
        .unwrap();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO transformed.events VALUES \
             (1, TIMESTAMP '1969-12-31 23:59:59.999999', 'eu'), \
             (2, TIMESTAMP '1970-01-01 00:00:00', 'eu'), \
             (3, TIMESTAMP '1970-01-01 00:00:00', 'us')",
        )
        .unwrap();
    let from_the_epoch = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM transformed.events WHERE ts >= TIMESTAMP '1970-01-01 00:00:00' ORDER BY id",
    );

    let table = harness.load(&namespace, "events");
    let metadata = table.metadata();
    let fields: Vec<(String, &str, &str)> = metadata
        .default_partition_spec()
        .fields()
        .iter()
        .map(|field| {
            (
                field.transform.to_string(),
                metadata
                    .current_schema()
                    .name_by_field_id(field.source_id)
                    .unwrap(),
                field.name.as_str(),
            )
        })
        .collect();
    assert_eq!(
        fields,
        [
            ("day".to_string(), "ts", "ts_day"),
            ("identity".to_string(), "region", "region")
        ]
    );
    let mut partitions: Vec<(i32, String, u64)> = harness
        .live_data_files(&namespace, "events")
        .iter()
        .map(|file| {
            let [
                Some(Literal::Primitive(PrimitiveLiteral::Int(day))),
                Some(Literal::Primitive(PrimitiveLiteral::String(region))),
            ] = file.partition().fields()
            else {
                panic!("a day and a region: {:?}", file.partition());
            };
            (*day, region.clone(), file.record_count())
        })
        .collect();
    partitions.sort();
    assert_eq!(
        partitions,
        [
            (-1, "eu".to_string(), 1),
            (0, "eu".to_string(), 1),
            (0, "us".to_string(), 1)
        ]
    );
    assert_eq!(int64_column(&from_the_epoch, 0), [Some(2), Some(3)]);
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "events",
            Reference::new("ts").less_than(Datum::timestamp_micros(0))
        ),
        [1]
    );
}

#[test]
fn create_table_refuses_a_term_the_table_cannot_be_partitioned_by() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("untransformed", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE untransformed.events (id BIGINT, name VARCHAR) \
             PARTITIONED BY (day(name))",
        )
        .unwrap_err();

    assert!(error.contains("`day(name)`"), "{error}");
    let listed = harness
        .block_on(harness.writer.list_tables(&namespace))
        .unwrap();
    assert_eq!(listed.len(), 1, "{listed:?}");
}

#[test]
fn create_table_refuses_a_sort_by_option_as_an_unknown_option() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unknown_sort_option", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE unknown_sort_option.events (id BIGINT) WITH (sort_by = 'id')",
        )
        .unwrap_err();

    assert!(error.contains("`sort_by` is not a table option"), "{error}");
    let listed = harness
        .block_on(harness.writer.list_tables(&namespace))
        .unwrap();
    assert_eq!(listed.len(), 1, "{listed:?}");
}

#[test]
fn create_table_refuses_a_partition_by_option_as_an_unknown_option() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unknown_partition_option", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE unknown_partition_option.events (id BIGINT) WITH (partition_by = 'id')",
        )
        .unwrap_err();

    assert!(
        error.contains("`partition_by` is not a table option"),
        "{error}"
    );
    let listed = harness
        .block_on(harness.writer.list_tables(&namespace))
        .unwrap();
    assert_eq!(listed.len(), 1, "{listed:?}");
}

#[test]
fn create_table_refuses_a_sorted_by_column_the_table_does_not_declare() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("undeclared_sort", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE undeclared_sort.events (id BIGINT) SORTED BY (missing)",
        )
        .unwrap_err();

    assert!(
        error.contains("SORTED BY column `missing` is not a declared column of the table"),
        "{error}"
    );
    let listed = harness
        .block_on(harness.writer.list_tables(&namespace))
        .unwrap();
    assert_eq!(listed.len(), 1, "{listed:?}");
}

/// A bucket of a column Pivot reads as a `UBIGINT` has no value for an id
/// above the signed range, so an INSERT is refused before it writes a file
/// rather than filing such a row under a NULL bucket.
#[test]
fn an_insert_refuses_a_bucket_of_an_unsigned_bigint() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "unsignedids",
        "orders",
        orders_schema(),
        1,
        "id_bucket",
        Transform::Bucket(4),
    );
    harness.set_property(
        &namespace,
        "orders",
        "pivot.logical-types",
        r#"{"1":"UInt64"}"#,
    );
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO unsignedids.orders VALUES (1, 'ann', 1.0)",
        )
        .unwrap_err();

    assert!(error.contains("id_bucket"), "{error}");
    assert!(error.contains("UBIGINT"), "{error}");
    assert!(harness.live_data_files(&namespace, "orders").is_empty());
}

#[test]
fn an_insert_records_a_sort_columns_long_string_bounds_whole_and_cuts_another_columns() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("sorted_pages", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE sorted_pages.pages (url VARCHAR, referrer VARCHAR) SORTED BY (url)",
        )
        .unwrap();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO sorted_pages.pages VALUES \
             ('https://example.com/pages/a', 'https://example.com/pages/a'), \
             ('https://example.com/pages/z', 'https://example.com/pages/z')",
        )
        .unwrap();

    let schema = harness
        .load(&namespace, "pages")
        .metadata()
        .current_schema()
        .clone();
    let url = schema.field_id_by_name("url").unwrap();
    let referrer = schema.field_id_by_name("referrer").unwrap();
    let files = harness.live_data_files(&namespace, "pages");
    assert_eq!(files.len(), 1);
    assert_eq!(
        files[0].lower_bounds()[&url],
        Datum::string("https://example.com/pages/a")
    );
    assert_eq!(
        files[0].upper_bounds()[&url],
        Datum::string("https://example.com/pages/z")
    );
    assert_eq!(
        files[0].lower_bounds()[&referrer],
        Datum::string("https://example.")
    );
    assert_eq!(
        files[0].upper_bounds()[&referrer],
        Datum::string("https://example/")
    );
}

#[test]
fn create_table_refuses_a_duplicate_unless_asked_not_to() {
    let Some(harness) = harness() else { return };
    harness.namespace("twice", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let duplicate = harness
        .execute(
            &catalog,
            &mut planner,
            "CREATE TABLE twice.orders (id BIGINT)",
        )
        .unwrap_err();
    let tolerated = harness.execute(
        &catalog,
        &mut planner,
        "CREATE TABLE IF NOT EXISTS twice.orders (id BIGINT)",
    );

    assert!(duplicate.contains("already exists"), "{duplicate}");
    assert!(tolerated.is_ok(), "{tolerated:?}");
}

#[test]
fn drop_table_unregisters_the_table_and_leaves_its_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("dropped", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let file = harness.live_data_files(&namespace, "orders")[0]
        .file_path()
        .to_string();
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(&catalog, &mut planner, "DROP TABLE dropped.orders")
        .unwrap();

    let gone = harness.block_on(
        harness
            .writer
            .load_table(&TableIdent::new(namespace.clone(), "orders".to_string())),
    );
    assert!(gone.is_err(), "the catalog still lists the table");
    let error = harness.plan_error(&catalog, &mut planner, "SELECT id FROM dropped.orders");
    assert!(error.contains("orders"), "{error}");
    // The harness opens its file IO through a table of the namespace, so
    // the dropped table's file is looked for through a sibling.
    harness.create_table(&namespace, "sibling", orders_schema());
    assert!(harness.object_exists(&namespace, "sibling", &file));
}

#[test]
fn a_string_range_reads_only_the_files_it_can_match() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("named", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[2], &["zed"], &[2.0]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM named.orders WHERE customer > 'm'",
    );
    let paths = reads.take();

    assert_eq!(int64_column(&rows, 0), [Some(2)]);
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{paths:?}"
    );
}

#[test]
fn an_insert_into_a_catalog_table_lands_as_an_append_snapshot() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("written", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot();

    let inserted = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO written.orders VALUES (2, 'bob', 2.0), (3, 'cy', 3.0)",
        )
        .unwrap();
    let read_back = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM written.orders ORDER BY id",
    );
    harness.append(&namespace, "orders", orders(&[4], &["dee"], &[4.0]));
    let after_another_writer = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM written.orders ORDER BY id",
        |batches| total_rows(batches) == 4,
    );

    assert_eq!(int64_column(&inserted, 0), [Some(2)]);
    assert_eq!(int64_column(&read_back, 0), [Some(1), Some(2), Some(3)]);
    assert_eq!(
        int64_column(&after_another_writer, 0),
        [Some(1), Some(2), Some(3), Some(4)]
    );
    let table = harness.load(&namespace, "orders");
    let mut snapshots: Vec<_> = table.metadata().snapshots().collect();
    snapshots.sort_by_key(|snapshot| snapshot.sequence_number());
    assert_eq!(snapshots.len(), 3);
    let pivot_snapshot = snapshots[1].summary();
    assert_eq!(pivot_snapshot.operation, Operation::Append);
    assert_eq!(pivot_snapshot.additional_properties["total-records"], "3");
    assert_eq!(
        pivot_snapshot.additional_properties["total-data-files"],
        "2"
    );
    assert_eq!(pivot_snapshot.additional_properties["added-records"], "2");
    let files = harness.live_data_files(&namespace, "orders");
    let pivot_file = files
        .iter()
        .find(|file| file.record_count() == 2)
        .expect("the inserted rows are one file");
    assert!(
        pivot_file
            .file_path()
            .starts_with(&format!("{}/data/", table.metadata().location())),
        "{}",
        pivot_file.file_path()
    );
    assert_eq!(pivot_file.lower_bounds()[&1], Datum::long(2));
    assert_eq!(pivot_file.upper_bounds()[&1], Datum::long(3));
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "orders",
            Reference::new("id").greater_than_or_equal_to(Datum::long(2))
        ),
        [2, 3, 4]
    );
}

/// 2024-01-01 10:00, in microseconds after the epoch, and that day, in days
/// after it.
const JAN_FIRST_2024_MORNING: i64 = 1_704_103_200_000_000;
const JAN_FIRST_2024: i32 = 19_723;

#[test]
fn a_delete_of_whole_days_lands_as_a_delete_snapshot_every_reader_sees() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "deleted",
        "events",
        events_schema(),
        2,
        "at_day",
        Transform::Day,
    );
    let (catalog, mut planner) = harness.pivot();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO deleted.events VALUES \
             (1, TIMESTAMP '2024-01-01 10:00:00'), \
             (2, TIMESTAMP '2024-01-02 08:00:00'), \
             (2, TIMESTAMP '2024-01-02 10:00:00'), \
             (3, TIMESTAMP '2024-01-03 10:00:00')",
        )
        .unwrap();

    let split_day = harness.execute(
        &catalog,
        &mut planner,
        "DELETE FROM deleted.events WHERE \"at\" < '2024-01-02 10:00:00'",
    );
    harness
        .execute(
            &catalog,
            &mut planner,
            "DELETE FROM deleted.events WHERE \"at\" < '2024-01-03'",
        )
        .unwrap();
    let read_back = harness.query(&catalog, &mut planner, "SELECT id FROM deleted.events");

    let error = split_day.unwrap_err();
    assert!(error.contains("whole files"), "{error}");
    assert_eq!(int64_column(&read_back, 0), [Some(3)]);
    assert_eq!(
        harness.scan_ids(&namespace, "events", Predicate::AlwaysTrue),
        [3]
    );
    let table = harness.load(&namespace, "events");
    let metadata = table.metadata();
    let summary = metadata.current_snapshot().unwrap().summary();
    assert_eq!(metadata.snapshots().count(), 2);
    assert_eq!(summary.operation, Operation::Delete);
    assert_eq!(summary.additional_properties["deleted-records"], "3");
}

/// Create the table `events`, partitioned by day, in a namespace `name`
/// with one row of 2024-01-01, stage the DELETE `sql` on it, let `change`
/// happen to the table in the catalog, and commit: the namespace, and how
/// many rows the DELETE removed.
fn delete_after(
    harness: &Harness,
    name: &str,
    sql: &str,
    change: impl FnOnce(&NamespaceIdent),
) -> (NamespaceIdent, Result<u64, String>) {
    let namespace =
        harness.partitioned_namespace(name, "events", events_schema(), 2, "at_day", Transform::Day);
    let (catalog, mut planner) = harness.pivot();
    let insert = format!("INSERT INTO {name}.events VALUES (1, TIMESTAMP '2024-01-01 10:00:00')");
    harness
        .execute(&catalog, &mut planner, &insert)
        .expect("insert a row");
    let transaction = catalog.begin_transaction();
    harness.stage(&mut planner, &transaction, sql);
    change(&namespace);
    let deleted_rows = harness
        .block_on(transaction.commit())
        .map_err(|error| error.to_string());
    (namespace, deleted_rows)
}

#[test]
fn a_delete_removes_the_rows_another_writer_added_before_it_committed() {
    let Some(harness) = harness() else { return };

    let (namespace, deleted_rows) = delete_after(
        &harness,
        "delete_raced",
        "DELETE FROM delete_raced.events WHERE \"at\" < '2024-01-02'",
        |namespace| {
            let rows = events(
                &[2, 3],
                &[JAN_FIRST_2024_MORNING, JAN_FIRST_2024_MORNING + 1],
            );
            let day = vec![Some(Literal::int(JAN_FIRST_2024))];
            let properties = WriterProperties::builder().build();
            harness.append_to_partition(namespace, "events", rows, Some(day), properties);
        },
    );

    assert_eq!(deleted_rows, Ok(3));
    assert!(harness.live_data_files(&namespace, "events").is_empty());
}

#[test]
fn a_delete_of_whole_days_still_works_once_the_table_is_partitioned_by_month() {
    let Some(harness) = harness() else { return };

    let (namespace, deleted_rows) = delete_after(
        &harness,
        "delete_repartitioned",
        "DELETE FROM delete_repartitioned.events WHERE \"at\" < '2024-01-02'",
        |namespace| {
            let by_month = UnboundPartitionSpec::builder()
                .with_spec_id(1)
                .add_partition_field(2, "at_month", Transform::Month)
                .unwrap()
                .build();
            harness.set_partition_spec(namespace, "events", by_month);
        },
    );

    assert_eq!(deleted_rows, Ok(1));
    assert!(harness.live_data_files(&namespace, "events").is_empty());
}

/// 2024-01-02 10:00, in microseconds after the epoch.
const JAN_SECOND_2024_MORNING: i64 = JAN_FIRST_2024_MORNING + 86_400_000_000;

#[test]
fn a_delete_is_refused_at_its_commit_once_a_file_it_splits_was_added() {
    let Some(harness) = harness() else { return };

    let (namespace, deleted_rows) = delete_after(
        &harness,
        "delete_split",
        "DELETE FROM delete_split.events WHERE id = 1",
        |namespace| {
            let rows = events(&[1, 2], &[JAN_SECOND_2024_MORNING, JAN_SECOND_2024_MORNING]);
            let day = vec![Some(Literal::int(JAN_FIRST_2024 + 1))];
            let properties = WriterProperties::builder().build();
            harness.append_to_partition(namespace, "events", rows, Some(day), properties);
        },
    );

    let error = deleted_rows.unwrap_err();
    assert!(error.contains("whole files"), "{error}");
    assert_eq!(harness.live_data_files(&namespace, "events").len(), 2);
}

#[test]
fn a_delete_of_the_nulls_of_a_column_spark_added_keeps_the_rows_spark_inserted() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("delete_evolved", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.spark_sql(
        "ALTER TABLE delete_evolved.orders ADD COLUMN region STRING;
         INSERT INTO delete_evolved.orders VALUES (2, 'bob', 2.0, 'eu'), (3, 'cy', 3.0, 'us');",
    );
    let (catalog, mut planner) = harness.pivot();

    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "DELETE FROM delete_evolved.orders WHERE region IS NULL",
    );
    let deleted_rows = harness.block_on(transaction.commit()).unwrap();

    assert_eq!(deleted_rows, 1);
    assert_eq!(
        harness.scan_ids(&namespace, "orders", Predicate::AlwaysTrue),
        [2, 3]
    );
}

#[test]
fn a_delete_removes_files_whose_partition_column_was_replaced_and_dropped() {
    let Some(harness) = harness() else { return };
    harness.spark_sql(
        "CREATE NAMESPACE source_dropped;
         CREATE TABLE source_dropped.t (id BIGINT, at TIMESTAMP, region STRING)
         USING iceberg PARTITIONED BY (region);
         INSERT INTO source_dropped.t VALUES
             (1, TIMESTAMP '2024-01-01 10:00:00', 'eu'), (2, TIMESTAMP '2024-01-02 10:00:00', 'us');
         ALTER TABLE source_dropped.t REPLACE PARTITION FIELD region WITH day(at);
         ALTER TABLE source_dropped.t DROP COLUMN region;",
    );
    let (catalog, mut planner) = harness.pivot();
    let mut read_ids_after = |delete: &str| {
        harness.execute(&catalog, &mut planner, delete).unwrap();
        let rows = harness.query(&catalog, &mut planner, "SELECT id FROM source_dropped.t");
        int64_column(&rows, 0)
    };

    let after_one = read_ids_after("DELETE FROM source_dropped.t WHERE id = 1");
    let after_all = read_ids_after("DELETE FROM source_dropped.t");

    assert_eq!(after_one, [Some(2)]);
    assert!(after_all.is_empty(), "{after_all:?}");
}

#[test]
fn a_delete_removes_files_whose_partition_column_was_widened() {
    let Some(harness) = harness() else { return };
    harness.spark_sql(
        "CREATE NAMESPACE source_widened;
         CREATE TABLE source_widened.t (id BIGINT, v INT) USING iceberg PARTITIONED BY (v);
         INSERT INTO source_widened.t VALUES (1, 7), (2, 8);
         ALTER TABLE source_widened.t ALTER COLUMN v TYPE BIGINT;",
    );
    let namespace = NamespaceIdent::new("source_widened".to_string());
    let (catalog, mut planner) = harness.pivot();
    let mut scan_ids_after = |delete: &str| {
        harness.execute(&catalog, &mut planner, delete).unwrap();
        harness.scan_ids(&namespace, "t", Predicate::AlwaysTrue)
    };

    let after_one = scan_ids_after("DELETE FROM source_widened.t WHERE v = 7");
    let after_all = scan_ids_after("DELETE FROM source_widened.t");

    assert_eq!(after_one, [2]);
    assert!(after_all.is_empty(), "{after_all:?}");
}

#[test]
fn a_delete_by_a_column_dropped_and_added_again_before_it_committed_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("delete_recreated", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "DELETE FROM delete_recreated.orders WHERE customer IS NULL",
    );
    let recreated = schema(
        1,
        vec![
            field(1, "id", PrimitiveType::Long),
            field(4, "customer", PrimitiveType::String),
            field(3, "amount", PrimitiveType::Double),
        ],
    );
    harness.set_schema(&namespace, "orders", &recreated);

    let error = harness.block_on(transaction.commit()).unwrap_err();

    assert!(error.to_string().contains("column `customer`"), "{error}");
    assert_eq!(
        harness.scan_ids(&namespace, "orders", Predicate::AlwaysTrue),
        [1, 2]
    );
}

#[test]
fn a_query_after_a_delete_that_removed_nothing_reads_the_version_it_found() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("delete_nothing", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot();
    // No background refresh can find the version instead of the DELETE.
    harness.block_on(catalog.stop());
    let (other_catalog, mut other_planner) = harness.pivot();
    let delete = "DELETE FROM delete_nothing.orders";
    harness
        .execute(&other_catalog, &mut other_planner, delete)
        .unwrap();

    let transaction = catalog.begin_transaction();
    harness.stage(&mut planner, &transaction, delete);
    let deleted_rows = harness.block_on(transaction.commit()).unwrap();
    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM delete_nothing.orders",
    );

    assert_eq!(deleted_rows, 0);
    assert!(int64_column(&rows, 0).is_empty());
}

#[test]
fn a_delete_from_a_table_with_a_deletion_vector_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("dv_deleted", "orders", orders_schema());
    harness.append(
        &namespace,
        "orders",
        orders(&[1, 2], &["ann", "bob"], &[1.0, 2.0]),
    );
    harness.spark_sql(
        "ALTER TABLE dv_deleted.orders SET TBLPROPERTIES ('write.delete.mode' = 'merge-on-read');
         DELETE FROM dv_deleted.orders WHERE id = 2;",
    );
    let (catalog, mut planner) = harness.pivot();

    let refused = harness.execute(&catalog, &mut planner, "DELETE FROM dv_deleted.orders");

    let error = refused.unwrap_err();
    assert!(error.contains("carries delete files"), "{error}");
    let table = harness.load(&namespace, "orders");
    assert_eq!(table.metadata().snapshots().count(), 2);
}

#[test]
fn a_table_at_its_buckets_root_is_read_and_inserted_into() {
    let Some(harness) = harness() else { return };
    let (bucket_root, _) = WAREHOUSE.rsplit_once('/').unwrap();
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(orders_schema())
        .location(bucket_root.to_string())
        .build();
    let namespace = harness.namespace_for("bucket_root", creation);
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO bucket_root.orders VALUES (2, 'bob', 2.0)",
        )
        .unwrap();
    let read_back = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM bucket_root.orders ORDER BY id",
    );

    assert_eq!(int64_column(&read_back, 0), [Some(1), Some(2)]);
    assert_eq!(
        harness.load(&namespace, "orders").metadata().location(),
        bucket_root
    );
    let files = harness.live_data_files(&namespace, "orders");
    assert!(
        files.iter().all(|file| file
            .file_path()
            .starts_with(&format!("{bucket_root}/data/"))),
        "{files:?}"
    );
    assert_eq!(
        harness.scan_ids(&namespace, "orders", Predicate::AlwaysTrue),
        [1, 2]
    );
}

#[test]
fn an_insert_into_a_v3_table_assigns_row_ids() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("lineage", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO lineage.orders VALUES (1, 'ann', 1.0), (2, 'bob', 2.0)",
        )
        .unwrap();
    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO lineage.orders VALUES (3, 'cy', 3.0)",
        )
        .unwrap();

    let table = harness.load(&namespace, "orders");
    let metadata = table.metadata();
    assert_eq!(metadata.format_version(), FormatVersion::V3);
    assert_eq!(metadata.next_row_id(), 3);
    let current = metadata.current_snapshot().unwrap();
    assert_eq!(current.first_row_id(), Some(2));
    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM lineage.orders ORDER BY id",
    );
    assert_eq!(int64_column(&rows, 0), [Some(1), Some(2), Some(3)]);
    assert_eq!(
        harness.scan_ids(&namespace, "orders", Predicate::AlwaysTrue),
        [1, 2, 3]
    );
}

#[test]
fn an_insert_into_an_identity_partitioned_table_records_each_files_partition() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "bycustomer",
        "orders",
        orders_schema(),
        2,
        "customer",
        Transform::Identity,
    );
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO bycustomer.orders VALUES (1, 'ann', 1.0), (2, 'bob', 2.0), (3, 'ann', 3.0)",
        )
        .unwrap();
    let anns = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM bycustomer.orders WHERE customer = 'ann' ORDER BY id",
    );

    assert_eq!(int64_column(&anns, 0), [Some(1), Some(3)]);
    let mut partitions: Vec<(String, u64)> = harness
        .live_data_files(&namespace, "orders")
        .iter()
        .map(|file| {
            let Some(Some(Literal::Primitive(PrimitiveLiteral::String(customer)))) =
                file.partition().fields().first()
            else {
                panic!("a string partition value: {:?}", file.partition());
            };
            (customer.clone(), file.record_count())
        })
        .collect();
    partitions.sort();
    assert_eq!(partitions, [("ann".to_string(), 2), ("bob".to_string(), 1)]);
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "orders",
            Reference::new("customer").equal_to(Datum::string("bob"))
        ),
        [2]
    );
}

/// A day partition is a value no column holds: it is computed from the
/// timestamp per row, the files are cut by it, and it is recorded as each
/// file's partition value, so a reader pruning by day finds the right files.
#[test]
fn an_insert_into_a_table_partitioned_by_day_cuts_one_file_per_day() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "byday",
        "events",
        events_schema(),
        2,
        "at_day",
        Transform::Day,
    );
    let (catalog, mut planner) = harness.pivot();
    let day_micros = 86_400_000_000i64;
    let jan_first_2024 = 19_723i32;

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO byday.events VALUES \
             (1, TIMESTAMP '2024-01-01 10:00:00'), \
             (2, TIMESTAMP '2024-01-02 01:00:00'), \
             (3, TIMESTAMP '2024-01-01 23:59:59')",
        )
        .unwrap();
    let second_day = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM byday.events WHERE \"at\" >= TIMESTAMP '2024-01-02' ORDER BY id",
    );

    assert_eq!(int64_column(&second_day, 0), [Some(2)]);
    let mut partitions: Vec<(i32, u64)> = harness
        .live_data_files(&namespace, "events")
        .iter()
        .map(|file| {
            let Some(Some(Literal::Primitive(PrimitiveLiteral::Int(day)))) =
                file.partition().fields().first()
            else {
                panic!("a day partition value: {:?}", file.partition());
            };
            (*day, file.record_count())
        })
        .collect();
    partitions.sort();
    assert_eq!(partitions, [(jan_first_2024, 2), (jan_first_2024 + 1, 1)]);
    let table = harness.load(&namespace, "events");
    let data_file = harness.live_data_files(&namespace, "events");
    assert!(
        data_file
            .iter()
            .all(|file| !file.file_path().contains("at_day=")
                || file.file_path().starts_with(table.metadata().location())),
        "{data_file:?}"
    );
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "events",
            Reference::new("at").greater_than_or_equal_to(Datum::timestamp_micros(
                i64::from(jan_first_2024 + 1) * day_micros
            )),
        ),
        [2]
    );
}

/// A bucket partition hashes each row's id; the files are cut by bucket and
/// record it, so a reader pruning an equality by bucket finds the file.
#[test]
fn an_insert_into_a_table_partitioned_by_bucket_records_each_files_bucket() {
    let Some(harness) = harness() else { return };
    let transform = Transform::Bucket(16);
    let namespace = harness.partitioned_namespace(
        "bybucket",
        "orders",
        orders_schema(),
        1,
        "id_bucket",
        transform,
    );
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO bybucket.orders VALUES (1, 'ann', 1.0), (2, 'bob', 2.0), (3, 'cy', 3.0), (4, 'dee', 4.0)",
        )
        .unwrap();
    let third = harness.query(
        &catalog,
        &mut planner,
        "SELECT customer FROM bybucket.orders WHERE id = 3",
    );

    assert_eq!(string_column(&third, 0), [Some("cy".to_string())]);
    let mut expected_buckets: Vec<i32> = (1..=4).map(|id| bucket_of(&transform, id)).collect();
    expected_buckets.sort();
    expected_buckets.dedup();
    let mut buckets: Vec<i32> = harness
        .live_data_files(&namespace, "orders")
        .iter()
        .map(|file| {
            let Some(Some(Literal::Primitive(PrimitiveLiteral::Int(bucket)))) =
                file.partition().fields().first()
            else {
                panic!("a bucket partition value: {:?}", file.partition());
            };
            *bucket
        })
        .collect();
    buckets.sort();
    assert_eq!(buckets, expected_buckets);
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "orders",
            Reference::new("id").equal_to(Datum::long(3))
        ),
        [3]
    );
}

#[test]
fn a_commit_built_on_the_catalogs_current_version_is_its_successor() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("succeeded", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let datastore = catalog.get_datastore(DATASTORE).unwrap().clone();
    let built_on = harness.load(&namespace, "orders");

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO succeeded.orders VALUES (1, 'ann', 1.0)",
        )
        .unwrap();

    let current = harness.load(&namespace, "orders");
    assert_eq!(
        Some(
            current
                .metadata()
                .metadata_log()
                .last()
                .unwrap()
                .metadata_file
                .as_str()
        ),
        built_on.metadata_location()
    );
    let tables = datastore.begin_transaction().tables().unwrap();
    let committed = tables
        .iter()
        .find(|table| table.name == SchemaQualifiedTableName::new("succeeded", "orders"))
        .expect("the committed table is held");
    assert_eq!(committed.files.len(), 1);
    assert_eq!(
        committed.files[0].path,
        harness.live_data_files(&namespace, "orders")[0].file_path()
    );
}

#[test]
fn a_commit_that_lost_the_race_is_rebuilt_on_the_winner() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("raced", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    planner
        .plan(
            "INSERT INTO raced.orders VALUES (1, 'ann', 1.0)",
            transaction.clone(),
        )
        .unwrap()
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();

    harness.append(&namespace, "orders", orders(&[2], &["bob"], &[2.0]));
    harness.block_on(transaction.commit()).unwrap();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM raced.orders ORDER BY id",
    );
    assert_eq!(int64_column(&rows, 0), [Some(1), Some(2)]);
    assert_eq!(harness.live_data_files(&namespace, "orders").len(), 2);
    let table = harness.load(&namespace, "orders");
    assert_eq!(table.metadata().snapshots().count(), 2);
}

#[test]
fn a_rolled_back_insert_leaves_no_snapshot_and_no_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("undone", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    planner
        .plan(
            "INSERT INTO undone.orders VALUES (1, 'ann', 1.0)",
            transaction.clone(),
        )
        .unwrap()
        .compile(harness.dispatcher(), transaction.as_ref())
        .unwrap()
        .collect()
        .unwrap();
    let table = harness.load(&namespace, "orders");
    let data_dir = object_storage::open_store(table.metadata().location()).unwrap();
    let data_objects = || {
        data_dir
            .list(&object_storage::ObjectPath::new("data"))
            .unwrap()
            .objects
    };
    assert_eq!(data_objects().len(), 1);

    transaction.rollback();

    assert!(table.metadata().current_snapshot().is_none());
    assert!(data_objects().is_empty());
    let rows = harness.query(&catalog, &mut planner, "SELECT id FROM undone.orders");
    assert_eq!(total_rows(&rows), 0);
}

#[test]
fn an_insert_with_a_null_in_a_required_column_fails() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("strict", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO strict.orders VALUES (NULL, 'ann', 1.0)",
        )
        .unwrap_err();

    assert!(error.to_lowercase().contains("null"), "{error}");
    let table = harness.load(&namespace, "orders");
    assert!(table.metadata().current_snapshot().is_none());
}

#[test]
fn an_insert_refuses_a_format_version_one_table() {
    let Some(harness) = harness() else { return };
    let namespace = NamespaceIdent::new("ancient".to_string());
    harness
        .block_on(harness.writer.create_namespace(&namespace, HashMap::new()))
        .unwrap();
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(orders_schema())
        .properties(HashMap::from([(
            "format-version".to_string(),
            "1".to_string(),
        )]))
        .build();
    harness
        .block_on(harness.writer.create_table(&namespace, creation))
        .unwrap();
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO ancient.orders VALUES (1, 'ann', 1.0)",
        )
        .unwrap_err();

    assert!(error.contains("format version 1"), "{error}");
}

#[test]
fn several_inserts_in_one_transaction_commit_as_snapshots_in_statement_order() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("several", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO several.orders VALUES (1, 'ann', 1.0)",
    );
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO several.orders VALUES (2, 'bob', 2.0), (3, 'cy', 3.0)",
    );

    harness.block_on(transaction.commit()).unwrap();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM several.orders ORDER BY id",
    );
    assert_eq!(int64_column(&rows, 0), [Some(1), Some(2), Some(3)]);
    let table = harness.load(&namespace, "orders");
    let mut snapshots: Vec<_> = table.metadata().snapshots().collect();
    snapshots.sort_by_key(|snapshot| snapshot.sequence_number());
    let added_records: Vec<&str> = snapshots
        .iter()
        .map(|snapshot| snapshot.summary().additional_properties["added-records"].as_str())
        .collect();
    assert_eq!(added_records, ["1", "2"]);
}

/// The commit applies the statements' actions in order and stops at the
/// first that fails: what was committed before it stays, and the files of the rest
/// are removed, since no snapshot names them.
#[test]
fn a_failing_commit_action_keeps_the_earlier_ones_and_discards_the_rest() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("halfway", "first", orders_schema());
    harness.create_table(&namespace, "second", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO halfway.first VALUES (1, 'ann', 1.0)",
    );
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO halfway.second VALUES (2, 'bob', 2.0)",
    );
    let second_location = harness
        .load(&namespace, "second")
        .metadata()
        .location()
        .to_string();
    assert_eq!(data_objects_under(&second_location).len(), 1);
    harness.drop_table(&namespace, "second");
    harness.create_table(&namespace, "second", orders_schema());
    harness.append(&namespace, "second", orders(&[7], &["new"], &[7.0]));
    harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM halfway.second",
        |rows| total_rows(rows) == 1,
    );

    let error = harness
        .block_on(transaction.commit())
        .unwrap_err()
        .to_string();

    assert!(error.contains("created again"), "{error}");
    let first = harness.query(&catalog, &mut planner, "SELECT id FROM halfway.first");
    assert_eq!(int64_column(&first, 0), [Some(1)]);
    let second = harness.live_data_files(&namespace, "second");
    assert_eq!(second.len(), 1);
    assert_eq!(
        data_objects_under(&second_location),
        [second[0]
            .file_path()
            .rsplit('/')
            .next()
            .unwrap()
            .to_string()]
    );
}

#[test]
fn an_insert_of_no_rows_leaves_no_snapshot_and_no_files() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("nothing", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    let inserted = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO nothing.orders SELECT id, customer, amount FROM nothing.orders WHERE id < 0",
        )
        .unwrap();

    assert_eq!(int64_column(&inserted, 0), [Some(0)]);
    let table = harness.load(&namespace, "orders");
    assert!(table.metadata().current_snapshot().is_none());
    assert!(harness.data_objects(&namespace, "orders").is_empty());
}

/// A row whose partition source is NULL has no day: it lands in a file
/// whose partition value is null, which a reader asking for null rows
/// finds and one asking for a day skips.
#[test]
fn a_null_partition_source_lands_in_a_file_with_a_null_partition_value() {
    let Some(harness) = harness() else { return };
    let namespace = harness.partitioned_namespace(
        "nullday",
        "events",
        events_schema(),
        2,
        "at_day",
        Transform::Day,
    );
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO nullday.events VALUES (1, NULL), (2, TIMESTAMP '2024-01-01 00:00:00')",
        )
        .unwrap();
    let unknown = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM nullday.events WHERE \"at\" IS NULL",
    );

    assert_eq!(int64_column(&unknown, 0), [Some(1)]);
    let files = harness.live_data_files(&namespace, "events");
    assert_eq!(
        first_partition_values(&files),
        [None, Some(PrimitiveLiteral::Int(19_723))]
    );
    assert_eq!(
        harness.scan_ids(&namespace, "events", Reference::new("at").is_null()),
        [1]
    );
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "events",
            Reference::new("at").greater_than_or_equal_to(Datum::timestamp_micros(0))
        ),
        [2]
    );
}

#[test]
fn an_insert_writes_where_the_tables_write_paths_say() {
    let Some(harness) = harness() else { return };
    let data_path = format!("{WAREHOUSE}/elsewhere/orders-data");
    let metadata_path = format!("{WAREHOUSE}/elsewhere/orders-metadata/");
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(orders_schema())
        .properties(HashMap::from([
            ("write.data.path".to_string(), data_path.clone()),
            ("write.metadata.path".to_string(), metadata_path.clone()),
        ]))
        .build();
    let namespace = harness.namespace_for("paths", creation);
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO paths.orders VALUES (1, 'ann', 1.0)",
        )
        .unwrap();
    let rows = harness.query(&catalog, &mut planner, "SELECT id FROM paths.orders");

    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    let files = harness.live_data_files(&namespace, "orders");
    assert_eq!(files.len(), 1);
    assert!(
        files[0].file_path().starts_with(&format!("{data_path}/")),
        "{}",
        files[0].file_path()
    );
    let table = harness.load(&namespace, "orders");
    let manifest_list = table.metadata().current_snapshot().unwrap().manifest_list();
    assert!(manifest_list.starts_with(&metadata_path), "{manifest_list}");
    assert!(harness.data_objects(&namespace, "orders").is_empty());
}

#[test]
fn an_insert_refuses_a_write_path_outside_the_tables_bucket() {
    let Some(harness) = harness() else { return };
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(orders_schema())
        .properties(HashMap::from([(
            "write.data.path".to_string(),
            "s3://another-bucket/orders-data".to_string(),
        )]))
        .build();
    let namespace = harness.namespace_for("elsewhere", creation);
    let (catalog, mut planner) = harness.pivot();

    let error = harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO elsewhere.orders VALUES (1, 'ann', 1.0)",
        )
        .unwrap_err();

    assert!(error.contains("outside"), "{error}");
    assert!(error.contains("another-bucket"), "{error}");
    let table = harness.load(&namespace, "orders");
    assert!(table.metadata().current_snapshot().is_none());
}

/// Each time transform cuts the files by its unit and records the unit's
/// ordinal, the value the crate's own transform gives the same timestamp.
#[test]
fn year_month_and_hour_partitions_record_the_crates_value_of_each_row() {
    let Some(harness) = harness() else { return };
    let first = Datum::timestamp_micros(1_685_617_200_000_000); // 2023-06-01 11:00
    let second = Datum::timestamp_micros(1_709_298_000_000_000); // 2024-03-01 13:00
    for (transform, name) in [
        (Transform::Year, "year"),
        (Transform::Month, "month"),
        (Transform::Hour, "hour"),
    ] {
        let namespace = harness.partitioned_namespace(
            &format!("by{name}"),
            "events",
            events_schema(),
            2,
            &format!("at_{name}"),
            transform,
        );
        let (catalog, mut planner) = harness.pivot();

        harness
            .execute(
                &catalog,
                &mut planner,
                &format!(
                    "INSERT INTO by{name}.events VALUES \
                     (1, TIMESTAMP '2023-06-01 11:00:00'), (2, TIMESTAMP '2024-03-01 13:00:00')"
                ),
            )
            .unwrap();

        let mut expected = vec![
            Some(transformed(&transform, &first)),
            Some(transformed(&transform, &second)),
        ];
        expected.sort_by_key(|value| format!("{value:?}"));
        let files = harness.live_data_files(&namespace, "events");
        assert_eq!(first_partition_values(&files), expected, "{name}");
        assert_eq!(
            harness.scan_ids(
                &namespace,
                "events",
                Reference::new("at").greater_than_or_equal_to(second.clone())
            ),
            [2],
            "{name}"
        );
    }
}

/// The start of a year, a month, a day and an hour on each side of the
/// epoch, and the epoch, in microseconds after it and in order.
fn list_unit_starts() -> Vec<i64> {
    let unit_starts = [
        "1969-01-01T00:00:00",
        "1969-12-01T00:00:00",
        "1969-12-31T00:00:00",
        "1969-12-31T23:00:00",
        "1970-01-01T00:00:00",
        "2001-01-01T00:00:00",
        "2001-03-01T00:00:00",
        "2001-03-15T00:00:00",
        "2001-03-15T07:00:00",
    ];
    unit_starts
        .iter()
        .map(|start| {
            let start = Datum::timestamp_from_str(start).unwrap();
            let PrimitiveLiteral::Long(micros) = *start.literal() else {
                panic!("a timestamp is held as a long, not {start:?}");
            };
            micros
        })
        .collect()
}

/// The instant `micros` after the epoch, as a SQL constant.
fn write_timestamp(micros: i64) -> String {
    format!("TIMESTAMP '{}'", Datum::timestamp_micros(micros))
}

/// What a query asks of `at`: as SQL, and as the same comparison of a row's
/// instant.
type TimeCondition = (String, Box<dyn Fn(i64) -> bool>);

/// What a query asks of `at` against `bounds`, instants in order: an
/// equality with each and an open range below it, and the three bounded
/// ranges between each two.
fn list_time_conditions(bounds: &[i64]) -> Vec<TimeCondition> {
    let mut conditions: Vec<TimeCondition> = Vec::new();
    for (position, &low) in bounds.iter().enumerate() {
        let low_sql = write_timestamp(low);
        conditions.push((
            format!(r#""at" = {low_sql}"#),
            Box::new(move |at| at == low),
        ));
        conditions.push((format!(r#""at" < {low_sql}"#), Box::new(move |at| at < low)));
        for &high in &bounds[position + 1..] {
            let high_sql = write_timestamp(high);
            conditions.push((
                format!(r#""at" >= {low_sql} AND "at" < {high_sql}"#),
                Box::new(move |at| low <= at && at < high),
            ));
            conditions.push((
                format!(r#""at" > {low_sql} AND "at" <= {high_sql}"#),
                Box::new(move |at| low < at && at <= high),
            ));
            conditions.push((
                format!(r#""at" BETWEEN {low_sql} AND {high_sql}"#),
                Box::new(move |at| low <= at && at <= high),
            ));
        }
    }
    conditions
}

/// A time filter returns the rows it holds for and no other, whichever time
/// transform cut the table's files: the rows sit on the starts of years,
/// months, days and hours and one microsecond to either side, where a
/// partition value or a bound rounded the wrong way loses or adds a row.
#[test]
fn a_time_filter_returns_exactly_the_rows_it_holds_for_under_every_time_transform() {
    let Some(harness) = harness() else { return };
    let unit_starts = list_unit_starts();
    let instants: Vec<i64> = unit_starts
        .iter()
        .flat_map(|start| [start - 1, *start, start + 1])
        .collect();
    let rows: Vec<String> = (0..)
        .zip(&instants)
        .map(|(id, at)| format!("({id}, {})", write_timestamp(*at)))
        .collect();
    let conditions = list_time_conditions(&unit_starts);
    for (transform, name) in [
        (Transform::Year, "year"),
        (Transform::Month, "month"),
        (Transform::Day, "day"),
        (Transform::Hour, "hour"),
    ] {
        let table = format!("edges_by_{name}.events");
        harness.partitioned_namespace(
            &format!("edges_by_{name}"),
            "events",
            events_schema(),
            2,
            &format!("at_{name}"),
            transform,
        );
        let (catalog, mut planner) = harness.pivot();
        let insert = format!("INSERT INTO {table} VALUES {}", rows.join(", "));
        harness.execute(&catalog, &mut planner, &insert).unwrap();

        for (condition, holds_for) in &conditions {
            let select = format!("SELECT id FROM {table} WHERE {condition} ORDER BY id");
            let returned = harness.query(&catalog, &mut planner, &select);

            let expected: Vec<Option<i64>> = (0..)
                .zip(&instants)
                .filter(|(_, at)| holds_for(**at))
                .map(|(id, _)| Some(id))
                .collect();
            assert_eq!(int64_column(&returned, 0), expected, "{name}: {condition}");
        }
    }
}

#[test]
fn a_truncate_partition_records_each_rows_prefix() {
    let Some(harness) = harness() else { return };
    let transform = Transform::Truncate(3);
    let namespace = harness.partitioned_namespace(
        "byprefix",
        "orders",
        orders_schema(),
        2,
        "customer_prefix",
        transform,
    );
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO byprefix.orders VALUES (1, 'annie', 1.0), (2, 'anna', 2.0), (3, 'bob', 3.0)",
        )
        .unwrap();

    let files = harness.live_data_files(&namespace, "orders");
    assert_eq!(
        first_partition_values(&files),
        [
            Some(transformed(&transform, &Datum::string("annie"))),
            Some(transformed(&transform, &Datum::string("bob"))),
        ]
    );
    assert_eq!(files.iter().map(|file| file.record_count()).sum::<u64>(), 3);
    assert_eq!(
        harness.scan_ids(
            &namespace,
            "orders",
            Reference::new("customer").equal_to(Datum::string("bob"))
        ),
        [3]
    );
}

#[test]
fn rows_inside_a_written_file_follow_the_tables_sort_order() {
    let Some(harness) = harness() else { return };
    let schema = orders_schema();
    let sort_order = SortOrder::builder()
        .with_order_id(1)
        .with_sort_field(SortField {
            source_id: 2,
            transform: Transform::Identity,
            direction: SortDirection::Ascending,
            null_order: NullOrder::First,
        })
        .build(&schema)
        .unwrap();
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(schema)
        .sort_order(sort_order)
        .build();
    let namespace = harness.namespace_for("sorted", creation);
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO sorted.orders VALUES (1, 'cy', 1.0), (2, 'ann', 2.0), (3, 'bob', 3.0)",
        )
        .unwrap();

    let files = harness.live_data_files(&namespace, "orders");
    let table = harness.load(&namespace, "orders");
    assert_eq!(files.len(), 1);
    assert_eq!(
        files[0].sort_order_id().map(i64::from),
        Some(table.metadata().default_sort_order_id())
    );
    assert_eq!(
        harness.scan_ids_in_read_order(&namespace, "orders", Predicate::AlwaysTrue),
        [2, 3, 1]
    );
}

#[test]
fn a_file_written_into_a_table_sorted_descending_records_the_unsorted_order() {
    let Some(harness) = harness() else { return };
    let schema = orders_schema();
    let sort_order = SortOrder::builder()
        .with_order_id(1)
        .with_sort_field(SortField {
            source_id: 2,
            transform: Transform::Identity,
            direction: SortDirection::Descending,
            null_order: NullOrder::Last,
        })
        .build(&schema)
        .unwrap();
    let creation = TableCreation::builder()
        .name("orders".to_string())
        .schema(schema)
        .sort_order(sort_order)
        .build();
    let namespace = harness.namespace_for("sorted_descending", creation);
    let (catalog, mut planner) = harness.pivot();

    harness
        .execute(
            &catalog,
            &mut planner,
            "INSERT INTO sorted_descending.orders VALUES (1, 'cy', 1.0), (2, 'ann', 2.0)",
        )
        .unwrap();

    let files = harness.live_data_files(&namespace, "orders");
    let table = harness.load(&namespace, "orders");
    assert_eq!(files.len(), 1);
    assert_ne!(table.metadata().default_sort_order_id(), 0);
    assert_eq!(files[0].sort_order_id(), Some(0));
}

#[test]
fn a_commit_onto_a_table_created_again_since_the_insert_was_bound_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("reborn", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO reborn.orders VALUES (1, 'ann', 1.0)",
    );
    let old_location = harness
        .load(&namespace, "orders")
        .metadata()
        .location()
        .to_string();
    harness.drop_table(&namespace, "orders");
    harness.create_table(&namespace, "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[7], &["new"], &[7.0]));
    harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM reborn.orders",
        |rows| total_rows(rows) == 1,
    );

    let error = harness
        .block_on(transaction.commit())
        .unwrap_err()
        .to_string();

    assert!(error.contains("created again"), "{error}");
    let table = harness.load(&namespace, "orders");
    assert_eq!(table.metadata().snapshots().count(), 1);
    let live = harness.live_data_files(&namespace, "orders");
    assert_eq!(live.len(), 1);
    assert_eq!(
        data_objects_under(&old_location),
        [live[0].file_path().rsplit('/').next().unwrap().to_string()]
    );
}

#[test]
fn an_insert_racing_a_column_rename_lands_with_its_bounds_under_the_original_field_id() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("renamed_under", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO renamed_under.orders VALUES (1, 'ann', 1.0)",
    );
    harness.set_schema(
        &namespace,
        "orders",
        &schema(
            1,
            vec![
                field(1, "id", PrimitiveType::Long),
                field(2, "buyer", PrimitiveType::String),
                field(3, "amount", PrimitiveType::Double),
            ],
        ),
    );

    harness.block_on(transaction.commit()).unwrap();

    let files = harness.live_data_files(&namespace, "orders");
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].lower_bounds()[&2], Datum::string("ann"));
    let rows = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id, buyer FROM renamed_under.orders",
        |rows| total_rows(rows) == 1,
    );
    assert_eq!(string_column(&rows, 1), [Some("ann".to_string())]);
}

#[test]
fn an_insert_racing_a_column_drop_lands_and_reads_back_without_the_column() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("dropped_under", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO dropped_under.orders VALUES (1, 'ann', 1.0)",
    );
    harness.set_schema(
        &namespace,
        "orders",
        &schema(
            1,
            vec![
                field(1, "id", PrimitiveType::Long),
                field(3, "amount", PrimitiveType::Double),
            ],
        ),
    );

    harness.block_on(transaction.commit()).unwrap();

    let files = harness.live_data_files(&namespace, "orders");
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].lower_bounds()[&1], Datum::long(1));
    let rows = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id, amount FROM dropped_under.orders",
        |rows| total_rows(rows) == 1,
    );
    assert_eq!(int64_column(&rows, 0), [Some(1)]);
    assert_eq!(float64_column(&rows, 1), [Some(1.0)]);
}

/// The spec change adds no snapshot, so the commit built on the bound version
/// is the catalog's next one: the file lands under the spec it was written
/// with, which the table still holds.
#[test]
fn an_insert_racing_a_partition_spec_change_lands_under_the_spec_it_was_written_with() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("respecced_under", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO respecced_under.orders VALUES (1, 'ann', 1.0)",
    );
    harness.set_partition_spec(
        &namespace,
        "orders",
        UnboundPartitionSpec::builder()
            .with_spec_id(1)
            .add_partition_field(2, "customer", Transform::Identity)
            .unwrap()
            .build(),
    );

    harness.block_on(transaction.commit()).unwrap();

    let table = harness.load(&namespace, "orders");
    assert_eq!(table.metadata().default_partition_spec_id(), 1);
    assert_eq!(table.metadata().snapshots().count(), 1);
    assert_eq!(harness.live_data_files(&namespace, "orders").len(), 1);
    let rows = harness.query_until(
        &catalog,
        &mut planner,
        "SELECT id FROM respecced_under.orders",
        |rows| total_rows(rows) == 1,
    );
    assert_eq!(int64_column(&rows, 0), [Some(1)]);
}

/// Another writer's snapshot refuses the commit built on the bound version,
/// and the version the commit would be rebuilt on has another default spec.
#[test]
fn a_commit_rebuilt_on_a_version_whose_partition_spec_changed_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("respecced", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    let transaction = catalog.begin_transaction();
    harness.stage(
        &mut planner,
        &transaction,
        "INSERT INTO respecced.orders VALUES (1, 'ann', 1.0)",
    );
    harness.append(&namespace, "orders", orders(&[2], &["bob"], &[2.0]));
    harness.set_partition_spec(
        &namespace,
        "orders",
        UnboundPartitionSpec::builder()
            .with_spec_id(1)
            .add_partition_field(2, "customer", Transform::Identity)
            .unwrap()
            .build(),
    );

    let error = harness
        .block_on(transaction.commit())
        .unwrap_err()
        .to_string();

    assert!(error.contains("partition spec id"), "{error}");
    let table = harness.load(&namespace, "orders");
    assert_eq!(table.metadata().snapshots().count(), 1);
    assert_eq!(harness.data_objects(&namespace, "orders").len(), 1);
}

/// The manifests among `paths`, objects a query read: the Avro objects other
/// than manifest lists.
fn list_manifests_among(paths: &[String]) -> Vec<&String> {
    paths
        .iter()
        .filter(|path| path.ends_with(".avro"))
        .filter(|path| !path.rsplit('/').next().unwrap().starts_with("snap-"))
        .collect()
}

/// The manifest lists among `paths`, objects a query read.
fn list_manifest_lists_among(paths: &[String]) -> Vec<&String> {
    paths
        .iter()
        .filter(|path| path.ends_with(".avro"))
        .filter(|path| path.rsplit('/').next().unwrap().starts_with("snap-"))
        .collect()
}

#[test]
fn a_column_binds_nullable_only_once_a_live_file_holds_a_null_in_it() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("observed_nulls", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let (catalog, _) = harness.pivot();
    let reference = planner::catalog::TableReference {
        datastore: DATASTORE.to_string(),
        schema: "observed_nulls".to_string(),
        table: "orders".to_string(),
    };
    let bind_nullability = || {
        let transaction = catalog.begin_transaction();
        let binding = transaction.bind_table(&reference).unwrap().unwrap();
        binding.nullability()
    };
    let without_a_customer = RecordBatch::try_new(
        Arc::new(schema_to_arrow_schema(&orders_schema()).unwrap()),
        vec![
            Arc::new(Int64Array::from(vec![2])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(Float64Array::from(vec![2.0])),
        ],
    )
    .unwrap();

    let without_nulls = bind_nullability();
    harness.append(&namespace, "orders", without_a_customer);
    let deadline = Instant::now() + REFRESH_TIMEOUT;
    let mut with_a_null = bind_nullability();
    while with_a_null == without_nulls && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
        with_a_null = bind_nullability();
    }

    assert_eq!(without_nulls, [false, false, false]);
    assert_eq!(with_a_null, [false, true, false]);
}

/// One row of [`orders_schema`] whose customer is NULL.
fn order_without_a_customer(id: i64) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(schema_to_arrow_schema(&orders_schema()).unwrap()),
        vec![
            Arc::new(Int64Array::from(vec![id])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(Float64Array::from(vec![1.0])),
        ],
    )
    .unwrap()
}

/// A namespace `name` whose table `orders` is partitioned by `id`: the
/// partition `id = 1` holds a customer, the partition `id = 2` a NULL one,
/// each written by a commit of its own.
fn create_orders_with_a_null_customer_in_one_partition(
    harness: &Harness,
    name: &str,
) -> NamespaceIdent {
    let namespace = harness.partitioned_namespace(
        name,
        "orders",
        orders_schema(),
        1,
        "id",
        Transform::Identity,
    );
    for (id, batch) in [
        (1, orders(&[1], &["ann"], &[1.0])),
        (2, order_without_a_customer(2)),
    ] {
        harness.append_to_partition(
            &namespace,
            "orders",
            batch,
            Some(vec![Some(Literal::long(id))]),
            WriterProperties::default(),
        );
    }
    namespace
}

/// A binding of `schema.orders` as a query starts with it, no filter pushed.
fn bind_orders(catalog: &PivotCatalog, schema: &str) -> Box<dyn BoundTable> {
    bind(catalog, schema, "orders")
}

/// A binding of `schema.table` as a query starts with it, no filter pushed.
fn bind(catalog: &PivotCatalog, schema: &str, table: &str) -> Box<dyn BoundTable> {
    let reference = planner::catalog::TableReference {
        datastore: DATASTORE.to_string(),
        schema: schema.to_string(),
        table: table.to_string(),
    };
    catalog
        .begin_transaction()
        .bind_table(&reference)
        .unwrap()
        .unwrap()
}

/// The filter `id = value` over [`orders_schema`].
fn id_equals(value: i64) -> Expression {
    Expression::Compare(Compare {
        left: Box::new(Expression::Ref(Ref {
            column_idx: 0,
            return_type: planner::types::Type::Int64,
            name: None,
        })),
        right: Box::new(Expression::Constant(Scalar::new(
            Arc::new(Int64Array::from(vec![value])) as ArrayRef,
        ))),
        compare_type: CompareType::Equal,
        return_type: planner::types::Type::Boolean,
    })
}

#[test]
fn a_filter_that_keeps_only_partitions_without_nulls_binds_the_column_as_not_nullable() {
    let Some(harness) = harness() else { return };
    create_orders_with_a_null_customer_in_one_partition(&harness, "kept_nulls");
    let (catalog, _) = harness.pivot();
    let mut filtered = bind_orders(&catalog, "kept_nulls");
    filtered.pushdown_filter(id_equals(1)).unwrap();

    let nullability_of_the_partition = filtered.nullability();
    let nullability_of_the_table = bind_orders(&catalog, "kept_nulls").nullability();

    assert_eq!(nullability_of_the_partition, [false, false, false]);
    assert_eq!(nullability_of_the_table, [false, true, false]);
}

#[test]
fn asking_a_filtered_binding_for_nullability_reads_what_its_scan_reads_and_no_more() {
    let Some(harness) = harness() else { return };
    create_orders_with_a_null_customer_in_one_partition(&harness, "nullability_reads");
    let reads = ReadLog::default();
    let (catalog, _) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let mut filtered = bind_orders(&catalog, "nullability_reads");
    filtered.pushdown_filter(id_equals(1)).unwrap();
    reads.take();

    let nullability = filtered.nullability();
    let nullability_reads = reads.take();
    filtered
        .compile_scan(
            harness.dispatcher(),
            dispatch::Projection::columns(vec![0, 1]),
            Vec::new(),
            false,
        )
        .unwrap();
    let scan_reads = reads.take();

    assert_eq!(nullability, [false, false, false]);
    assert_eq!(
        list_manifests_among(&nullability_reads).len(),
        1,
        "the manifest of the kept partition alone: {nullability_reads:?}"
    );
    assert_eq!(
        nullability_reads
            .iter()
            .filter(|path| path.ends_with(".parquet"))
            .count(),
        1,
        "{nullability_reads:?}"
    );
    assert!(scan_reads.is_empty(), "{scan_reads:?}");
}

#[test]
fn a_required_column_binds_as_not_nullable_with_nothing_read() {
    let Some(harness) = harness() else { return };
    let keys_schema = schema(0, vec![field(1, "id", PrimitiveType::Long)]);
    let namespace = harness.namespace("required_keys", "orders", keys_schema.clone());
    harness.append(
        &namespace,
        "orders",
        RecordBatch::try_new(
            Arc::new(schema_to_arrow_schema(&keys_schema).unwrap()),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap(),
    );
    create_orders_with_a_null_customer_in_one_partition(&harness, "required_and_optional");
    let reads = ReadLog::default();
    let (catalog, _) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let required_alone = bind_orders(&catalog, "required_keys");
    let required_and_optional = bind_orders(&catalog, "required_and_optional");
    reads.take();

    let nullability_of_the_required = required_alone.nullability();
    let required_reads = reads.take();
    let nullability_with_an_optional = required_and_optional.nullability();

    assert_eq!(nullability_of_the_required, [false]);
    assert!(required_reads.is_empty(), "{required_reads:?}");
    assert_eq!(nullability_with_an_optional, [false, true, false]);
}

#[test]
fn a_binding_whose_scan_failed_to_load_binds_its_optional_columns_nullable_until_a_load_succeeds() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("unloaded_nulls", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let reads = ReadLog::default();
    let (catalog, _) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let binding = bind_orders(&catalog, "unloaded_nulls");
    reads.fail_next_footer();

    let nullability_after_a_failed_load = binding.nullability();
    let nullability_after_a_load = binding.nullability();

    assert_eq!(nullability_after_a_failed_load, [false, true, true]);
    assert_eq!(nullability_after_a_load, [false, false, false]);
}

#[test]
fn a_query_after_a_refresh_of_an_unchanged_table_reads_no_manifest() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("steady", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[2], &["bob"], &[2.0]));
    let reads = ReadLog::default();
    let datastore = harness.open_datastore(HashMap::new(), Arc::new(reads.clone()));
    let (catalog, mut planner) = harness.pivot_over(datastore.clone());
    let sql = "SELECT id FROM steady.orders ORDER BY id";

    let first = harness.query(&catalog, &mut planner, sql);
    let first_reads = reads.take();
    harness.block_on(datastore.refresh()).unwrap();
    let second = harness.query(&catalog, &mut planner, sql);
    let second_reads = reads.take();

    assert_eq!(int64_column(&first, 0), [Some(1), Some(2)]);
    assert_eq!(int64_column(&second, 0), [Some(1), Some(2)]);
    assert_eq!(
        list_manifests_among(&first_reads).len(),
        2,
        "{first_reads:?}"
    );
    assert!(
        list_manifests_among(&second_reads).is_empty(),
        "{second_reads:?}"
    );
}

#[test]
fn a_second_query_over_an_entry_reads_its_manifest_list_again_and_no_manifest() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("requeried", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[2], &["bob"], &[2.0]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let sql = "SELECT id FROM requeried.orders ORDER BY id";

    let first = harness.query(&catalog, &mut planner, sql);
    let first_reads = reads.take();
    let second = harness.query(&catalog, &mut planner, sql);
    let second_reads = reads.take();

    assert_eq!(int64_column(&first, 0), [Some(1), Some(2)]);
    assert_eq!(int64_column(&second, 0), [Some(1), Some(2)]);
    assert_eq!(
        list_manifests_among(&first_reads).len(),
        2,
        "{first_reads:?}"
    );
    assert_eq!(
        list_manifest_lists_among(&second_reads).len(),
        1,
        "{second_reads:?}"
    );
    assert!(
        list_manifests_among(&second_reads).is_empty(),
        "{second_reads:?}"
    );
}

#[test]
fn a_table_created_again_under_its_name_is_read_from_its_own_manifests() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("remade", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let reads = ReadLog::default();
    let datastore = harness.open_datastore(HashMap::new(), Arc::new(reads.clone()));
    let (catalog, mut planner) = harness.pivot_over(datastore.clone());
    let sql = "SELECT id FROM remade.orders ORDER BY id";
    harness.query(&catalog, &mut planner, sql);
    harness.drop_table(&namespace, "orders");
    harness.create_table(&namespace, "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[7], &["new"], &[7.0]));
    harness.block_on(datastore.refresh()).unwrap();
    reads.take();

    let remade = harness.query(&catalog, &mut planner, sql);
    let remade_reads = reads.take();

    assert_eq!(int64_column(&remade, 0), [Some(7)]);
    assert_eq!(
        list_manifests_among(&remade_reads).len(),
        1,
        "{remade_reads:?}"
    );
}

#[test]
fn a_query_after_a_new_snapshot_reads_only_the_manifests_that_joined() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("advancing", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    harness.append(&namespace, "orders", orders(&[2], &["bob"], &[2.0]));
    let reads = ReadLog::default();
    let (catalog, mut planner) = harness.pivot_with(HashMap::new(), Arc::new(reads.clone()));
    let sql = "SELECT id FROM advancing.orders ORDER BY id";
    harness.query(&catalog, &mut planner, sql);
    reads.take();

    harness.append(&namespace, "orders", orders(&[3], &["cy"], &[3.0]));
    let after = harness.query_until(&catalog, &mut planner, sql, |batches| {
        total_rows(batches) == 3
    });
    let reads = reads.take();

    assert_eq!(int64_column(&after, 0), [Some(1), Some(2), Some(3)]);
    assert_eq!(list_manifests_among(&reads).len(), 1, "{reads:?}");
}

/// Create `schema.events (id BIGINT, kind VARCHAR, doc VARIANT)` through
/// Pivot with the clauses `clauses` after its columns, and insert each of
/// `inserts`, a `VALUES` list, as a statement of its own, so each lands in
/// files of its own.
fn create_events(
    harness: &Harness,
    catalog: &PivotCatalog,
    planner: &mut Planner,
    schema: &str,
    clauses: &str,
    inserts: &[&str],
) {
    let create =
        format!("CREATE TABLE {schema}.events (id BIGINT, kind VARCHAR, doc VARIANT) {clauses}");
    harness.execute(catalog, planner, &create).unwrap();
    for rows in inserts {
        let insert = format!("INSERT INTO {schema}.events VALUES {rows}");
        harness.execute(catalog, planner, &insert).unwrap();
    }
}

#[test]
fn a_variant_field_reads_from_files_that_shredded_different_fields() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("shredded", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    create_events(
        &harness,
        &catalog,
        &mut planner,
        "shredded",
        "",
        &[
            r#"(1, 'x', '{"a": 10}'), (2, 'x', '{"tags": [1]}')"#,
            r#"(3, 'y', '{"b": "s"}'), (4, 'y', NULL), (5, 'y', '{"b": "t"}')"#,
        ],
    );

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT doc.a FROM shredded.events ORDER BY id",
    );

    assert_eq!(
        string_column(&rows, 0),
        [Some("10".to_string()), None, None, None, None]
    );
    assert_eq!(
        harness.shredded_leaves(&namespace, "events"),
        [
            ["doc.typed_value.a.typed_value"],
            ["doc.typed_value.b.typed_value"]
        ]
    );
}

#[test]
fn typed_and_nested_variant_extracts_read_from_files_that_shredded_different_fields() {
    let Some(harness) = harness() else { return };
    harness.namespace("typed", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    create_events(
        &harness,
        &catalog,
        &mut planner,
        "typed",
        "",
        &[
            r#"(1, 'x', '{"a": 10, "owner": {"id": 7}}'), (2, 'x', '{"tags": [1, 2]}')"#,
            r#"(3, 'y', '{"b": "s", "owner": {"id": 9}}'), (4, 'y', NULL), (5, 'y', '{"a": 50.5}')"#,
        ],
    );

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT CAST(doc.a AS DOUBLE), CAST(doc.owner.id AS BIGINT), CAST(doc.tags AS VARCHAR)
         FROM typed.events ORDER BY id",
    );

    assert_eq!(
        float64_column(&rows, 0),
        [Some(10.0), None, None, None, Some(50.5)]
    );
    assert_eq!(int64_column(&rows, 1), [Some(7), None, Some(9), None, None]);
    assert_eq!(
        string_column(&rows, 2),
        [None, Some("[1,2]".to_string()), None, None, None]
    );
}

#[test]
fn a_scan_handed_a_variant_extract_emits_the_field_alone() {
    let Some(harness) = harness() else { return };
    harness.namespace("extracted", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    create_events(
        &harness,
        &catalog,
        &mut planner,
        "extracted",
        "",
        &[r#"(1, 'x', '{"a": 10, "b": "s"}'), (2, 'x', '{"b": "t"}')"#],
    );
    let binding = bind(&catalog, "extracted", "events");
    let extract_of_a = dispatch::Projection::columns_with_extracts(
        vec![2],
        vec![Some(dispatch::VariantExtract {
            path: vec!["a".to_string()],
            as_type: Some(arrow_schema::DataType::Int64),
        })],
    );

    let scanned = binding
        .compile_scan(harness.dispatcher(), extract_of_a, Vec::new(), false)
        .unwrap()
        .collect()
        .unwrap();

    assert!(binding.applies_variant_extracts());
    assert_eq!(int64_column(&scanned, 0), [Some(10), None]);
}

#[test]
fn a_variant_extract_reads_under_a_filter_on_a_partitioned_table() {
    let Some(harness) = harness() else { return };
    harness.namespace("bykind", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    create_events(
        &harness,
        &catalog,
        &mut planner,
        "bykind",
        "PARTITIONED BY (kind)",
        &[
            r#"(1, 'click', '{"a": 10}'), (2, 'view', '{"a": 20}'), (3, 'click', '{"b": 1}')"#,
            r#"(4, 'click', '{"a": 40}'), (5, 'view', NULL)"#,
        ],
    );

    let clicks = harness.query(
        &catalog,
        &mut planner,
        "SELECT id, CAST(doc.a AS BIGINT) FROM bykind.events
         WHERE kind = 'click' AND id > 1 ORDER BY id",
    );

    assert_eq!(int64_column(&clicks, 0), [Some(3), Some(4)]);
    assert_eq!(int64_column(&clicks, 1), [None, Some(40)]);
}

#[test]
fn a_filter_on_a_variant_field_keeps_the_rows_that_hold_the_value() {
    let Some(harness) = harness() else { return };
    harness.namespace("matched", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();
    create_events(
        &harness,
        &catalog,
        &mut planner,
        "matched",
        "",
        &[
            r#"(1, 'x', '{"a": 40}'), (2, 'x', '{"a": 7}')"#,
            r#"(3, 'y', '{"b": 1}'), (4, 'y', '{"a": 40, "b": 2}'), (5, 'y', NULL)"#,
        ],
    );

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT id FROM matched.events WHERE CAST(doc.a AS BIGINT) = 40 ORDER BY id",
    );

    assert_eq!(int64_column(&rows, 0), [Some(1), Some(4)]);
}

#[test]
fn a_variant_extract_is_null_for_a_file_that_predates_the_column() {
    let Some(harness) = harness() else { return };
    let namespace = harness.v3_namespace("late_docs", "orders", orders_schema());
    harness.append(&namespace, "orders", orders(&[1], &["ann"], &[1.0]));
    let mut fields = orders_schema().as_struct().fields().to_vec();
    fields.push(Arc::new(NestedField::optional(
        4,
        "doc",
        Type::Variant(VariantType),
    )));
    harness.set_schema(&namespace, "orders", &schema(1, fields));
    let (catalog, mut planner) = harness.pivot();
    harness
        .execute(
            &catalog,
            &mut planner,
            r#"INSERT INTO late_docs.orders VALUES (2, 'bob', 2.0, '{"a": 5}')"#,
        )
        .unwrap();

    let rows = harness.query(
        &catalog,
        &mut planner,
        "SELECT CAST(doc.a AS BIGINT), CAST(doc AS VARCHAR) FROM late_docs.orders ORDER BY id",
    );

    assert_eq!(int64_column(&rows, 0), [None, Some(5)]);
    assert_eq!(
        string_column(&rows, 1),
        [None, Some(r#"{"a":5}"#.to_string())]
    );
}

#[test]
fn create_table_registers_a_variant_column_as_one_variant_field() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("declared", "orders", orders_schema());
    let (catalog, mut planner) = harness.pivot();

    create_events(&harness, &catalog, &mut planner, "declared", "", &[]);

    let table = harness.load(&namespace, "events");
    let metadata = table.metadata();
    let doc = metadata.current_schema().field_by_name("doc").unwrap();
    assert_eq!(*doc.field_type, Type::Variant(VariantType));
    assert_eq!(metadata.last_column_id(), 3);
    assert!(!metadata.properties().contains_key("pivot.logical-types"));
}

#[test]
fn a_table_whose_property_names_a_variant_is_refused() {
    let Some(harness) = harness() else { return };
    let namespace = harness.namespace("recorded", "orders", orders_schema());
    harness.set_property(
        &namespace,
        "orders",
        "pivot.logical-types",
        r#"{"2":"Variant"}"#,
    );
    let (catalog, mut planner) = harness.pivot();

    let error = harness.plan_error(&catalog, &mut planner, "SELECT id FROM recorded.orders");
    harness.drop_table(&namespace, "orders");

    assert!(
        error.contains("pivot.logical-types") && error.contains("Variant"),
        "{error}"
    );
}
