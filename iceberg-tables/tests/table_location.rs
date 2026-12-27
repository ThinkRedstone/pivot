//! Where a table's objects are and how they are named: a key under the
//! table's store and the URI its metadata records convert both ways, in a
//! datastore's own store and in the store of a catalog table that spells
//! its root and names its paths itself.

mod support;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use dispatch::Projection;
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, FormatVersion, ManifestWriterBuilder,
    NestedField, PrimitiveType, Schema, SortOrder, TableMetadataBuilder, Type,
    UnboundPartitionSpec,
};
use iceberg_tables::commit::TableCreation;
use iceberg_tables::metadata::layout::METADATA_PATH_PROPERTY;
use iceberg_tables::test_support::MemoryMetadataStore;
use iceberg_tables::{Error, MetadataFile, Table, TableLocation};
use object_storage::{DataFile, DataFileLocation, LocalStore, ObjectPath, ObjectStore};
use parquet_engine::{ScanSelection, table_input};
use planner::catalog::SchemaQualifiedTableName;
use support::{
    Fixture, append, choose_next_snapshot_id, columns, commit_manifests, commit_replace, entry,
    live_entry, lower_manifest_merge_threshold, paths, table_name, test_pool, v_equals,
};
use uuid::Uuid;

/// The location of a catalog table whose metadata names `table_uri` as the
/// table's own and sets `properties`, read through a store opened on the
/// filesystem root.
fn open_catalog_table(table_uri: &str, properties: HashMap<String, String>) -> TableLocation {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::optional(1, "v", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let metadata = TableMetadataBuilder::new(
        schema,
        UnboundPartitionSpec::builder().build(),
        SortOrder::unsorted_order(),
        table_uri.to_string(),
        FormatVersion::V3,
        properties,
    )
    .unwrap()
    .build()
    .unwrap()
    .metadata;
    let metadata_file = MetadataFile {
        location: format!("{table_uri}/metadata/v1.metadata.json"),
        metadata: Arc::new(metadata),
    };
    let at_root: Arc<dyn ObjectStore> = Arc::new(LocalStore::new("/").unwrap());
    TableLocation::of_catalog_table(
        &SchemaQualifiedTableName::new("db", "t"),
        at_root,
        &metadata_file,
    )
    .unwrap()
}

#[test]
fn a_datastores_own_store_addresses_files_from_its_root() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path().join("db")).unwrap());

    let location = TableLocation::in_datastore_store(
        &SchemaQualifiedTableName::new("main", "t"),
        store,
        ObjectPath::new("t"),
    )
    .unwrap();
    let file = location
        .locate_file_at_uri(
            &format!("file://{}/db/t/pivot-1.parquet", dir.path().display()),
            3,
        )
        .unwrap();

    assert_eq!(
        location.table_uri(),
        format!("file://{}/db/t", dir.path().display())
    );
    assert!(matches!(
        file.source,
        DataFileLocation::Local(path) if path == dir.path().join("db/t/pivot-1.parquet")
    ));
}

/// What a read of `file` is cached under and where it reads from.
fn identity_and_source(file: DataFile) -> (String, u64, std::path::PathBuf) {
    let DataFileLocation::Local(source) = file.source else {
        panic!("a local store reads from a path");
    };
    (file.file.path.as_str().to_string(), file.file.size, source)
}

#[test]
fn a_file_named_by_its_path_is_the_file_at_its_uri() {
    let dir = tempfile::tempdir().unwrap();
    let prefixed: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path().join("db")).unwrap());
    let directory_from_root = dir.path().join("db/t").display().to_string();
    let locations = [
        TableLocation::in_datastore_store(
            &SchemaQualifiedTableName::new("main", "t"),
            prefixed,
            ObjectPath::new("t"),
        )
        .unwrap(),
        open_catalog_table(&format!("file:{directory_from_root}"), HashMap::new()),
    ];
    let paths = [
        ObjectPath::new("data/pivot-1.parquet"),
        ObjectPath::new(format!("{}/shared/a.parquet", dir.path().display())),
    ];

    for location in &locations {
        for path in &paths {
            let by_path = location.locate_file_at_path(path, 7).unwrap();
            let by_uri = location
                .locate_file_at_uri(&location.build_uri_for_path(path).unwrap(), 7)
                .unwrap();

            assert_eq!(identity_and_source(by_path), identity_and_source(by_uri));
        }
    }
}

#[test]
fn a_data_file_uri_round_trips_to_the_same_path() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path()).unwrap());
    let location = TableLocation::in_datastore_store(
        &SchemaQualifiedTableName::new("main", "t"),
        store,
        ObjectPath::new("t1"),
    )
    .unwrap();
    let relative = ObjectPath::new("pivot-1.parquet");
    let adopted = ObjectPath::new(format!("{}/shared/a.parquet", dir.path().display()));

    let relative_uri = location.build_uri_for_path(&relative).unwrap();
    let adopted_uri = location.build_uri_for_path(&adopted).unwrap();

    assert_eq!(
        relative_uri,
        format!("file://{}/t1/pivot-1.parquet", dir.path().display())
    );
    assert_eq!(location.find_path_for_uri(&relative_uri).unwrap(), relative);
    assert_eq!(location.find_path_for_uri(&adopted_uri).unwrap(), adopted);
    assert_eq!(
        location.table_uri(),
        format!("file://{}/t1", dir.path().display())
    );
    assert_eq!(
        location.build_metadata_uri("m.avro"),
        format!("file://{}/t1/metadata/m.avro", dir.path().display())
    );
}

#[test]
fn a_table_spelling_its_root_another_way_names_its_files_that_way() {
    let dir = tempfile::tempdir().unwrap();
    let location = open_catalog_table(&format!("file:{}/t1", dir.path().display()), HashMap::new());
    let relative = ObjectPath::new("pivot-1.parquet");

    let uri = location.build_uri_for_path(&relative).unwrap();
    let path_of_other_spelling = location
        .find_path_for_uri(&format!(
            "file://{}/t1/pivot-1.parquet",
            dir.path().display()
        ))
        .unwrap();

    assert_eq!(
        uri,
        format!("file:{}/t1/pivot-1.parquet", dir.path().display())
    );
    assert_eq!(path_of_other_spelling, relative);
}

/// Two writers merge their files into one manifest. The filesystem root
/// stands in for the bucket, which each writer can spell independently.
async fn create_two_file_table(first: &str, second: &str) -> (Fixture, Arc<Table>, String) {
    let mut fixture = Fixture::new();
    let directory = fixture.location.table_uri();
    let directory = directory.strip_prefix("file://").unwrap();
    let writer = open_catalog_table(&format!("{first}{directory}"), HashMap::new());
    fixture.location = open_catalog_table(&format!("{second}{directory}"), HashMap::new());
    fixture.metadata_store = MemoryMetadataStore::new(fixture.location.clone());
    let one = fixture.write_data_file(entry("one", 10, 1, 1), 1);
    let first_uri = writer.build_uri_for_path(&one.file.path).unwrap();
    Table::create(
        &test_pool(),
        fixture.metadata_store.clone(),
        writer,
        &table_name(),
        fixture.cache_slot.clone(),
        TableCreation {
            table_uuid: Uuid::new_v4(),
            columns: &columns(),
            partition_by: &[],
            sort_by: &[],
            adopted: vec![one],
        },
    )
    .await
    .unwrap();
    let table = lower_manifest_merge_threshold(&fixture);
    let two = fixture.write_data_file(entry("two", 10, 2, 2), 2);
    let merged = append(&table, vec![two]).await;
    assert_eq!(merged.manifest_list().data_manifests().count(), 1);
    (fixture, merged, first_uri)
}

#[tokio::test]
async fn a_rewrite_removes_each_file_by_the_uri_its_manifest_records() {
    for (first, second) in [
        ("s3a://lake", "s3://lake"),
        ("s3://lake", "s3a://lake"),
        ("file:", "file://"),
    ] {
        let (_fixture, table, _) = create_two_file_table(first, second).await;

        let rewritten = commit_replace(
            &table,
            &["one.parquet", "two.parquet"],
            vec![entry("merged", 20, 1, 2)],
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(paths(&rewritten), ["merged.parquet"]);
    }
}

#[tokio::test]
async fn a_scan_shares_the_footer_loaded_by_table_path_across_uri_spellings() {
    let (_fixture, table, _) = create_two_file_table("s3a://lake", "s3://lake").await;
    let one = live_entry(&table, "one.parquet");
    let footers = table.load_footers(&[one.file]).unwrap();

    let scan = table.select_scan(&v_equals(1)).unwrap();

    assert!(Arc::ptr_eq(
        &footers[0].row_groups[0],
        &scan.row_groups.row_groups()[0]
    ));
}

/// Delete position 4 from each referenced file, with one blob per entry.
async fn delete_row_four(fixture: &Fixture, table: &Table, references: &[&str]) -> Arc<Table> {
    // A deletion-vector-v1 blob containing the single position 4.
    let blob = [
        0, 0, 0, 34, 209, 211, 57, 100, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58, 48, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 16, 0, 0, 0, 4, 0, 147, 202, 113, 177,
    ];
    let location = &fixture.location;
    let path = ObjectPath::new("deletes.puffin");
    let blobs = blob.repeat(references.len());
    location
        .store()
        .put(&location.resolve_table_path(&path), &blobs)
        .unwrap();
    let metadata = table.metadata();
    let output = location
        .build_file_io()
        .new_output(location.build_metadata_uri("deletes.avro"))
        .unwrap();
    let mut writer = ManifestWriterBuilder::new(
        output,
        Some(choose_next_snapshot_id(table)),
        metadata.current_schema().clone(),
        metadata.default_partition_spec().as_ref().clone(),
    )
    .build_v3_deletes();
    for (position, &reference) in references.iter().enumerate() {
        let vector = DataFileBuilder::default()
            .content(DataContentType::PositionDeletes)
            .file_path(location.build_uri_for_path(&path).unwrap())
            .file_format(DataFileFormat::Puffin)
            .file_size_in_bytes(blobs.len() as u64)
            .record_count(1)
            .referenced_data_file(Some(reference.to_string()))
            .content_offset(Some((position * blob.len()) as i64))
            .content_size_in_bytes(Some(blob.len() as i64))
            .build()
            .unwrap();
        writer
            .add_file(vector, metadata.last_sequence_number() + 1)
            .unwrap();
    }
    let deletes = writer.write_manifest_file().await.unwrap();
    let data = table.manifest_list().data_manifests().cloned();
    commit_manifests(fixture, table, data.chain([deletes]).collect()).await
}

/// The positions in its row group of each row a scan of `selection` emits,
/// sorted. The scan reads the deleted positions its files still have to
/// have read.
fn scan_live_positions(selection: &ScanSelection) -> Vec<u32> {
    let batches = table_input(
        &test_pool(),
        &selection.row_groups,
        Projection::columns([]),
        true,
    )
    .collect()
    .unwrap();
    let mut positions: Vec<u32> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(1)
                .as_primitive::<UInt32Type>()
                .values()
                .to_vec()
        })
        .collect();
    positions.sort_unstable();
    positions
}

#[tokio::test]
async fn a_scan_applies_a_vector_to_a_cached_file_recorded_under_an_alias() {
    let (fixture, table, first_uri) = create_two_file_table("s3://lake", "s3a://lake").await;
    table.select_scan(&[]).unwrap();
    let deleted = delete_row_four(&fixture, &table, &[&first_uri]).await;
    fixture.delete_data_manifests(&deleted);

    let scan = deleted.select_scan(&v_equals(1)).unwrap();
    let live_positions = scan_live_positions(&scan);

    assert_eq!(scan.row_groups.row_groups().len(), 1);
    assert_eq!(live_positions, [0, 1, 2, 3, 5, 6, 7, 8, 9]);
    assert_eq!(deleted.count_live_rows(), Some(19));
}

#[tokio::test]
async fn a_vector_can_spell_the_root_differently_from_both_the_file_and_the_table() {
    for (root, alias) in [
        ("s3://lake", "s3a://lake"),
        ("s3a://lake", "s3://lake"),
        ("file://", "file:"),
    ] {
        let (fixture, table, uri) = create_two_file_table(root, root).await;
        let reference = uri.replacen(root, alias, 1);
        let deleted = delete_row_four(&fixture, &table, &[&reference]).await;

        let scan = deleted.select_scan(&[]).unwrap();
        let untouched = deleted.select_scan(&v_equals(2)).unwrap();

        assert_eq!(scan_live_positions(&scan).len(), 19);
        assert_eq!(deleted.count_live_rows(), Some(19));
        assert_eq!(untouched.row_groups.total_rows(), 10);
    }
}

#[tokio::test]
async fn two_vectors_for_one_file_under_different_schemes_cannot_be_counted_twice() {
    let (fixture, table, uri) = create_two_file_table("s3://lake", "s3a://lake").await;
    let alias = uri.replacen("s3://", "s3a://", 1);
    let deleted = delete_row_four(&fixture, &table, &[&uri, &alias]).await;

    let scan = deleted.select_scan(&[]);

    assert!(matches!(scan, Err(Error::DeletionVector { .. })));
    assert_eq!(deleted.count_live_rows(), None);
}

#[tokio::test]
async fn changing_the_scheme_does_not_make_two_different_object_keys_match() {
    let (fixture, table, uri) = create_two_file_table("s3://lake", "s3://lake").await;
    // A trailing slash is part of the key in S3.
    let other = format!("{}/", uri.replacen("s3://", "s3a://", 1));
    let deleted = delete_row_four(&fixture, &table, &[&other]).await;

    let scan = deleted.select_scan(&v_equals(1)).unwrap();

    assert_eq!(scan.row_groups.total_rows(), 10);
}

#[tokio::test]
async fn a_vector_cannot_reference_the_same_key_in_another_bucket() {
    let (fixture, table, uri) = create_two_file_table("s3://lake", "s3a://lake").await;
    let other = uri.replacen("s3://lake", "s3://other", 1);
    let deleted = delete_row_four(&fixture, &table, &[&other]).await;

    let scan = deleted.select_scan(&[]);

    assert!(matches!(scan, Err(Error::FileOutsideTableStore { .. })));
    assert_eq!(deleted.count_live_rows(), None);
}

#[test]
fn a_uri_under_another_root_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path()).unwrap());
    let location = TableLocation::in_datastore_store(
        &SchemaQualifiedTableName::new("main", "t"),
        store,
        ObjectPath::new("t1"),
    )
    .unwrap();

    let error = location
        .find_path_for_uri("s3://elsewhere/t1/pivot-1.parquet")
        .unwrap_err();

    assert!(
        matches!(error, Error::FileOutsideTableStore { .. }),
        "{error}"
    );
}

#[test]
fn a_table_naming_its_own_paths_keeps_metadata_and_data_there() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().display().to_string();
    let location = open_catalog_table(
        &format!("file://{root}/t1"),
        HashMap::from([(
            METADATA_PATH_PROPERTY.to_string(),
            format!("file://{root}/elsewhere/meta"),
        )]),
    );
    // The store is opened on the filesystem root, so a key under it spells
    // the whole path.
    let key = |path: &str| ObjectPath::new(format!("{}/{path}", root.trim_start_matches('/')));

    let data_directory = location
        .data_directory_for(Some(&format!("file://{root}/t1/files/")))
        .unwrap();

    assert_eq!(
        location.build_metadata_uri("m.avro"),
        format!("file://{root}/elsewhere/meta/m.avro")
    );
    assert_eq!(
        location.metadata_key("m.avro"),
        key("elsewhere/meta/m.avro")
    );
    assert_eq!(data_directory, key("t1/files"));
    assert_eq!(location.data_directory_for(None).unwrap(), key("t1/data"));
}

#[test]
fn a_file_uploaded_under_the_table_is_named_relative_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path()).unwrap());
    let location = TableLocation::in_datastore_store(
        &SchemaQualifiedTableName::new("main", "t"),
        store,
        ObjectPath::new("t1"),
    )
    .unwrap();
    let file = ObjectPath::new("a.parquet");

    let in_data_directory = location
        .find_path_under(&location.data_directory_for(None).unwrap(), &file)
        .unwrap();
    let in_table_directory = location
        .find_path_under(location.directory(), &file)
        .unwrap();

    assert_eq!(in_data_directory, ObjectPath::new("data/a.parquet"));
    assert_eq!(in_table_directory, file);
    assert_eq!(
        location.build_uri_for_path(&in_data_directory).unwrap(),
        format!("file://{}/t1/data/a.parquet", dir.path().display())
    );
}

#[test]
fn a_file_uploaded_to_a_data_path_outside_the_table_is_named_by_its_absolute_key() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalStore::new(dir.path()).unwrap());
    let location = TableLocation::in_datastore_store(
        &SchemaQualifiedTableName::new("main", "t"),
        store,
        ObjectPath::new("t1"),
    )
    .unwrap();
    let data_path = format!("file://{}/elsewhere/t1-data", dir.path().display());

    let data_directory = location.data_directory_for(Some(&data_path)).unwrap();
    let named = location
        .find_path_under(&data_directory, &ObjectPath::new("a.parquet"))
        .unwrap();

    assert!(data_directory.is_absolute(), "{data_directory}");
    assert_eq!(
        named,
        ObjectPath::new(format!(
            "{}/elsewhere/t1-data/a.parquet",
            dir.path().display()
        ))
    );
    assert_eq!(
        location.build_uri_for_path(&named).unwrap(),
        format!("{data_path}/a.parquet")
    );
}
