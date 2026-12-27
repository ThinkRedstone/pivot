//! The Iceberg format: per table, numbered metadata files under
//! `<directory>/metadata/`, each version committed with a conditional write
//! that admits exactly one writer, so writers in several processes share a
//! table with no catalog service. An Iceberg reader reads a version from
//! the path of its metadata file.
//!
//! The table itself is the `iceberg-tables` crate's, with its directory as
//! its metadata store ([`DirectoryMetadataStore`]); this module adapts it to
//! the format seam.
//! A version is loaded from its metadata file and its manifest list alone.
//! Its live files are read through the parts its data manifests are cut
//! into, by partition and by column, when a scan, a commit or a maintenance
//! pass asks for them, and a scan finds the delete files of its partitions
//! through the parts its delete manifests are cut into, by partition; the
//! parts of every table are held in one cache, the
//! one the datastore was opened with, and
//! nothing else is kept of a manifest. A version holds no footer: a scan, a merge or a layout
//! measurement takes the row groups of the files it works on and lets go
//! of them when it is done. The row groups of the footers it read stay in
//! the same cache, within the same budget, where the next one takes them
//! as they are, with no file opened.
//! The open of a database of few files selects a scan of each table, so the
//! cache holds every part and every footer before the first query.
//!
//! A version's files come in its data manifests: a manifest is never
//! rewritten in place, so its path names the files it lists, and the
//! compacter, which keeps a table's files between its rounds, catches up
//! with a version by the manifests it has not taken, whoever wrote them.

use parquet_engine::{BoundSide, SortValue};
use std::any::Any;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

use catalog::datastore::DatastoreTableMetadata;
use dispatch::DataFlowDispatcher;
use iceberg_tables::commit::{COMMIT_RETRIES, ExpiryOutcome, TableCreation};
use iceberg_tables::delete::DeleteOutcome as IcebergDeleteOutcome;
use iceberg_tables::files::data_files::AddedDataFile;
use iceberg_tables::maintenance::expired_objects::ExpiredSnapshots;
use iceberg_tables::table_metadata_cache::{TableCacheSlot, TableMetadataCache};
use iceberg_tables::{
    CompactionInput, Partition, PartitionKeys, TableLocation, check_partition_terms,
};
use object_storage::{FileRef, ObjectPath, ObjectStore};
use parquet_engine::{RowGroupMetadata, ScanSelection};
use planner::catalog::{Column, SchemaQualifiedTableName};
use planner::expression::Expression;
use tracing::{info, warn};
use uuid::Uuid;

use crate::file_entry::FileEntry;
use crate::iceberg::directory_metadata_store::{DirectoryMetadataStore, metadata_location_version};
use crate::table::{TableFile, TableStorage};
use crate::table_format::{
    CommitOutcome, CompactionFile, DeleteOutcome, ManifestId, PartitionFiles, PartitionHandle,
    PartitionLayout, RemovedFile, SnapshotExpiry, Table, TableFactory, TablePartition,
    downcast_partition,
};

pub(crate) use iceberg_tables::{Error, Result};

pub(crate) mod directory_metadata_store;

/// What creates and loads the Iceberg tables of one database.
pub(crate) struct IcebergTableFactory {
    store: Arc<dyn ObjectStore>,
    dispatcher: DataFlowDispatcher,
    /// The cache every table of the database keeps its footers and the
    /// parts of its manifests in, each under its id, and a dropped table's
    /// are let go of from. Whoever opened the datastore made it, and may
    /// have handed it to other datastores too.
    table_metadata_cache: Arc<TableMetadataCache>,
}

impl IcebergTableFactory {
    pub(crate) fn new(
        store: Arc<dyn ObjectStore>,
        dispatcher: DataFlowDispatcher,
        table_metadata_cache: Arc<TableMetadataCache>,
    ) -> Self {
        Self {
            store,
            dispatcher,
            table_metadata_cache,
        }
    }

    /// Where the table the database knows by `id` keeps what is read of it.
    fn locate_cache_slot(&self, id: Uuid) -> TableCacheSlot {
        TableCacheSlot {
            cache: Arc::clone(&self.table_metadata_cache),
            table_id: id,
        }
    }
}

/// Refuse `partition_by`, the terms the new table `name` of `columns` is to
/// be partitioned by, unless each is a column, or a transform of one that
/// Iceberg takes over the column's type and an INSERT computes. A table
/// that adopts files is partitioned by columns alone: an adopted file sits
/// in one partition when its statistics prove every partition column
/// constant, which they do not prove of a transform.
fn check_partition_by(
    name: &SchemaQualifiedTableName,
    columns: &[Column],
    partition_by: &[String],
    adopts_files: bool,
) -> crate::Result<()> {
    check_partition_terms(&name.to_string(), columns, partition_by)?;
    // A term that passed the check and names no column is a transform.
    let transform = partition_by
        .iter()
        .find(|term| columns.iter().all(|column| &column.name != *term));
    match transform {
        Some(term) if adopts_files => {
            Err(crate::Error::AdoptingIntoPartitionTransform { term: term.clone() })
        }
        _ => Ok(()),
    }
}

#[async_trait::async_trait]
impl TableFactory for IcebergTableFactory {
    /// Write the table's first metadata version, holding the adopted files as
    /// its first snapshot when there are any. A partition term Iceberg
    /// cannot partition the table by is refused first, with nothing
    /// written. An adopted file of a partitioned table must sit in one
    /// partition, which its statistics prove of the partition columns; an
    /// Iceberg tuple has no "unknown" value, so one that does not is
    /// refused.
    async fn create_table(
        &self,
        directory: &ObjectPath,
        name: &SchemaQualifiedTableName,
        id: Uuid,
        columns: Vec<Column>,
        partition_by: Vec<String>,
        sort_by: Vec<String>,
        adopted: Vec<TableFile>,
    ) -> crate::Result<Arc<dyn Table>> {
        check_partition_by(name, &columns, &partition_by, !adopted.is_empty())?;
        let location =
            TableLocation::in_datastore_store(name, self.store.clone(), directory.clone())?;
        let entries = adopted
            .iter()
            .map(|file| adopted_entry(file, &partition_by))
            .collect::<Result<Vec<_>>>()?;
        let table = iceberg_tables::Table::create(
            &self.dispatcher,
            Arc::new(DirectoryMetadataStore::new(location.clone())),
            location,
            name,
            self.locate_cache_slot(id),
            TableCreation {
                table_uuid: id,
                columns: &columns,
                partition_by: &partition_by,
                sort_by: &sort_by,
                adopted: entries,
            },
        )
        .await?;
        Ok(Arc::new(IcebergTable::new(table)))
    }

    /// Find the table's current metadata version and read it and its
    /// manifest list. No manifest is read until something asks for a
    /// partition's files, and no footer until something needs a file's row
    /// groups.
    fn load_table(
        &self,
        directory: &ObjectPath,
        name: &SchemaQualifiedTableName,
        id: Uuid,
    ) -> crate::Result<Arc<dyn Table>> {
        let location =
            TableLocation::in_datastore_store(name, self.store.clone(), directory.clone())?;
        let store = Arc::new(DirectoryMetadataStore::new(location.clone()));
        let metadata = store.read_latest()?;
        let table = iceberg_tables::Table::at(
            &self.dispatcher,
            store,
            location,
            name,
            self.locate_cache_slot(id),
            metadata,
            None,
        )?;
        Ok(Arc::new(IcebergTable::new(table)))
    }

    /// The parts of manifests and the footers the table metadata cache
    /// holds for the table leave it, whichever of the table's versions
    /// stored them: nothing else lets go of them before the cache's budget
    /// does.
    fn forget_cached_table(&self, id: Uuid) {
        self.table_metadata_cache.remove_table(id);
    }
}

/// The entry a new table adopts `file` under: its statistics (from the entry,
/// else derived from the footers) and, for a partitioned table, the constant
/// partition tuple its statistics prove.
fn adopted_entry(file: &TableFile, partition_by: &[String]) -> Result<AddedDataFile> {
    let stats = file
        .entry
        .stats
        .clone()
        .unwrap_or_else(|| Arc::new(parquet_engine::aggregate_file_stats(&file.row_groups)));
    let partition = if partition_by.is_empty() {
        None
    } else {
        Some(stats.find_constant_partition(partition_by).ok_or_else(|| {
            Error::PartitionNotConstant {
                file: file.entry.file.path.to_string(),
            }
        })?)
    };
    Ok(AddedDataFile {
        file: file.entry.file.clone(),
        partition,
        stats: Some(stats),
        // Nobody here ordered the file's rows, so its entry names no order.
        sort_order_id: None,
    })
}

/// One Iceberg table at one metadata version, as the format seam sees it.
struct IcebergTable {
    table: Arc<iceberg_tables::Table>,
}

impl IcebergTable {
    /// The table at the version `table` is at.
    fn new(table: iceberg_tables::Table) -> Self {
        Self {
            table: Arc::new(table),
        }
    }

    /// The entry a commit records for `file`, which a writer just uploaded:
    /// its sort order is the table's when the writer reports the rows in
    /// that order, and the unsorted one otherwise.
    fn build_uncommitted_entry(&self, file: &TableFile) -> AddedDataFile {
        AddedDataFile {
            file: file.entry.file.clone(),
            partition: file.entry.partition.clone(),
            stats: Some(file.entry.stats.clone().unwrap_or_else(|| {
                Arc::new(parquet_engine::aggregate_file_stats(&file.row_groups))
            })),
            sort_order_id: Some(
                self.table
                    .find_sort_order_id_of_rows_sorted_by(&file.entry.sorted_by),
            ),
        }
    }
}

/// The record the Iceberg crate keeps of a file, told as the compacter
/// reads one: each method hands on what the record's own of the same name
/// tells.
impl CompactionFile for CompactionInput {
    fn file(&self) -> &FileRef {
        CompactionInput::file(self)
    }

    fn row_count(&self) -> Option<u64> {
        Some(CompactionInput::row_count(self))
    }

    fn commit_sequence(&self) -> u64 {
        CompactionInput::commit_sequence(self)
    }

    fn count_sort_columns(&self) -> usize {
        CompactionInput::count_sort_columns(self)
    }

    fn read_sort_bound(&self, position: usize, side: BoundSide) -> SortValue<'_> {
        CompactionInput::read_sort_bound(self, position, side)
    }

    /// The file with its row count and its bounds on the sort columns; its
    /// partition tuple and the order of its rows are not kept.
    fn build_entry(&self) -> FileEntry {
        let mut entry = FileEntry::new(CompactionInput::file(self).clone());
        entry.stats = Some(Arc::new(self.build_sort_key_stats()));
        entry
    }
}

/// One partition of an Iceberg table: the files written under one
/// partition spec with one tuple, as the Iceberg crate holds it, shared
/// with the parts of the manifests that list its files. Told from another
/// and ordered against it by the spec's id, then the tuple's values.
struct IcebergPartition(Arc<Partition>);

impl TablePartition for IcebergPartition {
    fn compare(&self, other: &dyn TablePartition) -> Ordering {
        let other: &Self = downcast_partition(other);
        self.0.cmp(&other.0)
    }

    fn hash_into(&self, mut hasher: &mut dyn Hasher) {
        self.0.hash(&mut hasher);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Whether `path`, as an Iceberg table names a file, lies under the table's
/// own directory: a relative path that never steps out of it. A file kept
/// elsewhere in the store is named by its absolute key.
fn is_under_table_directory(path: &ObjectPath) -> bool {
    !path.is_absolute()
        && path
            .as_str()
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

#[async_trait::async_trait]
impl Table for IcebergTable {
    /// The number of the metadata file this version was loaded from.
    fn version(&self) -> u64 {
        metadata_location_version(self.table.metadata_location())
            .expect("a directory table is loaded from a numbered metadata file")
    }

    fn columns(&self) -> &[Column] {
        self.table.columns()
    }

    /// Planned from the default partition spec: a column's identity field
    /// named after it is a key the rows carry, every other field a key
    /// computed from a row by the field's transform.
    fn plan_partition_keys(&self) -> crate::Result<PartitionKeys> {
        Ok(self.table.plan_partition_keys()?)
    }

    fn partition_layout(&self) -> PartitionLayout {
        PartitionLayout::IcebergSpec(self.table.metadata().default_partition_spec_id())
    }

    fn sort_by(&self) -> &[String] {
        self.table.sort_by()
    }

    /// Each data manifest of the version, named by its path.
    fn list_manifest_ids(&self) -> Vec<ManifestId> {
        let manifest_paths = self.table.list_data_manifest_paths();
        manifest_paths.into_iter().map(ManifestId::new).collect()
    }

    /// Read through the parts of the manifests the table metadata cache
    /// holds: a manifest is read and parsed only for what the cache does
    /// not hold of it.
    ///
    /// The partitions of the table's default partition spec, and no other:
    /// a rewrite's output is written under that spec with the partition
    /// values of its inputs, which only the files of that spec have. The
    /// partitions of another spec are left out, and logged once for the
    /// spec.
    fn load_manifest_files(
        &self,
        manifest_ids: &[ManifestId],
    ) -> crate::Result<Vec<Vec<PartitionFiles>>> {
        let manifest_paths: Vec<Arc<str>> = manifest_ids
            .iter()
            .map(|manifest_id| Arc::clone(manifest_id.name()))
            .collect();
        let manifests = self.table.load_manifest_files(&manifest_paths)?;
        let default_spec_id = self.table.metadata().default_partition_spec_id();
        let mut left_out_per_spec: BTreeMap<i32, usize> = BTreeMap::new();
        let manifests = manifests
            .into_iter()
            .map(|partitions| {
                let partitions = partitions.into_iter().filter(|listed| {
                    let spec_id = listed.partition.spec_id();
                    if spec_id != default_spec_id {
                        *left_out_per_spec.entry(spec_id).or_default() += 1;
                    }
                    spec_id == default_spec_id
                });
                partitions
                    .map(|listed| {
                        // Room of its own: a list collected in the room of
                        // the records it is made from would keep all of it.
                        let mut files: Vec<Arc<dyn CompactionFile>> =
                            Vec::with_capacity(listed.files.len());
                        let records = listed.files.into_iter();
                        files.extend(records.map(|file| Arc::new(file) as Arc<dyn CompactionFile>));
                        PartitionFiles {
                            partition: PartitionHandle::new(Arc::new(IcebergPartition(
                                listed.partition,
                            ))),
                            files,
                        }
                    })
                    .collect()
            })
            .collect();
        for (spec_id, partition_count) in left_out_per_spec {
            warn!(
                table = %self.table.name(),
                partition_spec_id = spec_id,
                default_partition_spec_id = default_spec_id,
                partitions = partition_count,
                "the partitions written under a partition spec other than the table's default are not compacted"
            );
        }
        Ok(manifests)
    }

    /// Found among the partition's files as the parts of its manifests
    /// list them, with no statistics.
    fn find_file_entries(
        &self,
        partition: &PartitionHandle,
        paths: &[ObjectPath],
    ) -> crate::Result<Vec<Option<FileEntry>>> {
        let IcebergPartition(partition) = partition.read_as();
        Ok(self.table.find_file_entries(partition, paths)?)
    }

    /// Read through the parts of the table's manifests a few partitions at
    /// a time, each file named by its path under the table.
    fn describe(
        &self,
        name: SchemaQualifiedTableName,
        id: String,
    ) -> crate::Result<DatastoreTableMetadata> {
        let name_file = |path: &ObjectPath| Ok(path.as_str().to_string());
        Ok(self.table.describe(name, id, &name_file)?)
    }

    /// Summed from the manifest list's entries, deleted rows included.
    fn count_stored_rows(&self) -> crate::Result<u64> {
        Ok(self.table.count_stored_rows()?)
    }

    /// Counted from the manifests: the data files' rows less those their
    /// deletion vectors delete.
    fn count_live_rows(&self) -> Option<u64> {
        let rows = self.table.count_live_rows()?;
        u64::try_from(rows).ok()
    }

    /// Summed from the manifest list's entries, which count their
    /// manifests' files unless a writer of format version 1 left the
    /// counts out.
    fn count_files(&self) -> Option<u64> {
        self.table.count_data_files()
    }

    /// The field id the table's schema gives each declared column, in column
    /// order: what the files it writes stamp on their columns.
    fn field_ids(&self) -> Option<Vec<i32>> {
        Some(self.table.field_ids())
    }

    /// The row groups the table metadata cache holds for each file, shared
    /// with it and with no row deleted; a footer is read only when the
    /// cache does not hold it, and is then kept there.
    fn row_groups(&self, files: &[FileRef]) -> crate::Result<Vec<Vec<Arc<RowGroupMetadata>>>> {
        Ok(self
            .table
            .load_footers(files)?
            .into_iter()
            .map(|footer| footer.row_groups)
            .collect())
    }

    /// Every column but those the table's current schema requires.
    fn declared_nullability(&self) -> Vec<bool> {
        self.table.declared_nullability()
    }

    /// Nullability is answered for the files the filters keep, from their
    /// manifest entries.
    fn select_scan(&self, filters: &[Expression]) -> crate::Result<ScanSelection> {
        Ok(self.table.select_scan(filters)?)
    }

    /// One short listing from the version held; of a newer version, its
    /// metadata file and its manifest list are read.
    async fn refresh(self: Arc<Self>) -> crate::Result<Option<Arc<dyn Table>>> {
        let Some(next) = self.table.refresh().await? else {
            return Ok(None);
        };
        Ok(Some(Arc::new(Self::new(next))))
    }

    /// The manifests the commit wrote are new to whoever keeps the table's
    /// files, who loads them through their parts.
    async fn commit(
        &self,
        removed: &[RemovedFile<'_>],
        added: &[TableFile],
        _data_change: bool,
    ) -> crate::Result<CommitOutcome> {
        // An Iceberg snapshot says what a commit did by its shape: an append
        // when it removes nothing, else a replace, which changes no row.
        let added_entries: Vec<AddedDataFile> = added
            .iter()
            .map(|file| self.build_uncommitted_entry(file))
            .collect();
        let removed = removed
            .iter()
            .map(|file| {
                let IcebergPartition(partition) = file.partition.read_as();
                iceberg_tables::commit::RemovedFile {
                    partition: Arc::clone(partition),
                    path: file.path.clone(),
                }
            })
            .collect();
        let committed = self.table.commit(removed, added_entries).await;
        let next = match committed {
            Ok(Some(next)) => next,
            Ok(None) => return Ok(CommitOutcome::OutOfDate),
            Err(iceberg_tables::Error::RemovedFileNotLive { file, .. }) => {
                return Ok(CommitOutcome::MissingFile(ObjectPath::new(file)));
            }
            Err(error) => return Err(error.into()),
        };
        Ok(CommitOutcome::Committed(Arc::new(Self::new(next))))
    }

    async fn delete_rows(
        &self,
        conditions: &Arc<[Expression]>,
        planned_field_ids: Option<&[i32]>,
    ) -> crate::Result<DeleteOutcome> {
        let planned_field_ids =
            planned_field_ids.expect("every version of an Iceberg table has field ids");
        let outcome = self.table.delete_rows(conditions, planned_field_ids);
        Ok(match outcome.await? {
            IcebergDeleteOutcome::NothingToDelete => DeleteOutcome::NothingToDelete,
            IcebergDeleteOutcome::Committed {
                table,
                deleted_rows,
            } => DeleteOutcome::Committed {
                table: table
                    .map(|table| Arc::new(Self { table }) as Arc<dyn Table>)
                    .map_err(crate::Error::from),
                deleted_rows,
            },
            IcebergDeleteOutcome::OutOfDate => DeleteOutcome::OutOfDate,
        })
    }

    /// The table's own retention property, or the default.
    fn deleted_file_retention(&self) -> crate::Result<Duration> {
        Ok(self.table.snapshot_retention()?)
    }

    /// Expire every snapshot that has outlived the retention window, as one
    /// metadata-only commit, and hand back the version that wrote with what
    /// it dropped. A version nothing
    /// has expired in is left with nothing read. A lost race reloads and
    /// looks again: whatever the winner expired is the winner's to delete,
    /// and only what this commit itself dropped is handed back. A commit
    /// that fails, or whose outcome is unknown, hands back nothing, so
    /// nothing is deleted for it. A table whose history is not linear (it
    /// has a branch or a tag besides `main`, or a snapshot that is not an
    /// ancestor of the current one) is refused before anything is
    /// committed.
    async fn expire_snapshots(&self, now_ms: u64) -> crate::Result<Option<SnapshotExpiry>> {
        let now_ms = i64::try_from(now_ms).unwrap_or(i64::MAX);
        let mut table = Arc::clone(&self.table);
        for _ in 0..COMMIT_RETRIES {
            match table.expire_snapshots(now_ms).await? {
                ExpiryOutcome::NothingExpired => return Ok(None),
                ExpiryOutcome::Expired(expiry) => {
                    return Ok(Some(SnapshotExpiry {
                        table: Arc::new(Self::new(expiry.table)),
                        expired: expiry.expired,
                    }));
                }
                ExpiryOutcome::OutOfDate => {}
            }
            let Some(next) = table.refresh().await? else {
                return Ok(None);
            };
            table = Arc::new(next);
        }
        Ok(None)
    }

    /// Delete, through `storage`, what `expired`, the expiry that committed
    /// this version, left to delete: the files its snapshots retired, the
    /// manifests and manifest lists only they name, and the statistics
    /// files it dropped
    /// ([`collect_expired_objects`](iceberg_tables::Table::collect_expired_objects)).
    /// They are found from the dropped snapshots and the oldest snapshot
    /// kept, the table's history being linear. An object
    /// outside the table's own directory (a file the table adopted where it
    /// lay) is not the table's to delete and is left. Nothing here fails the maintenance step:
    /// what is not deleted stays in the table's directory, named by no
    /// metadata.
    fn delete_snapshot_objects(&self, storage: &TableStorage, expired: &ExpiredSnapshots) {
        let objects = match self.table.collect_expired_objects(expired) {
            Ok(objects) => objects,
            Err(error) => {
                warn!(
                    table = %self.table.name(),
                    error = %error,
                    "finding the objects of an expiry failed; they are left in place"
                );
                return;
            }
        };
        let own_objects: Vec<ObjectPath> = objects
            .into_iter()
            .filter(is_under_table_directory)
            .collect();
        // A footer the cache holds keeps its file open, and a deleted file
        // that is open keeps its blocks. The parts the cache holds of a
        // manifest go with the manifest: no version reads it again.
        let forgotten = self.table.forget_footers(&own_objects);
        let forgotten = forgotten.and_then(|()| self.table.forget_manifests(&own_objects));
        if let Err(error) = forgotten {
            warn!(
                table = %self.table.name(),
                error = %error,
                "dropping what the cache holds of an expiry's objects failed; they are left in place"
            );
            return;
        }
        let mut deleted = 0u64;
        for path in &own_objects {
            match storage.delete_data_file(path) {
                Ok(()) => deleted += 1,
                Err(error) => {
                    warn!(table = %self.table.name(), object = %path, error = %error, "deleting an expired object failed; it is left in place");
                }
            }
        }
        info!(
            table = %self.table.name(),
            snapshots = expired.snapshot_count(),
            objects = deleted,
            "expired snapshots and deleted what they left unused"
        );
    }

    /// Delete the previous metadata files whose successor has aged past
    /// the retention window as of `now_ms`, found by following the metadata
    /// logs back from this version's, with nothing committed
    /// ([`collect_expired_metadata_files`](iceberg_tables::Table::collect_expired_metadata_files)).
    /// They are deleted oldest first and the round stops at the first one
    /// that fails, so the files left in place stay one unbroken run up to
    /// the current one, which the next round finds the oldest of. The
    /// version hint may name a metadata file deleted here: a store lists on
    /// from the name to the versions after it.
    ///
    /// Nothing else is deleted: an Iceberg table retires a file by
    /// committing a snapshot without it, and what a snapshot retired is
    /// deleted once every snapshot before it has expired
    /// ([`delete_snapshot_objects`](Self::delete_snapshot_objects)).
    fn delete_expired_objects(
        &self,
        _name: &SchemaQualifiedTableName,
        storage: &TableStorage,
        now_ms: u64,
    ) -> crate::Result<()> {
        let now_ms = i64::try_from(now_ms).unwrap_or(i64::MAX);
        let expired_metadata_files = self.table.collect_expired_metadata_files(now_ms)?;
        let own_metadata_files = expired_metadata_files
            .iter()
            .filter(|path| is_under_table_directory(path));
        let mut deleted = 0u64;
        for path in own_metadata_files {
            storage.delete_data_file(path)?;
            deleted += 1;
        }
        if deleted > 0 {
            info!(
                table = %self.table.name(),
                metadata_files = deleted,
                "deleted the previous metadata files past the retention window"
            );
        }
        Ok(())
    }
}
