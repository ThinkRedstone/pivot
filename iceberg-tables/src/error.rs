//! What can go wrong reading, writing or sweeping an Iceberg table's
//! metadata and data files.

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An error from the spec crate while building, writing or decoding
    /// metadata.
    #[error("Iceberg metadata: {0}")]
    Spec(#[source] Box<iceberg::Error>),
    /// An error from a catalog service while loading a table or publishing
    /// a version of it.
    #[error("Iceberg catalog: {0}")]
    Catalog(#[source] Box<iceberg::Error>),
    #[error("Iceberg refresh task failed: {0}")]
    RefreshTask(#[source] tokio::task::JoinError),
    #[error("metadata json: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Store(#[from] object_storage::StoreError),
    /// A read of metadata objects over the worker pool failed.
    #[error(transparent)]
    Load(#[from] dispatch::DataFlowError),
    #[error("column `{column}` has Pivot type `{pivot_type}`, which Iceberg cannot store")]
    UnsupportedPivotType { column: String, pivot_type: String },
    #[error(
        "table `{table}` column `{column}` has Iceberg type `{iceberg_type}`, which Pivot cannot represent"
    )]
    UnsupportedColumnType {
        table: String,
        column: String,
        iceberg_type: String,
    },
    #[error(
        "table `{table}` column `{column}` has initial default {default}; a column absent from a file is only read as NULL, so the table is not served"
    )]
    UnsupportedColumnDefault {
        table: String,
        column: String,
        default: String,
    },
    #[error("table `{table}` is format version {version}; only versions 2 and 3 are written")]
    UnsupportedFormatVersion { table: String, version: u8 },
    #[error(
        "table `{table}` partition field `{field}` has no source among the table's columns, so its files cannot be partitioned"
    )]
    UnsupportedPartitionSource { table: String, field: String },
    #[error(
        "table `{table}` partition field `{field}` is named like a column, so its key could not be told from the column's values"
    )]
    PartitionFieldNamedLikeColumn { table: String, field: String },
    #[error(
        "table `{table}` partition field `{field}` applies `{transform}`, which cannot be computed for its source column: {message}"
    )]
    UnsupportedPartitionTransform {
        table: String,
        field: String,
        transform: String,
        message: String,
    },
    #[error("SORTED BY column `{column}` is not a declared column of the table")]
    UnknownSortColumn { column: String },
    #[error("PARTITIONED BY term `{term}` cannot partition the table: {message}")]
    InvalidPartitionTerm { term: String, message: String },
    #[error(
        "table `{table}` carries delete files in its current snapshot (manifest `{manifest}`); the files of a table that carries them are not replaced"
    )]
    DeleteFiles { table: String, manifest: String },
    #[error("table `{table}` data file `{file}` is {format}; only Parquet data files are read")]
    NonParquetFile {
        table: String,
        file: String,
        format: String,
    },
    #[error("table property `{property}` is malformed: {message}")]
    MalformedProperty { property: String, message: String },
    #[error("version hint `{content}` is not a padded metadata version")]
    MalformedVersionHint { content: String },
    #[error("metadata location `{location}` is not a numbered metadata file of a directory table")]
    UnnumberedMetadataLocation { location: String },
    #[error("table `{table}` metadata version {version} is not in the store")]
    MetadataVersionMissing { table: String, version: u64 },
    /// `table` is the table as what keeps its versions names it: its URI
    /// for a directory table, its identifier for a catalog's.
    #[error("table `{table}` has no metadata file")]
    TableMetadataMissing { table: String },
    /// The latest metadata under the table's name carries another table
    /// UUID than the version held: it is of another table, with files of
    /// its own, so no version of it derives from the one held.
    #[error(
        "table `{table}` was dropped and created again under the same name; what was read or written through the version held belongs to the previous table"
    )]
    TableRecreated { table: String },
    #[error("table `{table}` at `{location}` already has a first metadata version")]
    TableAlreadyInitialized { table: String, location: String },
    #[error("table `{table}` object `{path}` is not in the store")]
    MissingObject { table: String, path: String },
    #[error("table `{table}` metadata object `{path}` does not parse: {source}")]
    MalformedMetadataObject {
        table: String,
        path: String,
        #[source]
        source: Box<iceberg::Error>,
    },
    #[error("file location `{path}` names no supported store: {message}")]
    UnsupportedLocation { path: String, message: String },
    #[error(
        "table `{table}` file `{file}` is outside `{root}`, where the table's metadata lives; a table's files must all live in one bucket"
    )]
    FileOutsideTableStore {
        table: String,
        file: String,
        root: String,
    },
    #[error("file `{file}` has no statistics, which a manifest entry requires")]
    MissingFileStats { file: String },
    #[error(
        "file `{file}` cannot be adopted into a partitioned table: its partition columns are not constant across the file"
    )]
    PartitionNotConstant { file: String },
    #[error("file `{file}` cannot be recorded in a manifest: {message}")]
    InvalidDataFile { file: String, message: String },
    #[error(
        "file `{file}` of table `{table}` is recorded in a partition with a value that is not a primitive"
    )]
    NonPrimitivePartitionValue { table: String, file: String },
    #[error(
        "table `{table}` was asked for the files of the manifest `{path}`, which the version asked does not list"
    )]
    UnlistedManifest { table: String, path: String },
    #[error(
        "table `{table}` has no live file at `{file}` in the partition a commit was to remove it from"
    )]
    RemovedFileNotLive { table: String, file: String },
    #[error(
        "table `{table}` file `{file}` was written under partition spec {spec_id}, not the table's default spec {default_spec_id}; a file of another partition spec is not replaced, since what replaces it is written under the default one"
    )]
    ReplacedFileOfAnotherPartitionSpec {
        table: String,
        file: String,
        spec_id: i32,
        default_spec_id: i32,
    },
    #[error(
        "table `{table}` has a manifest whose manifest-list entry counts no rows, so its rows are not counted"
    )]
    UncountedRows { table: String },
    #[error("a commit write failed {attempts} times; last: {source}")]
    CommitRetriesExhausted {
        attempts: usize,
        #[source]
        source: object_storage::StoreError,
    },
    /// The commit was not applied: the version it was to publish is taken,
    /// so nothing of it is in the table.
    #[error("another writer published the table's next version first")]
    NextVersionAlreadyPublished,
    #[error("the commit lost the race {attempts} times; another writer keeps committing first")]
    CommitRacesExhausted { attempts: usize },
    #[error(
        "DELETE can only remove whole files for now: the condition may match only some of the rows in `{file}`{} of table `{table}`. A condition that covers whole partitions always works, as `ts < CURRENT_DATE - INTERVAL '30 days'` in a table partitioned by day",
        name_other_files(*.other_count)
    )]
    PartlyMatchingFiles {
        table: String,
        /// The first file the condition may split, and how many more there
        /// are.
        file: String,
        other_count: usize,
    },
    #[error(
        "table `{table}` carries delete files in its current snapshot (manifest `{manifest}`); DELETE does not support such a table yet"
    )]
    DeleteFromTableWithDeleteFiles { table: String, manifest: String },
    #[error(
        "column `{column}` of table `{table}` is not the one the DELETE was planned with; another writer changed the table's schema, so run the statement again"
    )]
    ConditionColumnChanged { table: String, column: String },
    /// The write that makes a version current neither succeeded nor failed
    /// cleanly, so the version may be the table's current one.
    #[error(
        "the commit's outcome is unknown, it may have succeeded: {source}; the files it wrote are kept"
    )]
    CommitOutcomeUnknown {
        #[source]
        source: Box<Error>,
    },
    /// The version was committed and is the table's current one, but the
    /// table could not be loaded at it.
    #[error(
        "the commit to table `{table}` succeeded, but its new version could not be loaded: {source}"
    )]
    CommittedTableUnloaded {
        table: String,
        #[source]
        source: Box<Error>,
    },
    /// The table's history is not linear, the current snapshot and its
    /// ancestors with `main` the only reference, which expiring its
    /// snapshots and deleting what they retired both take it to be.
    /// `reason` says what makes it not linear.
    #[error(
        "table `{table}` is neither expired nor cleaned: {reason}; expiry takes a table's history to be linear, the current snapshot and its ancestors, and branches and tags are not supported yet (https://github.com/pivotlake/pivot/issues/101)"
    )]
    NonLinearHistory { table: String, reason: String },
    /// A manifest that an expiry was about to delete, one of the snapshots
    /// it dropped, is still listed by the table's current snapshot: some
    /// snapshot listed again a manifest that an earlier one had stopped
    /// listing.
    #[error(
        "table `{table}` manifest `{manifest}` is listed by the current snapshot, and not by the oldest snapshot an expiry kept, which would delete it with the snapshots it dropped; nothing of the expiry is deleted"
    )]
    ExpiredManifestStillListed { table: String, manifest: String },
    #[error("table `{table}` is encrypted; encrypted tables are not read")]
    EncryptedTable { table: String },
    #[error("table `{table}` partition spec {spec_id} gives its values no type: {message}")]
    UntypedPartitionSpec {
        table: String,
        spec_id: i32,
        message: String,
    },
    #[error("table `{table}` partition metadata is invalid: {source}")]
    InvalidPartitionMetadata {
        table: String,
        #[source]
        source: Box<iceberg::Error>,
    },
    #[error(
        "delete file `{file}` is neither a deletion vector nor a Parquet position-delete file; no other delete file is applied, so the table is not read"
    )]
    DeleteFile { file: String },
    #[error("the position-delete file `{file}` is invalid: {message}")]
    PositionDeleteFile { file: String, message: String },
    #[error("the deletion vector for `{file}` is invalid: {message}")]
    DeletionVector { file: String, message: String },
}

impl Error {
    /// Whether the commit this error ended may have succeeded: its outcome is
    /// unknown, or it succeeded and only loading its version failed. The table
    /// may then reference every object the commit wrote, data files
    /// included, so none of them may be deleted.
    pub fn may_have_committed(&self) -> bool {
        matches!(
            self,
            Self::CommitOutcomeUnknown { .. } | Self::CommittedTableUnloaded { .. }
        )
    }

    pub fn spec(error: iceberg::Error) -> Self {
        Self::Spec(Box::new(error))
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// The end of a list of files that names the first: the `count` others.
fn name_other_files(count: usize) -> String {
    match count {
        0 => String::new(),
        1 => " and 1 other file".to_string(),
        _ => format!(" and {count} other files"),
    }
}
