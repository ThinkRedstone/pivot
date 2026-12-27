//! The snapshot's delete files, matched to the data files a scan reads from
//! the entries of the delete manifests alone: no delete file is read here,
//! the scan reads a data file's deletes when it reaches the file. Deletion
//! vectors and Parquet position-delete files are applied; any other delete
//! file fails the scan that reads its manifest.
//!
//! - A delete file deletes from data files of its own partition only, so a
//!   delete manifest is held as a part for each partition
//!   ([`CachedPartitionDeletes`]).
//! - A data file with a deletion vector has no position-delete file applied:
//!   the writer of the vector merged their positions into it.
//! - A deletion vector is matched by the URI the scan reads its data file
//!   at, a position-delete file by the URI the data file's own manifest
//!   entry records, which its rows and path bounds are compared with as
//!   they are stored.
//! - A position-delete file that may name several data files is read once
//!   for each of them the scan reads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, Int64Array, RecordBatch, StringViewArray};
use dispatch::io::FileRange;
use iceberg::spec::{
    DataContentType, DataFileFormat, Datum, FormatVersion, ManifestFile, PrimitiveLiteral,
};
use object_storage::FileSlice;
use parquet_engine::{
    CheckDeletedPositions, CollectDeletedPositions, DataFileDeletes, DeleteError, DeleteFile,
    DeletedPositionsBlob, TableColumns, measure_allocation, measure_shared_allocation,
};
use planner::catalog::Column;
use planner::types::Type;

use crate::files::deletion_vector::check_deletion_vector;
use crate::files::manifest_parts::{PartitionEntries, read_sequence_number};
use crate::files::partition::Partition;
use crate::metadata::layout::TableLocation;
use crate::{Error, Result};

/// The field ids the spec reserves for a position-delete file's columns: the
/// path of the data file a row deletes from, and the row's position in it.
/// The spec takes its reserved ids from the top of the range of an `i32`.
const FILE_PATH_FIELD_ID: i32 = i32::MAX - 101;
const POSITION_FIELD_ID: i32 = i32::MAX - 102;

/// A data file a scan selected, with what its deletes are matched by.
pub(crate) struct SelectedDataFile {
    /// The file, located for reading.
    pub(crate) located: object_storage::DataFile,
    /// The URI the file's manifest entry records, where it spells the
    /// table's root another way than the URI the scan reads the file at.
    pub(crate) recorded_file_uri: Option<String>,
    /// The data sequence number, which decides the position-delete files
    /// that apply to the file.
    pub(crate) sequence_number: u64,
}

impl SelectedDataFile {
    /// The URI the scan reads the file at, under the table's spelling of
    /// the root: what a deletion vector is matched by.
    pub(crate) fn scan_uri(&self) -> &str {
        self.located.file.path.as_str()
    }

    /// The URI the file's manifest entry records: what the rows and the
    /// path bounds of a position-delete file name it by.
    pub(crate) fn file_uri(&self) -> &str {
        match &self.recorded_file_uri {
            Some(recorded_file_uri) => recorded_file_uri,
            None => self.scan_uri(),
        }
    }
}

/// What a delete manifest entry records of a deletion vector: the data file
/// it deletes from, where its blob lies in its Puffin file, and how many
/// rows it deletes.
#[derive(Debug)]
pub(crate) struct DeletionVector {
    /// The URI a scan reads the data file at: the entry's name for it under
    /// the table's spelling of the root, however the vector's writer spelled
    /// the root (`s3://` or `s3a://`).
    data_file: String,
    puffin_path: String,
    puffin_size: u64,
    offset: u64,
    length: u64,
    /// The spec's "cardinality", which the entry records as `record_count`.
    deleted_row_count: u64,
}

/// A Parquet position-delete file, which lists (data file URI, position)
/// rows, as a scan reads it.
#[derive(Debug)]
pub(crate) struct PositionDeleteFile {
    path: String,
    size: u64,
    /// The file applies to data files of this sequence number or older.
    sequence_number: u64,
}

/// A position-delete file whose every row names `data_file`, by the URI
/// the data file's own manifest entry records.
#[derive(Debug)]
pub(crate) struct DeletesOfOneDataFile {
    data_file: String,
    delete_file: PositionDeleteFile,
}

/// A position-delete file that may name several data files: any whose URI
/// lies within `path_bounds`, the bounds of its file-path column, when its
/// entry records them.
#[derive(Debug)]
pub(crate) struct SharedDeletes {
    delete_file: PositionDeleteFile,
    path_bounds: Option<(String, String)>,
}

impl SharedDeletes {
    /// Whether a row of the file may name the data file at `uri`.
    fn may_name(&self, uri: &str) -> bool {
        let path_bounds = self.path_bounds.as_ref();
        path_bounds.is_none_or(|(lower, upper)| lower.as_str() <= uri && uri <= upper.as_str())
    }
}

/// A position-delete file, by what its manifest entry says of the data
/// files its rows name.
#[derive(Debug)]
pub(crate) enum PositionDeletes {
    OfOneDataFile(DeletesOfOneDataFile),
    Shared(SharedDeletes),
}

/// The live delete files of one partition in one delete manifest. The
/// position-delete files are kept in two vectors only so that a data file's
/// are found without a pass over them all: nothing outside tells them apart.
#[derive(Debug)]
pub(crate) struct CachedPartitionDeletes {
    /// In the order of their data files' URIs: one vector to a data file.
    deletion_vectors: Vec<DeletionVector>,
    /// In the order of the URIs they name their data files by.
    of_one_data_file: Vec<DeletesOfOneDataFile>,
    /// In the manifest's order.
    shared: Vec<SharedDeletes>,
    heap_bytes: u64,
}

impl CachedPartitionDeletes {
    /// The part of `deletion_vectors` and `position_deletes`, each in the
    /// manifest's order. Two deletion vectors of one data file are refused.
    pub(crate) fn new(
        mut deletion_vectors: Vec<DeletionVector>,
        position_deletes: Vec<PositionDeletes>,
    ) -> Result<Self> {
        deletion_vectors.sort_unstable_by(|left, right| left.data_file.cmp(&right.data_file));
        let mut neighbours = deletion_vectors.windows(2);
        if let Some(repeated) = neighbours.find(|pair| pair[0].data_file == pair[1].data_file) {
            return Err(report_second_deletion_vector(&repeated[0].data_file));
        }
        let (mut of_one_data_file, mut shared) = (Vec::new(), Vec::new());
        for deletes in position_deletes {
            match deletes {
                PositionDeletes::OfOneDataFile(deletes) => of_one_data_file.push(deletes),
                PositionDeletes::Shared(deletes) => shared.push(deletes),
            }
        }
        of_one_data_file.sort_by(|left, right| left.data_file.cmp(&right.data_file));
        let heap_bytes = measure_shared_allocation(size_of::<Self>())
            + measure_allocation(size_of_val(deletion_vectors.as_slice()))
            + measure_allocation(size_of_val(of_one_data_file.as_slice()))
            + measure_allocation(size_of_val(shared.as_slice()))
            + deletion_vectors
                .iter()
                .map(|deletion_vector| {
                    measure_allocation(deletion_vector.data_file.len())
                        + measure_allocation(deletion_vector.puffin_path.len())
                })
                .sum::<usize>()
            + of_one_data_file
                .iter()
                .map(|deletes| {
                    measure_allocation(deletes.data_file.len())
                        + measure_allocation(deletes.delete_file.path.len())
                })
                .sum::<usize>()
            + shared
                .iter()
                .map(|deletes| {
                    let bounds = deletes.path_bounds.iter();
                    measure_allocation(deletes.delete_file.path.len())
                        + bounds
                            .map(|(lower, upper)| {
                                measure_allocation(lower.len()) + measure_allocation(upper.len())
                            })
                            .sum::<usize>()
                })
                .sum::<usize>();
        Ok(Self {
            deletion_vectors,
            of_one_data_file,
            shared,
            heap_bytes: heap_bytes as u64,
        })
    }

    /// The deletion vector of the data file a scan reads at `scan_uri`.
    fn find_deletion_vector(&self, scan_uri: &str) -> Option<&DeletionVector> {
        let deletion_vectors = &self.deletion_vectors;
        let position = deletion_vectors
            .binary_search_by(|deletion_vector| deletion_vector.data_file.as_str().cmp(scan_uri))
            .ok()?;
        Some(&deletion_vectors[position])
    }

    /// The position-delete files whose every row names the data file at
    /// `file_uri`.
    fn list_deletes_naming_only(&self, file_uri: &str) -> &[DeletesOfOneDataFile] {
        let by_data_file = &self.of_one_data_file;
        let start = by_data_file.partition_point(|deletes| deletes.data_file.as_str() < file_uri);
        let end = by_data_file.partition_point(|deletes| deletes.data_file.as_str() <= file_uri);
        &by_data_file[start..end]
    }

    /// The position-delete files that may delete from `file`: those whose
    /// every row names it, then the shared ones that may name it in the
    /// manifest's order, none of them older than the file.
    fn list_position_delete_files<'p>(
        &'p self,
        file: &'p SelectedDataFile,
    ) -> impl Iterator<Item = &'p PositionDeleteFile> {
        let file_uri = file.file_uri();
        let naming_only = self.list_deletes_naming_only(file_uri).iter();
        let naming_only = naming_only.map(|deletes| &deletes.delete_file);
        let shared = self.shared.iter();
        let shared = shared.filter(move |shared| shared.may_name(file_uri));
        let shared = shared.map(|shared| &shared.delete_file);
        let delete_files = naming_only.chain(shared);
        delete_files.filter(move |delete_file| delete_file.sequence_number >= file.sequence_number)
    }

    /// Whether a position-delete file is among them.
    fn has_position_deletes(&self) -> bool {
        !self.of_one_data_file.is_empty() || !self.shared.is_empty()
    }

    /// An estimate of the memory the part holds, itself included.
    pub(crate) fn estimate_heap_bytes(&self) -> u64 {
        self.heap_bytes
    }
}

/// The error of a data file, read at `data_file`, that two live deletion
/// vectors reference: the format allows one in a snapshot, and with two
/// neither the rows to delete nor their count is known.
fn report_second_deletion_vector(data_file: &str) -> Error {
    Error::DeletionVector {
        file: data_file.to_string(),
        message: "two live deletion vectors reference it".to_string(),
    }
}

/// The part of `entries`, the live entries of one partition in a delete
/// manifest that `listed` names in the manifest list of a table of
/// `format_version` at `location`. An entry that is neither a deletion
/// vector nor a Parquet position-delete file is refused, and so are one that
/// does not record what applying it reads and a second deletion vector of
/// one data file.
pub(crate) fn build_partition_deletes(
    entries: &PartitionEntries,
    listed: &ManifestFile,
    format_version: FormatVersion,
    location: &TableLocation,
) -> Result<CachedPartitionDeletes> {
    let mut deletion_vectors = Vec::new();
    let mut position_deletes = Vec::new();
    for entry in entries.entries() {
        let file = entry.data_file();
        match (file.content_type(), file.file_format()) {
            (DataContentType::PositionDeletes, DataFileFormat::Puffin) => {
                deletion_vectors.push(describe_deletion_vector(file, location)?);
            }
            (DataContentType::PositionDeletes, DataFileFormat::Parquet) => {
                let sequence_number = read_sequence_number(entry, listed, format_version)?;
                position_deletes.push(describe_position_delete_file(file, sequence_number)?);
            }
            _ => {
                return Err(Error::DeleteFile {
                    file: file.file_path().to_string(),
                });
            }
        }
    }
    CachedPartitionDeletes::new(deletion_vectors, position_deletes)
}

/// The live delete files of a table's partitions: what each delete manifest
/// that holds one of a partition lists of them, by partition.
pub(crate) type DeletesByPartition = HashMap<Arc<Partition>, Vec<Arc<CachedPartitionDeletes>>>;

/// What deletes from each of `files`, in order: `None` for a file nothing
/// deletes from. `files` lists a scan's data files partition by partition,
/// as `partitions` counts each one's, and `deletes` holds the delete files
/// of those partitions. Nothing is read: a file's deletes come back as where
/// the scan reads them.
pub(crate) fn locate_data_file_deletes(
    partitions: &[(Arc<Partition>, usize)],
    files: &[SelectedDataFile],
    deletes: &DeletesByPartition,
    location: &TableLocation,
) -> Result<Vec<Option<DataFileDeletes>>> {
    let mut files_left = files;
    let mut data_file_deletes = Vec::with_capacity(files.len());
    for (partition, file_count) in partitions {
        let (files_of_partition, files_after) = files_left.split_at(*file_count);
        files_left = files_after;
        let deletes_of_partition = deletes.get(partition).map_or(&[][..], Vec::as_slice);
        for file in files_of_partition {
            data_file_deletes.push(locate_deletes_of_file(
                file,
                deletes_of_partition,
                location,
            )?);
        }
    }
    Ok(data_file_deletes)
}

/// What deletes from `file`, a data file of a partition whose live delete
/// files are `deletes`, one part to each delete manifest that holds one. A
/// deletion vector is all that deletes from its file, and comes with the
/// count of rows its entry records; position-delete files come with none,
/// in the order of the partition's delete manifests. Two delete manifests
/// that each hold a deletion vector of the file are refused.
fn locate_deletes_of_file(
    file: &SelectedDataFile,
    deletes: &[Arc<CachedPartitionDeletes>],
    location: &TableLocation,
) -> Result<Option<DataFileDeletes>> {
    let mut deletion_vectors = deletes
        .iter()
        .filter_map(|part| part.find_deletion_vector(file.scan_uri()));
    let deletion_vector = deletion_vectors.next();
    if deletion_vectors.next().is_some() {
        return Err(report_second_deletion_vector(file.scan_uri()));
    }
    if let Some(deletion_vector) = deletion_vector {
        let blob = locate_deletion_vector(deletion_vector, location)?;
        return Ok(Some(DataFileDeletes::Blob(blob)));
    }
    let position_delete_files = deletes.iter();
    let position_delete_files =
        position_delete_files.flat_map(|part| part.list_position_delete_files(file));
    let delete_files = position_delete_files
        .map(|position_delete_file| {
            Ok(DeleteFile {
                file: location
                    .locate_file_at_uri(&position_delete_file.path, position_delete_file.size)?,
                columns: build_position_delete_columns(),
                collect: collect_positions_deleted_from(
                    file.file_uri(),
                    &position_delete_file.path,
                ),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if delete_files.is_empty() {
        return Ok(None);
    }
    Ok(Some(DataFileDeletes::DeleteFiles(delete_files)))
}

/// Where the blob of `deletion_vector` is stored, with how its bytes are
/// checked as the positions it deletes and how many rows its entry counts.
fn locate_deletion_vector(
    deletion_vector: &DeletionVector,
    location: &TableLocation,
) -> Result<DeletedPositionsBlob> {
    let end = deletion_vector.offset.checked_add(deletion_vector.length);
    if end.is_none_or(|end| end > deletion_vector.puffin_size) {
        return Err(Error::DeletionVector {
            file: deletion_vector.data_file.clone(),
            message: format!(
                "its blob at offset {} of {} bytes is past the end of `{}`",
                deletion_vector.offset, deletion_vector.length, deletion_vector.puffin_path
            ),
        });
    }
    let data_file = deletion_vector.data_file.clone();
    let check: CheckDeletedPositions = Arc::new(move |blob, row_count| {
        let invalid = |message: String| Error::DeletionVector {
            file: data_file.clone(),
            message,
        };
        Ok(check_deletion_vector(blob, row_count).map_err(invalid)?)
    });
    Ok(DeletedPositionsBlob {
        slice: FileSlice {
            file: location
                .locate_file_at_uri(&deletion_vector.puffin_path, deletion_vector.puffin_size)?,
            range: FileRange::new(
                deletion_vector.offset as usize,
                deletion_vector.length as usize,
            ),
        },
        check,
        deleted_row_count: deletion_vector.deleted_row_count,
    })
}

/// What takes the positions deleted from the data file at `data_file` out of
/// each batch of the position-delete file at `delete_file`. A row naming
/// another data file is passed over.
///
/// A file lists its rows by data file, so the rows naming one data file come
/// in a run, and the rows decoded from one dictionary entry share their
/// string view: the path is compared once per run of equal views, and the
/// run's positions are added together.
fn collect_positions_deleted_from(data_file: &str, delete_file: &str) -> CollectDeletedPositions {
    let (data_file, delete_file) = (data_file.to_string(), delete_file.to_string());
    Arc::new(move |batch, deleted| {
        let invalid = |message: String| {
            Box::new(Error::PositionDeleteFile {
                file: delete_file.clone(),
                message,
            }) as DeleteError
        };
        let (uris, positions) = position_delete_columns(batch, &delete_file)?;
        let views = uris.views();
        let positions = positions.values();
        let mut run_start = 0;
        while run_start < views.len() {
            let view = views[run_start];
            let run_end = views[run_start..]
                .iter()
                .position(|&other| other != view)
                .map_or(views.len(), |run_len| run_start + run_len);
            if uris.value(run_start) == data_file {
                deleted
                    .add_positions(&positions[run_start..run_end])
                    .map_err(|error| invalid(error.to_string()))?;
            }
            run_start = run_end;
        }
        Ok(())
    })
}

/// The file-path and position columns of `batch`, a batch of the
/// position-delete file at `delete_file`, neither with a null.
fn position_delete_columns<'a>(
    batch: &'a RecordBatch,
    delete_file: &str,
) -> Result<(&'a StringViewArray, &'a Int64Array)> {
    let invalid = |message: &str| Error::PositionDeleteFile {
        file: delete_file.to_string(),
        message: message.to_string(),
    };
    let uris = batch
        .column(0)
        .as_string_view_opt()
        .ok_or_else(|| invalid("its file-path column is not a string column"))?;
    let positions = batch
        .column(1)
        .as_primitive_opt::<Int64Type>()
        .ok_or_else(|| invalid("its position column is not a long column"))?;
    if uris.null_count() > 0 || positions.null_count() > 0 {
        return Err(invalid("a row has no file path or no position"));
    }
    Ok((uris, positions))
}

/// The columns a position-delete file is read by, matched by the field ids
/// the spec reserves for them; the deleted row's values, when kept, are not
/// read.
fn build_position_delete_columns() -> TableColumns {
    TableColumns::by_field_id(
        vec![
            Column {
                name: "file_path".to_string(),
                col_type: Type::Utf8,
            },
            Column {
                name: "pos".to_string(),
                col_type: Type::Int64,
            },
        ],
        vec![FILE_PATH_FIELD_ID, POSITION_FIELD_ID],
    )
}

/// Refuse `deletes`, every part of the snapshot's delete manifests, when
/// two of them each hold a deletion vector of one data file.
pub(crate) fn refuse_repeated_deletion_vectors<'d>(
    deletes: impl Iterator<Item = &'d CachedPartitionDeletes>,
) -> Result<()> {
    let mut data_files: HashSet<&str> = HashSet::new();
    for deletion_vector in deletes.flat_map(|deletes| &deletes.deletion_vectors) {
        if !data_files.insert(&deletion_vector.data_file) {
            return Err(report_second_deletion_vector(&deletion_vector.data_file));
        }
    }
    Ok(())
}

/// How many rows the delete files of `deletes` delete in all, from their
/// entries alone: the sum of the deletion vectors' counts. `None` with a
/// position-delete file among them: an entry counts its file's rows, and a
/// position may be in more than one file. `None` too when the counts add up
/// to more than a `u64` holds.
pub(crate) fn count_deleted_rows<'d>(
    deletes: impl Iterator<Item = &'d CachedPartitionDeletes>,
) -> Option<u64> {
    let mut total: u64 = 0;
    for deletes in deletes {
        if deletes.has_position_deletes() {
            return None;
        }
        for deletion_vector in &deletes.deletion_vectors {
            total = total.checked_add(deletion_vector.deleted_row_count)?;
        }
    }
    Some(total)
}

/// Whether `file`, which a manifest entry names, is a deletion vector: the
/// deleted positions of one data file, kept as one blob of a Puffin file
/// that holds the vectors of every data file its commit touched.
pub(crate) fn is_deletion_vector(file: &iceberg::spec::DataFile) -> bool {
    file.content_type() == DataContentType::PositionDeletes
        && file.file_format() == DataFileFormat::Puffin
}

/// What the entry of the deletion vector `file` records of it, for a table
/// at `location`.
fn describe_deletion_vector(
    file: &iceberg::spec::DataFile,
    location: &TableLocation,
) -> Result<DeletionVector> {
    let invalid = |message: &str| Error::DeletionVector {
        file: file.file_path().to_string(),
        message: message.to_string(),
    };
    let data_file = file
        .referenced_data_file()
        .ok_or_else(|| invalid("it names no referenced data file"))?;
    let offset = file
        .content_offset()
        .ok_or_else(|| invalid("it has no content offset"))?;
    let length = file
        .content_size_in_bytes()
        .ok_or_else(|| invalid("it has no content size"))?;
    let (Ok(offset), Ok(length)) = (u64::try_from(offset), u64::try_from(length)) else {
        return Err(invalid("its content offset or size is negative"));
    };
    Ok(DeletionVector {
        data_file: location.normalize_uri_root(&data_file)?,
        puffin_path: file.file_path().to_string(),
        puffin_size: file.file_size_in_bytes(),
        offset,
        length,
        deleted_row_count: file.record_count(),
    })
}

/// The position-delete file `file`, of data sequence number
/// `sequence_number`, by the data files its entry says its rows name. Every
/// row names one data file when the entry records the file, or the same
/// lower and upper bound for the file-path column.
fn describe_position_delete_file(
    file: &iceberg::spec::DataFile,
    sequence_number: i64,
) -> Result<PositionDeletes> {
    let invalid = |message: &str| Error::PositionDeleteFile {
        file: file.file_path().to_string(),
        message: message.to_string(),
    };
    let read_path_bound = |bounds: &HashMap<i32, Datum>| {
        bounds
            .get(&FILE_PATH_FIELD_ID)
            .map(|bound| match bound.literal() {
                PrimitiveLiteral::String(path) => Ok(path.clone()),
                _ => Err(invalid("its file-path bound is not a string")),
            })
            .transpose()
    };
    let path_bounds = match (
        read_path_bound(file.lower_bounds())?,
        read_path_bound(file.upper_bounds())?,
    ) {
        (Some(lower), Some(upper)) => Some((lower, upper)),
        _ => None,
    };
    let delete_file = PositionDeleteFile {
        path: file.file_path().to_string(),
        size: file.file_size_in_bytes(),
        sequence_number: u64::try_from(sequence_number)
            .map_err(|_| invalid("its sequence number is negative"))?,
    };
    let only_data_file = match (file.referenced_data_file(), &path_bounds) {
        (Some(referenced), _) => Some(referenced),
        (None, Some((lower, upper))) if lower == upper => Some(lower.clone()),
        (None, _) => None,
    };
    Ok(match only_data_file {
        Some(data_file) => PositionDeletes::OfOneDataFile(DeletesOfOneDataFile {
            data_file,
            delete_file,
        }),
        None => PositionDeletes::Shared(SharedDeletes {
            delete_file,
            path_bounds,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use iceberg::spec::{
        DataFile, DataFileBuilder, Literal, Manifest, ManifestContentType, ManifestEntry,
        ManifestMetadata, ManifestStatus, NestedField, PartitionSpec, PrimitiveType, Schema,
        Struct, Type,
    };
    use object_storage::{LocalStore, ObjectPath};

    use crate::files::manifest_parts::GroupedManifest;
    use planner::catalog::SchemaQualifiedTableName;

    fn table_location() -> TableLocation {
        TableLocation::in_datastore_store(
            &SchemaQualifiedTableName::new("db", "t"),
            Arc::new(LocalStore::new("/").unwrap()),
            ObjectPath::new("t"),
        )
        .unwrap()
    }

    /// A delete manifest of `files`, each added by it.
    fn build_manifest(files: Vec<DataFile>) -> Manifest {
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![Arc::new(NestedField::optional(
                    1,
                    "id",
                    Type::Primitive(PrimitiveType::Long),
                ))])
                .build()
                .unwrap(),
        );
        Manifest::new(
            ManifestMetadata {
                schema: schema.clone(),
                schema_id: schema.schema_id(),
                partition_spec: PartitionSpec::builder(schema).build().unwrap(),
                format_version: FormatVersion::V3,
                content: ManifestContentType::Deletes,
            },
            files
                .into_iter()
                .map(|file| {
                    ManifestEntry::builder()
                        .status(ManifestStatus::Added)
                        .data_file(file)
                        .build()
                })
                .collect(),
        )
    }

    /// The manifest-list entry of a delete manifest committed at
    /// `sequence_number`.
    fn list_manifest(sequence_number: i64) -> ManifestFile {
        ManifestFile {
            manifest_path: "deletes.avro".to_string(),
            manifest_length: 100,
            partition_spec_id: 0,
            content: ManifestContentType::Deletes,
            sequence_number,
            min_sequence_number: sequence_number,
            added_snapshot_id: 1,
            added_files_count: None,
            existing_files_count: None,
            deleted_files_count: None,
            added_rows_count: None,
            existing_rows_count: None,
            deleted_rows_count: None,
            partitions: None,
            key_metadata: None,
            first_row_id: None,
        }
    }

    /// The delete files of each partition of a delete manifest adding
    /// `files` at `sequence_number`, in the order of the partitions.
    fn build_parts(
        files: Vec<DataFile>,
        sequence_number: i64,
    ) -> Result<Vec<CachedPartitionDeletes>> {
        let listed = list_manifest(sequence_number);
        let grouped = GroupedManifest::group("db.t", build_manifest(files))?;
        let location = table_location();
        let parts = grouped
            .partitions()
            .map(|entries| build_partition_deletes(entries, &listed, FormatVersion::V3, &location));
        parts.collect()
    }

    /// The delete files of the one partition of a delete manifest adding
    /// `files`, each to the partition of the empty tuple, at
    /// `sequence_number`.
    fn group(files: Vec<DataFile>, sequence_number: i64) -> Result<CachedPartitionDeletes> {
        let mut parts = build_parts(files, sequence_number)?;
        Ok(parts.pop().expect("a manifest of one partition"))
    }

    /// A data file of data sequence number `sequence_number` whose manifest
    /// entry records it at `uri`.
    fn select_file_recorded_at(uri: &str, sequence_number: u64) -> SelectedDataFile {
        let location = table_location();
        let located = location.locate_file_at_uri("file:///t/data.parquet", 100);
        SelectedDataFile {
            located: located.unwrap(),
            recorded_file_uri: Some(uri.to_string()),
            sequence_number,
        }
    }

    /// The paths of the position-delete files of `deletes` that may delete
    /// from `file`.
    fn list_applied_paths(
        deletes: &CachedPartitionDeletes,
        file: &SelectedDataFile,
    ) -> Vec<String> {
        let delete_files = deletes.list_position_delete_files(file);
        delete_files
            .map(|delete_file| delete_file.path.clone())
            .collect()
    }

    /// A deletion vector of `deleted_rows` rows of `data_file`, in `puffin`.
    fn deletion_vector(puffin: &str, data_file: &str, deleted_rows: u64) -> DataFileBuilder {
        let mut builder = DataFileBuilder::default();
        builder
            .content(DataContentType::PositionDeletes)
            .file_path(puffin.into())
            .file_format(DataFileFormat::Puffin)
            .file_size_in_bytes(100)
            .record_count(deleted_rows)
            .referenced_data_file(Some(data_file.into()))
            .content_offset(Some(4))
            .content_size_in_bytes(Some(40));
        builder
    }

    /// A Parquet position-delete file of `deleted_rows` rows.
    fn position_delete_file(path: &str, deleted_rows: u64) -> DataFileBuilder {
        let mut builder = DataFileBuilder::default();
        builder
            .content(DataContentType::PositionDeletes)
            .file_path(path.into())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(deleted_rows);
        builder
    }

    #[test]
    fn each_data_file_has_its_deletion_vector_and_the_counts_add_up() {
        let files = vec![
            deletion_vector("dv-1.puffin", "file:///t/a.parquet", 3)
                .build()
                .unwrap(),
            deletion_vector("dv-1.puffin", "file:/t/b.parquet", 4)
                .build()
                .unwrap(),
        ];

        let deletes = group(files, 2).unwrap();
        let vector_of = |data_file: &str| deletes.find_deletion_vector(data_file);

        let total = count_deleted_rows(std::iter::once(&deletes));
        assert_eq!(total, Some(7));
        assert_eq!(
            vector_of("file:///t/b.parquet").unwrap().deleted_row_count,
            4
        );
        assert!(vector_of("file:///t/c.parquet").is_none());
    }

    #[test]
    fn a_second_vector_for_the_same_file_is_refused_even_under_an_alias() {
        for second in ["file:///t/a.parquet", "file:/t/a.parquet"] {
            let files = vec![
                deletion_vector("dv-1.puffin", "file:///t/a.parquet", 3)
                    .build()
                    .unwrap(),
                deletion_vector("dv-2.puffin", second, 5).build().unwrap(),
            ];

            let error = group(files, 2).unwrap_err();

            assert!(
                error.to_string().contains("two live deletion vectors"),
                "{error}"
            );
        }
    }

    #[test]
    fn the_delete_files_of_each_partition_are_a_part_of_their_own() {
        let in_partition = |builder: &mut DataFileBuilder, value: i64| {
            let tuple = Struct::from_iter([Some(Literal::long(value))]);
            builder.partition(tuple).build().unwrap()
        };
        let files = vec![
            in_partition(
                &mut deletion_vector("dv.puffin", "file:///t/a.parquet", 3),
                1,
            ),
            in_partition(&mut position_delete_file("b.parquet", 2), 2),
            in_partition(
                &mut deletion_vector("dv.puffin", "file:///t/c.parquet", 4),
                1,
            ),
        ];

        let parts = build_parts(files, 2);

        let [first, second] = parts.unwrap().try_into().unwrap();
        assert_eq!(first.deletion_vectors.len(), 2);
        assert!(!first.has_position_deletes());
        assert!(second.deletion_vectors.is_empty());
        assert!(second.has_position_deletes());
    }

    #[test]
    fn a_delete_file_that_is_neither_a_deletion_vector_nor_parquet_position_deletes_is_refused() {
        let equality_deletes = position_delete_file("deletes.parquet", 3)
            .content(DataContentType::EqualityDeletes)
            .equality_ids(Some(vec![1]))
            .build()
            .unwrap();
        let avro_position_deletes = position_delete_file("deletes.avro", 3)
            .file_format(DataFileFormat::Avro)
            .build()
            .unwrap();

        let errors =
            [equality_deletes, avro_position_deletes].map(|file| group(vec![file], 2).unwrap_err());

        for error in errors {
            assert!(matches!(error, Error::DeleteFile { .. }), "{error}");
        }
    }

    #[test]
    fn a_deletion_vector_without_its_blob_location_is_refused() {
        let files = vec![
            deletion_vector("dv.puffin", "file:///t/a.parquet", 3)
                .content_offset(None)
                .build()
                .unwrap(),
        ];

        let error = group(files, 2).unwrap_err();

        assert!(error.to_string().contains("no content offset"), "{error}");
    }

    #[test]
    fn a_position_delete_file_inherits_its_commits_sequence_number_and_applies_to_older_files() {
        let files = vec![position_delete_file("deletes.parquet", 3).build().unwrap()];

        let deletes = group(files, 5).unwrap();
        let applied_count = [5, 1, 6].map(|sequence_number| {
            let file = select_file_recorded_at("a.parquet", sequence_number);
            list_applied_paths(&deletes, &file).len()
        });

        assert_eq!(deletes.shared[0].delete_file.sequence_number, 5);
        assert_eq!(applied_count, [1, 1, 0]);
    }

    #[test]
    fn a_position_delete_file_applies_only_to_the_files_its_entry_may_name() {
        let referencing = position_delete_file("referencing.parquet", 3)
            .referenced_data_file(Some("a.parquet".into()))
            .build()
            .unwrap();
        let bounded = position_delete_file("bounded.parquet", 3)
            .lower_bounds(HashMap::from([(
                FILE_PATH_FIELD_ID,
                Datum::string("s3://bucket/data/b"),
            )]))
            .upper_bounds(HashMap::from([(
                FILE_PATH_FIELD_ID,
                Datum::string("s3://bucket/data/d"),
            )]))
            .build()
            .unwrap();
        let data_files = [
            "a.parquet",
            "b.parquet",
            "s3://bucket/data/c.parquet",
            "s3://bucket/data/a.parquet",
            "s3://bucket/data/e.parquet",
        ];

        let deletes = group(vec![referencing, bounded], 2).unwrap();
        let applied =
            data_files.map(|uri| list_applied_paths(&deletes, &select_file_recorded_at(uri, 1)));

        assert_eq!(
            applied,
            [
                vec!["referencing.parquet"],
                vec![],
                vec!["bounded.parquet"],
                vec![],
                vec![]
            ]
        );
    }

    #[test]
    fn a_position_delete_file_names_one_data_file_when_its_entry_or_equal_bounds_say_so() {
        let bounded_by = |lower: &str, upper: &str| {
            position_delete_file("deletes.parquet", 3)
                .lower_bounds(HashMap::from([(FILE_PATH_FIELD_ID, Datum::string(lower))]))
                .upper_bounds(HashMap::from([(FILE_PATH_FIELD_ID, Datum::string(upper))]))
                .build()
                .unwrap()
        };
        let referencing = position_delete_file("deletes.parquet", 3)
            .referenced_data_file(Some("a.parquet".into()))
            .build()
            .unwrap();
        let unbounded = position_delete_file("deletes.parquet", 3).build().unwrap();
        let files = vec![
            referencing,
            bounded_by("b.parquet", "b.parquet"),
            bounded_by("b.parquet", "d.parquet"),
            unbounded,
        ];

        let deletes = group(files, 2).unwrap();
        let named_alone = deletes.of_one_data_file.iter();
        let named_alone = named_alone.map(|deletes| deletes.data_file.as_str());

        assert_eq!(Vec::from_iter(named_alone), ["a.parquet", "b.parquet"]);
        assert_eq!(deletes.shared.len(), 2);
    }

    #[test]
    fn deleted_rows_are_counted_only_when_every_delete_file_is_a_deletion_vector() {
        let vector_of_a = || {
            deletion_vector("dv.puffin", "file:///t/a.parquet", 3)
                .build()
                .unwrap()
        };
        let positions_of_b = position_delete_file("b.parquet", 2)
            .referenced_data_file(Some("file:///t/b.parquet".into()))
            .build()
            .unwrap();

        let vectors_alone = group(vec![vector_of_a()], 2).unwrap();
        let with_a_position_delete_file = group(vec![vector_of_a(), positions_of_b], 2).unwrap();

        let counted = [&vectors_alone, &with_a_position_delete_file]
            .map(|deletes| count_deleted_rows(std::iter::once(deletes)));

        assert_eq!(counted, [Some(3), None]);
    }
}
