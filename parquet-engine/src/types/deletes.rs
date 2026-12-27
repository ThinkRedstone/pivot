//! Where the rows a table format's row-level deletes removed from a data
//! file are stored, as the engine carries it from planning into a scan.
//!
//! Planning says where a data file's deleted positions are stored
//! ([`DataFileDeletes`]) and reads none of them: a scan reads them when it
//! reaches the data file, and holds them only while it reads the data file's
//! row groups. A blob stores every deleted position of its data file as a
//! roaring bitmap, which is the data file's deleted rows as it is. Positions
//! stored in delete files ([`DeleteFile`]) are gathered. Either way the
//! cache of deleted rows keeps the rows of a data file once a scan has them,
//! and a scan that finds them there reads none of the data file's
//! positions.

use crate::types::columns::TableColumns;
use crate::types::deletion_bitmap::CheckedRoaringBitmap;
use crate::types::deletion_bitmap_builder::DeletionBitmapBuilder;
use arrow_array::RecordBatch;
use bytes::Bytes;
use dispatch::io::FileRange;
use object_storage::{DataFile, FileSlice};
use std::error::Error;
use std::sync::Arc;

/// What reading a data file's deleted positions may fail with, as the table
/// format words it.
pub type DeleteError = Box<dyn Error + Send + Sync>;

/// Checks the bytes of a [`DeletedPositionsBlob`], in the pieces a read
/// handed them back as, to be the positions the blob deletes from a data
/// file of that many rows: the blob's frame and checksum, read front to
/// back, then the roaring bitmap it frames (see
/// [`CheckedRoaringBitmap::check`]).
pub type CheckDeletedPositions =
    Arc<dyn Fn(&[Bytes], u64) -> Result<CheckedRoaringBitmap, DeleteError> + Send + Sync>;

/// Adds the positions the rows of one batch of a [`DeleteFile`] delete to
/// those collected so far, on any number of workers at once. The batch holds
/// the columns the delete file is read by first, in their order.
pub type CollectDeletedPositions =
    Arc<dyn Fn(&RecordBatch, &DeletionBitmapBuilder) -> Result<(), DeleteError> + Send + Sync>;

/// An object of deleted positions the engine could not read: it would not
/// open, or is no Parquet file of the columns it is read by. What decoding
/// its positions refuses is reported as the table format words it.
#[derive(Debug, thiserror::Error)]
#[error("reading the deleted rows in `{file}`: {source}")]
pub struct UnreadableDeletesError {
    pub file: String,
    #[source]
    pub source: DeleteError,
}

/// The rows a blob deletes from a data file are not as many as the table's
/// metadata counts in it.
#[derive(Debug, thiserror::Error)]
#[error("the deleted rows in `{blob}` are {opened}, and the table's metadata counts {counted}")]
pub struct MiscountedDeletesError {
    /// The object the blob is stored in.
    pub blob: String,
    pub counted: u64,
    pub opened: u64,
}

/// A slice of an object holding every deleted position of a data file as a
/// roaring bitmap, in a frame `check` reads.
#[derive(Clone)]
pub struct DeletedPositionsBlob {
    pub slice: FileSlice,
    pub check: CheckDeletedPositions,
    /// How many rows the table's metadata counts the blob to delete.
    pub deleted_row_count: u64,
}

impl DeletedPositionsBlob {
    /// Check `bytes`, the blob's bytes in the pieces a read handed them back
    /// as, to be the positions the blob deletes from its data file, a file
    /// of `file_row_count` rows. Refused too when the positions are not as
    /// many as the table's metadata counts.
    pub(crate) fn check_positions(
        &self,
        bytes: &[Bytes],
        file_row_count: u64,
    ) -> Result<CheckedRoaringBitmap, DeleteError> {
        let checked = (self.check)(bytes, file_row_count)?;
        let opened = checked.count_deleted();
        if self.deleted_row_count != opened {
            return Err(Box::new(MiscountedDeletesError {
                blob: self.slice.file.file.path.to_string(),
                counted: self.deleted_row_count,
                opened,
            }));
        }
        Ok(checked)
    }
}

/// A delete file: a Parquet file whose rows each name a deleted position.
/// Its bytes are read whole, its row groups are decoded by `columns` as a
/// table's are, and `collect` takes the positions out of each batch of them.
#[derive(Clone)]
pub struct DeleteFile {
    pub file: DataFile,
    pub columns: TableColumns,
    pub collect: CollectDeletedPositions,
}

impl DeleteFile {
    /// The bytes of the delete file a scan reads: all of them.
    pub(crate) fn get_byte_range(&self) -> FileRange {
        FileRange::new(0, self.file.file.size as usize)
    }
}

/// Where the rows deleted from one data file are stored: in one blob, or in
/// delete files, never in both. Shared by the row groups of the data file: a
/// scan reads the positions when it reaches the data file, or takes the rows
/// they delete from the cache of deleted rows.
pub enum DataFileDeletes {
    Blob(DeletedPositionsBlob),
    /// At least one delete file. Every delete file of a table is read by as
    /// many columns as the others.
    DeleteFiles(Vec<DeleteFile>),
}

impl DataFileDeletes {
    /// How many of the data file's rows are deleted, when the table's
    /// metadata counts them exactly: a blob's count. Nothing counts the rows
    /// delete files delete, which may hold a position more than once.
    pub fn count_deleted_rows(&self) -> Option<u64> {
        match self {
            Self::Blob(blob) => Some(blob.deleted_row_count),
            Self::DeleteFiles(_) => None,
        }
    }
}
