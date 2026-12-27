//! The operators that turn what a scan's fetcher read of a data file's
//! deleted positions (see [`DataFileDeletes`]) into the
//! data file's deleted rows: [`opener::DeletedPositionsOpener`] and
//! [`collector::DeletedPositionsCollector`], with the operators that
//! decode a delete file's row groups between them. Solid arrows carry data.
//! The dashed line is a write to a cache.
//!
//! ```text
//!                 │ a data file whose row groups wait for its deleted positions
//!                 ▼
//!   ┌───────────────────────────┐
//!   │      RowGroupFetcher      │
//!   └───────────────────────────┘
//!                 │ FetchedPositions: the bytes of one object,
//!                 │ for any worker to take
//!                 ▼
//!   ┌───────────────────────────┐  a blob: checked, its bitmap the data file's
//!   │   DeletedPositionsOpener  │─────────────────────────────────┐
//!   └───────────────────────────┘                                 │
//!                 │ a delete file: its row groups                 │
//!                 ▼                                               │
//!   ┌───────────────────────────┐                                 │
//!   │          Indexer          │                                 │
//!   │        Decompressor       │                                 │
//!   │        RangeCutter        │                                 │
//!   │          Decoder          │                                 │
//!   └───────────────────────────┘                                 │
//!                 │ batches of the delete file's rows             │
//!                 ▼                                               │
//!   ┌───────────────────────────┐                                 │
//!   │ DeletedPositionsCollector │                                 │
//!   └───────────────────────────┘                                 │
//!                 │ the data file's positions, once all are in    │
//!                 └────────────────────────┬──────────────────────┘
//!                                          ▼
//!               the data file's row groups are queued for the scan's fetchers,
//!               each a deleted row falls in holding the data file's bitmap
//!               where the cache keeps it
//!                                          ┆
//!                  cache of deleted rows: the bitmap is written there before
//!                  the row groups are queued, and a later scan finds it there
//! ```
//!
//! A blob holds every deleted position of its data file, so its read
//! gathers nothing: it carries the data file whose deletes it reads (a
//! [`DataFileAwaitingDeletes`]), and the opener checks the blob's bitmap
//! where the read left its bytes, copies it into the cache of deleted rows
//! and queues the data file's row groups. The positions delete files
//! delete from one data file are added to one [`DataFileDeletesInProgress`]
//! by whichever workers decode them. The worker that adds the last writes
//! them as a roaring bitmap into the cache of deleted rows and queues the
//! data file's row groups. They are queued for any worker's fetcher to
//! claim, each holding the bitmap, pinned, when a deleted row falls in it
//! (see [`ScanDeleteQueues::queue_row_groups_with_pinned_deletes`]). The
//! row groups read the bitmap where the cache keeps it, or in working
//! memory with the cache off: never from the bytes of a read. [`cache`] says
//! what the cache holds of a data file, how it is laid out there and how a
//! later scan uses it.
//!
//! No row group of the table passes through these operators: the fetcher
//! sends each one straight to the operator that takes a scan's row groups.
//! That operator takes these as a second input, which sends it nothing, so
//! a worker looks for work in them before it asks its fetcher (see
//! [`dispatch::ConvergingUnaryOperatorFactory`]): positions the fetcher
//! handed on are gathered before the fetcher is asked for anything else.

mod cache;
mod collector;
mod decoding_delete_files;
mod opener;

pub(crate) use cache::{CachedDeletedRows, DeletedRowsKey};
pub(crate) use collector::DeletedPositionsCollectorFactory;
pub(crate) use decoding_delete_files::DecodingDeleteFiles;
pub(crate) use opener::DeletedPositionsOpenerFactory;

use crate::reading::fetching::{DataFileAwaitingDeletes, ScanDeleteQueues};
use crate::types::deletes::{
    DataFileDeletes, DeleteError, DeleteFile, DeletedPositionsBlob, UnreadableDeletesError,
};
use crate::types::deletion_bitmap::DeletionBitmap;
use crate::types::deletion_bitmap_builder::DeletionBitmapBuilder;
use crate::types::projection::Projection;
use crate::types::table::ParquetTable;
use bytes::Bytes;
use dispatch::io::OpenFile;
use dispatch::memory::{SlabAllocator, memory_ctx};
use object_storage::DataFile;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Open `file`, which stores deleted positions, for a scan to read it.
/// Nothing of a remote object is asked of its store.
pub(crate) fn open_positions_object(file: &DataFile) -> Result<OpenFile, DeleteError> {
    let open_file = file.source.clone().open_read(file.file.size);
    open_file.map_err(|error| wrap_read_error(file, error))
}

/// One read of a data file's deleted positions that has come back. The
/// bytes are as the read handed them back, in order, a piece per extent of
/// the compressed cache they cross: holding them holds its slots.
pub(crate) enum FetchedPositions {
    /// The bytes of `blob`, which holds every position of its data file:
    /// nothing is gathered, and the read carries the data file whose
    /// deletes it reads.
    Blob {
        blob: DeletedPositionsBlob,
        bytes: Vec<Bytes>,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
    },
    /// The whole of `delete_file`, one of a data file's delete files, read
    /// from `open_delete_file`.
    ParquetFile {
        delete_file: DeleteFile,
        open_delete_file: OpenFile,
        bytes: Vec<Bytes>,
        /// The data file's deletes, which every read of its delete files
        /// shares.
        shared_deleted_positions: Arc<DataFileDeletesInProgress>,
    },
}

/// The positions delete files delete from one data file as a scan gathers
/// them, on whichever workers decode those delete files, each adding its own
/// without waiting on the others.
///
/// It counts the delete files whose positions are not all collected yet: a
/// delete file counts from before its bytes are read until the last of its
/// rows is collected. Once none is left the data file's row groups are
/// queued, holding the positions.
pub(crate) struct DataFileDeletesInProgress {
    /// One bit per row of the data file, held in ring memory from the first
    /// positions gathered: a data file whose positions are read and wait to
    /// be decoded holds none yet.
    bitmap_builder: OnceLock<DeletionBitmapBuilder>,
    /// Delete files whose positions are not all collected yet. At zero the
    /// data file's row groups are queued.
    delete_files_left: AtomicUsize,
    /// The rows of the delete files that are not read, as the cache of
    /// deleted rows kept them: the positions gathered start from these.
    /// `None` for a data file whose every delete file is read.
    cached_rows: Option<DeletionBitmap>,
    /// How many rows the data file stores, deleted ones included.
    file_row_count: u64,
    /// The data file, for the delete file collected last to take and queue
    /// its row groups; `None` from then on. The count of delete files lets
    /// one caller reach it, once, so the lock is never waited on.
    data_file_for_last_delete_file: Mutex<Option<DataFileAwaitingDeletes>>,
}

impl DataFileDeletesInProgress {
    /// The deletes of `data_file_awaiting_deletes`, to be gathered from
    /// `delete_file_count` delete files on top of `cached_rows`, the rows of
    /// its other delete files.
    pub(crate) fn new(
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
        delete_file_count: usize,
        cached_rows: Option<DeletionBitmap>,
    ) -> Self {
        Self {
            bitmap_builder: OnceLock::new(),
            delete_files_left: AtomicUsize::new(delete_file_count),
            cached_rows,
            file_row_count: data_file_awaiting_deletes.get_file_row_count(),
            data_file_for_last_delete_file: Mutex::new(Some(data_file_awaiting_deletes)),
        }
    }

    /// The positions gathered so far, for a worker to add a batch's to.
    /// The first to ask has them carved out of ring memory by `allocator`,
    /// starting from the rows the cache of deleted rows kept.
    fn get_or_create_bitmap_builder(
        &self,
        allocator: &mut Option<SlabAllocator>,
    ) -> Result<&DeletionBitmapBuilder, DeleteError> {
        if let Some(bitmap_builder) = self.bitmap_builder.get() {
            return Ok(bitmap_builder);
        }
        // The allocator takes its first buffer for the first data file
        // gathered.
        let allocator = allocator.get_or_insert_with(|| SlabAllocator::new(true));
        let bitmap_builder = DeletionBitmapBuilder::new(self.file_row_count, allocator);
        if let Some(cached_rows) = &self.cached_rows {
            bitmap_builder.add_bitmap(cached_rows)?;
        }
        // Another worker may have started them meanwhile: its are kept.
        Ok(self.bitmap_builder.get_or_init(|| bitmap_builder))
    }

    /// Count one delete file as collected: every position of it is among
    /// those gathered, or it holds none. The last one queues the data
    /// file's row groups with the positions gathered, and the ring memory
    /// they were gathered in is given back with `self`. A delete file's
    /// positions are all added before it counts as collected, so the count
    /// orders every delete file's positions before the row groups are
    /// queued.
    fn count_delete_file_as_collected(
        &self,
        delete_queues: &ScanDeleteQueues,
        allocator: &mut Option<SlabAllocator>,
    ) -> Result<(), DeleteError> {
        if self.delete_files_left.fetch_sub(1, Ordering::AcqRel) > 1 {
            return Ok(());
        }
        // A data file whose every delete file held no position has none
        // started yet.
        let encoding = self.get_or_create_bitmap_builder(allocator)?.encode();
        let data_file_awaiting_deletes = self.data_file_for_last_delete_file.lock().unwrap().take();
        let data_file_awaiting_deletes =
            data_file_awaiting_deletes.expect("a data file's row groups are queued once");
        // The positions gathered are written into the cache of deleted rows
        // in place of what it kept of the data file, where the data file's
        // row groups read them.
        let key = DeletedRowsKey::new(
            data_file_awaiting_deletes.open_file(),
            data_file_awaiting_deletes.deletes(),
        );
        let deleted_rows = key.cache_deleted_rows(memory_ctx().deleted_rows_cache(), &encoding);
        delete_queues.queue_row_groups_with_pinned_deletes(
            data_file_awaiting_deletes,
            &Arc::new(deleted_rows),
        );
        Ok(())
    }
}

/// The error of the engine failing to read `file`, an object of deleted
/// positions, with `error`.
pub(crate) fn wrap_read_error(file: &DataFile, error: impl Into<DeleteError>) -> DeleteError {
    Box::new(UnreadableDeletesError {
        file: file.file.path.to_string(),
        source: error.into(),
    })
}

/// What the stages of a scan that decode delete files share: the columns
/// those delete files are read by, all of them, and the delete files being
/// decoded.
#[derive(Clone)]
pub(crate) struct DeleteFileDecoding {
    pub(crate) file_projection: Arc<Projection>,
    pub(crate) decoding_delete_files: Arc<DecodingDeleteFiles>,
}

/// How many columns the delete files of `table` are read by, as many for
/// each of them; `None` when no data file of `table` has its positions in
/// delete files.
pub(crate) fn count_delete_file_columns(table: &ParquetTable) -> Option<usize> {
    let mut column_counts = table
        .row_groups()
        .iter()
        .filter_map(|row_group| match row_group.deletes.as_deref()? {
            DataFileDeletes::DeleteFiles(delete_files) => Some(delete_files),
            DataFileDeletes::Blob(_) => None,
        })
        .flatten()
        .map(|delete_file| delete_file.columns.columns().len());
    let column_count = column_counts.next()?;
    assert!(
        column_counts.all(|other| other == column_count),
        "the delete files of a table are read by the same columns"
    );
    Some(column_count)
}
