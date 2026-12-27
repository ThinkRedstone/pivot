//! What one worker's fetcher reads a table scan's deleted positions with
//! ([`DeleteReadState`]): the delete files of a claimed data file it has
//! still to ask for, the reads of positions on their way, and where a read
//! that has come back goes. The fetcher decides when each is asked for
//! and handed on (see [Deleted positions](super::fetcher#deleted-positions)).

use crate::reading::deleted_positions::{
    CachedDeletedRows, DataFileDeletesInProgress, DeletedRowsKey, FetchedPositions,
    open_positions_object, wrap_read_error,
};
use crate::reading::fetching::table_source::claims::DataFileAwaitingDeletes;
use crate::reading::fetching::table_source::scan_queues::{
    ScanDeleteQueues, ScanDeleteQueuesFactory,
};
use crate::types::deletes::{DataFileDeletes, DeleteFile, DeletedPositionsBlob};
use crate::types::metadata::QueryRowGroupMetadata;
use dispatch::Sender;
use dispatch::SharedWorkQueueSender;
use dispatch::WorkStatus;
use dispatch::io::{OpenFile, OperatorIO, ReadMedium, ReadRequestId, ReadResponse};
use dispatch::memory::memory_ctx;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// A read of deleted positions on its way.
enum InFlightPositionsRead {
    /// The blob that holds every deleted position of a data file, with the
    /// data file whose deletes it reads.
    Blob {
        blob: DeletedPositionsBlob,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
    },
    /// One of a data file's delete files, read whole from
    /// `open_delete_file`.
    ParquetFile {
        delete_file: DeleteFile,
        open_delete_file: OpenFile,
        /// The data file's deletes, which every read of its delete files
        /// shares.
        shared_deleted_positions: Arc<DataFileDeletesInProgress>,
    },
}

/// What one worker's fetcher reads a table scan's deleted positions with,
/// and the reads of them it has asked for or has still to ask for.
pub(super) struct DeleteReadState {
    /// This worker's handle onto the scan's queues, for what reading deleted
    /// positions needs of them.
    pub(super) delete_queues: ScanDeleteQueues,
    /// Where a read of positions that has come back is handed on, for any
    /// worker to decode.
    fetched_sender: SharedWorkQueueSender<FetchedPositions>,
    /// The delete files, of a data file this fetcher claimed, still to be
    /// asked for, each with the deletes of that data file. They are not all
    /// asked for at once because a worker's turn may ask for only so many
    /// reads (see [`OperatorIO::try_count_read_this_turn`]), so that many
    /// small reads do not keep it from its CPU work; a data file can have
    /// more delete files than that.
    queued_delete_files: VecDeque<(DeleteFile, Arc<DataFileDeletesInProgress>)>,
    /// The reads of positions on their way.
    delete_reads_in_flight: HashMap<ReadRequestId, InFlightPositionsRead>,
}

/// Builds one worker's [`DeleteReadState`].
pub(super) struct DeleteReadStateFactory {
    /// The factory of the worker's handle onto the scan's queues.
    pub(super) delete_queues: ScanDeleteQueuesFactory,
    /// The factory of the worker's end of the queue the reads of positions
    /// that have come back are handed on through.
    pub(super) fetched_positions: dispatch::SharedWorkQueueChannelFactory<FetchedPositions>,
}

impl DeleteReadStateFactory {
    /// Runs on the worker thread, where the fetcher is built: the handle
    /// onto the scan's queues snapshots which node's queues are local to
    /// the worker.
    pub(super) fn build(self) -> DeleteReadState {
        DeleteReadState {
            delete_queues: self.delete_queues.build(),
            fetched_sender: self.fetched_positions.build_sender(),
            queued_delete_files: VecDeque::new(),
            delete_reads_in_flight: HashMap::new(),
        }
    }
}

impl DeleteReadState {
    /// Whether a delete file, of a data file this fetcher claimed, is still
    /// to be asked for.
    pub(super) fn has_queued_delete_files(&self) -> bool {
        !self.queued_delete_files.is_empty()
    }

    /// Queue the row groups of `data_file_awaiting_deletes` with the deleted
    /// rows the cache of deleted rows keeps for it, when it keeps those of
    /// every object the data file's deleted positions are stored in.
    /// Otherwise ask for the objects whose rows it does not keep: a blob, or
    /// the delete files, every one of them when it keeps nothing the scan
    /// can start from. The row groups are queued once the positions of the
    /// last one are at hand, and the data file counts against the read-ahead
    /// budget of `read_medium`, and holds its place in a Top-N scan's
    /// allowance, until then.
    ///
    /// The objects are asked for as the reads a turn may ask for allow, each
    /// counting one read: a blob at once, and the delete files in their
    /// order, those the turn has no read left for on the turns after.
    pub(super) fn read_deletes_of_data_file(
        &mut self,
        mut data_file_awaiting_deletes: DataFileAwaitingDeletes,
        read_medium: ReadMedium,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let key = DeletedRowsKey::new(
            data_file_awaiting_deletes.open_file(),
            data_file_awaiting_deletes.deletes(),
        );
        let partial = match key.find_deleted_rows(memory_ctx().deleted_rows_cache()) {
            CachedDeletedRows::Whole(deleted) => {
                self.delete_queues.queue_row_groups_with_pinned_deletes(
                    data_file_awaiting_deletes,
                    &Arc::new(deleted),
                );
                return Ok(());
            }
            CachedDeletedRows::Partial(partial) => Some(partial),
            CachedDeletedRows::Unusable => None,
        };
        // The row groups the decompressed cache holds no page of are asked
        // for as soon as the positions are at hand, so their bytes count
        // from here.
        let row_groups_to_read =
            data_file_awaiting_deletes
                .row_groups()
                .iter()
                .filter(|row_group| {
                    let cached_pages = &row_group.get_metadata().live_decompressed_pages;
                    cached_pages.load(Ordering::Relaxed) == 0
                });
        let row_group_bytes: usize = row_groups_to_read
            .map(QueryRowGroupMetadata::compute_projected_bytes)
            .sum();
        let data_file_deletes = data_file_awaiting_deletes.deletes().clone();
        match data_file_deletes.as_ref() {
            // A blob is its data file's one object, so the cache of deleted
            // rows keeps its rows whole or keeps none of them.
            DataFileDeletes::Blob(blob) => {
                let read_ahead_charge =
                    io.charge_read_ahead(read_medium, blob.slice.range.len + row_group_bytes);
                data_file_awaiting_deletes.hold_read_ahead_charge(read_ahead_charge);
                // The data file's charge counted this read against the turn.
                self.read_positions_blob(blob.clone(), data_file_awaiting_deletes, io)
            }
            DataFileDeletes::DeleteFiles(delete_files) => {
                let uncovered_delete_files = delete_files.iter().filter(|delete_file| {
                    let partial = partial.as_ref();
                    partial.is_none_or(|partial| !partial.covers(delete_file))
                });
                let delete_files_to_read: Vec<DeleteFile> =
                    uncovered_delete_files.cloned().collect();
                // Only what is read counts against the budget.
                let delete_file_bytes: usize = delete_files_to_read
                    .iter()
                    .map(|delete_file| delete_file.get_byte_range().len)
                    .sum();
                assert!(
                    !delete_files_to_read.is_empty(),
                    "a data file whose deleted rows are not all cached has a delete file to read"
                );
                // Each read is counted against the turn as it is asked for.
                let read_ahead_charge =
                    io.charge_read_ahead_bytes(read_medium, delete_file_bytes + row_group_bytes);
                data_file_awaiting_deletes.hold_read_ahead_charge(read_ahead_charge);
                let shared_deleted_positions = Arc::new(DataFileDeletesInProgress::new(
                    data_file_awaiting_deletes,
                    delete_files_to_read.len(),
                    partial.map(|partial| partial.deleted),
                ));
                let queued_delete_files = delete_files_to_read
                    .into_iter()
                    .map(|delete_file| (delete_file, shared_deleted_positions.clone()));
                self.queued_delete_files.extend(queued_delete_files);
                self.read_queued_delete_files(io)?;
                Ok(())
            }
        }
    }

    /// Ask for the delete files still to be asked for, in their order, as
    /// many as this turn has reads left for, each counting one.
    /// No room is asked of the read-ahead budget: their data file's charge
    /// already counts their bytes, and is given back only once the
    /// positions of every one of them are gathered.
    pub(super) fn read_queued_delete_files(
        &mut self,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<WorkStatus> {
        let mut status = WorkStatus::Pending;
        while !self.queued_delete_files.is_empty() && io.try_count_read_this_turn() {
            let queued_delete_file = self.queued_delete_files.pop_front();
            let (delete_file, shared_deleted_positions) =
                queued_delete_file.expect("a delete file is still to be asked for");
            self.read_delete_file(delete_file, shared_deleted_positions, io)?;
            status = WorkStatus::Ran;
        }
        Ok(status)
    }

    /// Open the file `blob` is a slice of and ask for the blob's bytes, the
    /// read carrying `data_file_awaiting_deletes`, the blob's data file. A
    /// blob with no bytes is queued as read at once.
    fn read_positions_blob(
        &mut self,
        blob: DeletedPositionsBlob,
        data_file_awaiting_deletes: DataFileAwaitingDeletes,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let open_blob_file =
            open_positions_object(&blob.slice.file).map_err(dispatch::UnaryError::Operator)?;
        if blob.slice.range.len == 0 {
            // The ring is never asked for an empty range.
            let fetched = FetchedPositions::Blob {
                blob,
                bytes: Vec::new(),
                data_file_awaiting_deletes,
            };
            self.delete_queues.queue_fetched_positions(fetched);
            return Ok(());
        }
        let compressed_cache = &memory_ctx().page_caches().compressed;
        let id = io.read(compressed_cache, open_blob_file, [blob.slice.range])?;
        let read = InFlightPositionsRead::Blob {
            blob,
            data_file_awaiting_deletes,
        };
        self.delete_reads_in_flight.insert(id, read);
        Ok(())
    }

    /// Open `delete_file` and ask for all its bytes, for its positions to
    /// be gathered in `shared_deleted_positions`. A delete file with no
    /// bytes is no Parquet file: it fails the scan here, with nothing asked
    /// for.
    fn read_delete_file(
        &mut self,
        delete_file: DeleteFile,
        shared_deleted_positions: Arc<DataFileDeletesInProgress>,
        io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let range = delete_file.get_byte_range();
        if range.len == 0 {
            let error = wrap_read_error(&delete_file.file, "the delete file has no bytes");
            return Err(dispatch::UnaryError::Operator(error));
        }
        let open_delete_file =
            open_positions_object(&delete_file.file).map_err(dispatch::UnaryError::Operator)?;
        let compressed_cache = &memory_ctx().page_caches().compressed;
        let id = io.read(compressed_cache, open_delete_file.clone(), [range])?;
        let read = InFlightPositionsRead::ParquetFile {
            delete_file,
            open_delete_file,
            shared_deleted_positions,
        };
        self.delete_reads_in_flight.insert(id, read);
        Ok(())
    }

    /// Queue the read of positions `response` answers at this worker's
    /// node, for a fetcher to hand on.
    pub(super) fn queue_delete_read_response(&mut self, response: ReadResponse) {
        let read = self.delete_reads_in_flight.remove(&response.id());
        let fetched = match read.expect("response for an unknown read") {
            InFlightPositionsRead::Blob {
                blob,
                data_file_awaiting_deletes,
            } => FetchedPositions::Blob {
                blob,
                bytes: response.into_segments(),
                data_file_awaiting_deletes,
            },
            InFlightPositionsRead::ParquetFile {
                delete_file,
                open_delete_file,
                shared_deleted_positions,
            } => FetchedPositions::ParquetFile {
                delete_file,
                open_delete_file,
                bytes: response.into_segments(),
                shared_deleted_positions,
            },
        };
        self.delete_queues.queue_fetched_positions(fetched);
    }

    /// Hand on one read of positions that has come back, for any worker to
    /// decode, when the scan's queues have one to hand on now (see
    /// [`ScanDeleteQueues::take_fetched_positions_to_hand_on`]): whether
    /// one was handed on.
    pub(super) fn try_hand_on_fetched_positions(&mut self) -> dispatch::UnaryResult<bool> {
        let Some(fetched) = self.delete_queues.take_fetched_positions_to_hand_on() else {
            return Ok(false);
        };
        self.fetched_sender.send(fetched)?;
        Ok(true)
    }

    /// Whether a read of positions is still to be asked for, on its way, or
    /// back and waiting to be handed on: the fetcher is not finished while
    /// one is.
    pub(super) fn has_unfinished_reads(&self) -> bool {
        !self.delete_reads_in_flight.is_empty()
            || !self.queued_delete_files.is_empty()
            || self.delete_queues.has_fetched_positions_to_hand_on()
    }

    /// Whether reading deleted positions keeps the fetcher from finishing:
    /// a delete file it has still to ask for does, and so does a row group
    /// that still waits for its data file's deleted rows, whichever workers
    /// are reading, handing on and decoding the positions.
    pub(super) fn has_pending_work(&self) -> bool {
        !self.queued_delete_files.is_empty() || self.delete_queues.has_row_groups_awaiting_deletes()
    }
}
