//! The stage that takes each read of deleted positions a fetcher hands on:
//! a blob's bitmap becomes its data file's deleted rows, and a delete file
//! is cut into its row groups for the decode stages.

use super::decoding_delete_files::DecodingDeleteFile;
use super::{
    DataFileDeletesInProgress, DeleteFileDecoding, DeletedRowsKey, FetchedPositions,
    wrap_read_error,
};
use crate::metadata::footer_len_from_tail;
use crate::reading::fetching::{ScanDeleteQueues, ScanDeleteQueuesFactory};
use crate::types::deletes::{DeleteError, DeleteFile};
use crate::types::metadata::{QueryRowGroupMetadata, RowGroupMetadata, RowSelection};
use crate::types::page_locations::FilePageLocations;
use crate::types::requests::{RowGroupBuffer, RowGroupRequest};
use crate::types::table::{
    Error as TableError, ParquetTable, parse_footer_thrift, row_groups_from_metadata,
};
use bytes::Bytes;
use dispatch::io::{OpenFile, OperatorIO, ReadData};
use dispatch::memory::{SlabAllocator, memory_ctx};
use dispatch::{BuiltUnary, OperatorBuildContext, Sender, Unary, UnaryFactory};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

/// Builds each worker's [`DeletedPositionsOpener`].
pub(crate) struct DeletedPositionsOpenerFactory {
    pub(crate) delete_queues: ScanDeleteQueuesFactory,
    /// `None` for a scan none of whose data files has its positions in
    /// delete files.
    pub(crate) delete_file_decoding: Option<DeleteFileDecoding>,
}

impl UnaryFactory<FetchedPositions, RowGroupBuffer> for DeletedPositionsOpenerFactory {
    type Unary = DeletedPositionsOpener;

    fn build_unary(self, _context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        dispatch::Built::new(DeletedPositionsOpener {
            delete_queues: self.delete_queues.build(),
            delete_file_decoding: self.delete_file_decoding,
            allocator: None,
        })
    }
}

/// Takes each read of deleted positions a fetcher hands on. A blob is the
/// positions of its data file, whose row groups are queued with them. A
/// delete file is cut into its row groups, which are sent on to be decoded.
pub(crate) struct DeletedPositionsOpener {
    delete_queues: ScanDeleteQueues,
    delete_file_decoding: Option<DeleteFileDecoding>,
    /// Carves the ring memory each data file's deleted positions are
    /// gathered in.
    allocator: Option<SlabAllocator>,
}

impl Unary<FetchedPositions, RowGroupBuffer> for DeletedPositionsOpener {
    fn consume(
        &mut self,
        fetched: FetchedPositions,
        sender: &mut dyn Sender<RowGroupBuffer>,
        _io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        match fetched {
            FetchedPositions::Blob {
                blob,
                bytes,
                data_file_awaiting_deletes,
            } => {
                // The blob's bitmap is checked where the read left its
                // bytes: when the check refuses, nothing is copied.
                let file_row_count = data_file_awaiting_deletes.get_file_row_count();
                let checked = blob
                    .check_positions(&bytes, file_row_count)
                    .map_err(dispatch::UnaryError::Operator)?;
                // It is copied into the cache of deleted rows in place of
                // what it kept of the data file, where the data file's row
                // groups read it.
                let key = DeletedRowsKey::new(
                    data_file_awaiting_deletes.open_file(),
                    data_file_awaiting_deletes.deletes(),
                );
                let deleted_rows =
                    key.cache_checked_rows(memory_ctx().deleted_rows_cache(), &checked);
                self.delete_queues.queue_row_groups_with_pinned_deletes(
                    data_file_awaiting_deletes,
                    &Arc::new(deleted_rows),
                );
                Ok(())
            }
            FetchedPositions::ParquetFile {
                delete_file,
                open_delete_file,
                bytes,
                shared_deleted_positions,
            } => {
                let decoding = self
                    .delete_file_decoding
                    .as_ref()
                    .expect("a scan with a delete file has the stages to decode it");
                let row_groups = cut_into_row_groups(
                    &delete_file,
                    open_delete_file,
                    bytes.concat(),
                    decoding,
                    &shared_deleted_positions,
                )
                .map_err(dispatch::UnaryError::Operator)?;
                if row_groups.is_empty() {
                    // No row of the delete file is left to collect.
                    shared_deleted_positions
                        .count_delete_file_as_collected(&self.delete_queues, &mut self.allocator)
                        .map_err(dispatch::UnaryError::Operator)?;
                }
                for row_group in row_groups {
                    sender.send(row_group)?;
                }
                Ok(())
            }
        }
    }

    /// A row group that still waits for its data file's deleted rows keeps
    /// every worker's opener from finishing: a read of the data file's
    /// positions may still be handed on, to any of them.
    fn has_pending_work(&self) -> bool {
        self.delete_queues.has_row_groups_awaiting_deletes()
    }
}

/// The row groups with any row of `delete_file`, whose whole content is
/// `bytes`, read from `open_delete_file`: each as a fetcher sends a row
/// group on, built from the bytes in hand, under the id `decoding` takes the
/// delete file in by, as one whose positions go to
/// `shared_deleted_positions`. A row group with no row has no page for a
/// stage to see and no position to gather, and a delete file with no row
/// group that has one is not taken in.
fn cut_into_row_groups(
    delete_file: &DeleteFile,
    open_delete_file: OpenFile,
    bytes: Vec<u8>,
    decoding: &DeleteFileDecoding,
    shared_deleted_positions: &Arc<DataFileDeletesInProgress>,
) -> Result<Vec<RowGroupBuffer>, DeleteError> {
    let wrap_table_error = |error: TableError| wrap_read_error(&delete_file.file, error);
    let (row_groups, bytes) =
        parse_row_groups(bytes, open_delete_file, delete_file).map_err(wrap_table_error)?;
    let delete_file_table = ParquetTable::new(row_groups);
    let indices_in_file: Vec<usize> = (0..delete_file_table.row_groups().len())
        .filter(|&index| delete_file_table.row_groups()[index].num_rows > 0)
        .collect();
    if indices_in_file.is_empty() {
        return Ok(Vec::new());
    }
    let row_count: usize = indices_in_file
        .iter()
        .map(|&index| delete_file_table.row_groups()[index].num_rows as usize)
        .sum();
    let delete_file_id = decoding.decoding_delete_files.insert(DecodingDeleteFile {
        rows_left: AtomicUsize::new(row_count),
        collect: delete_file.collect.clone(),
        shared_deleted_positions: shared_deleted_positions.clone(),
    });
    indices_in_file
        .into_iter()
        .map(|index_in_file| {
            let mut row_group = QueryRowGroupMetadata::new(
                &delete_file_table,
                index_in_file,
                RowSelection::All,
                decoding.file_projection.clone(),
            );
            // Each batch decoded of the row group names the delete file.
            row_group.row_group_index = delete_file_id;
            build_row_group_buffer(row_group, &bytes)
        })
        .collect::<Result<Vec<_>, TableError>>()
        .map_err(wrap_table_error)
}

/// The row groups of `delete_file`, whose whole content is `bytes`, read
/// from `open_delete_file`, with that content for their pages to be taken
/// out of.
fn parse_row_groups(
    bytes: Vec<u8>,
    open_delete_file: OpenFile,
    delete_file: &DeleteFile,
) -> Result<(Vec<Arc<RowGroupMetadata>>, Bytes), TableError> {
    let footer_length = footer_len_from_tail(&bytes)?;
    let Some(footer_start) = bytes.len().checked_sub(8 + footer_length) else {
        return Err(TableError::InvalidFooter(format!(
            "footer length {footer_length} exceeds file size {}",
            bytes.len()
        )));
    };
    let footer = parse_footer_thrift(&bytes[footer_start..bytes.len() - 8])?;
    // The whole file is the one region its offset indexes are read from.
    let regions = [(0, bytes)];
    let page_locations = FilePageLocations::parse(&footer, &regions)?;
    let [(_, bytes)] = regions;
    let row_groups = row_groups_from_metadata(
        footer,
        page_locations,
        open_delete_file,
        &delete_file.columns,
    )?;
    let row_groups = row_groups.into_iter().map(Arc::new).collect();
    Ok((row_groups, Bytes::from(bytes)))
}

/// `row_group`, of the delete file whose whole content is `file_bytes`, as a
/// fetcher sends a row group on: every range of its projection the
/// decompressed cache does not hold is taken out of `file_bytes`.
fn build_row_group_buffer(
    row_group: QueryRowGroupMetadata,
    file_bytes: &Bytes,
) -> Result<RowGroupBuffer, TableError> {
    let request = RowGroupRequest::from(row_group);
    let resolved = request
        .file_ranges()
        .map(|range| {
            let end = range
                .offset
                .checked_add(range.len)
                .filter(|end| *end <= file_bytes.len());
            let Some(end) = end else {
                return Err(TableError::InvalidFooter(format!(
                    "a column chunk at offset {} of {} bytes is past the end of the file",
                    range.offset, range.len
                )));
            };
            Ok(ReadData {
                offset: range.offset,
                bytes: vec![file_bytes.slice(range.offset..end)],
            })
        })
        .collect::<Result<Vec<_>, TableError>>()?;
    Ok(request.into_row_group_buffer_of(resolved, None))
}
