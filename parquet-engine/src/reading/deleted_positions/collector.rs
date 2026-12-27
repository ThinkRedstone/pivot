//! The stage that takes the deleted positions out of each batch decoded of
//! a delete file, into those of the data file they are deleted from.

use super::decoding_delete_files::DecodingDeleteFiles;
use crate::reading::fetching::{ScanDeleteQueues, ScanDeleteQueuesFactory};
use crate::reading::record_batch_metadata::global_row_group;
use crate::types::requests::RowGroupBuffer;
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use dispatch::io::OperatorIO;
use dispatch::memory::SlabAllocator;
use dispatch::{Built, BuiltUnary, OperatorBuildContext, Sender, Unary, UnaryFactory};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Builds one worker's [`DeletedPositionsCollector`].
pub(crate) struct DeletedPositionsCollectorFactory {
    pub(crate) delete_queues: ScanDeleteQueuesFactory,
    pub(crate) decoding_delete_files: Arc<DecodingDeleteFiles>,
}

impl UnaryFactory<RecordBatch, RowGroupBuffer> for DeletedPositionsCollectorFactory {
    type Unary = DeletedPositionsCollector;

    fn build_unary(self, _context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        Built::new(DeletedPositionsCollector {
            delete_queues: self.delete_queues.build(),
            decoding_delete_files: self.decoding_delete_files,
            allocator: None,
        })
    }
}

/// Takes the deleted positions out of each batch a
/// [`Decoder`](crate::reading::decoding::Decoder) decoded of a delete file,
/// into those of the data file they are deleted from. A batch names its
/// delete file, by the id the scan's [`DecodingDeleteFiles`] gave it, in the
/// column the decoder adds after the delete file's own (see
/// [`global_row_group`]), and holds at least one row: a decoder sends no
/// batch without one. The delete file is looked up for each batch, and held
/// only while the batch's positions are collected. It sends nothing on: the
/// row groups of a data file whose positions are all gathered are queued for
/// the scan's fetchers.
pub(crate) struct DeletedPositionsCollector {
    delete_queues: ScanDeleteQueues,
    decoding_delete_files: Arc<DecodingDeleteFiles>,
    /// Carves the ring memory each data file's deleted positions are held
    /// in.
    allocator: Option<SlabAllocator>,
}

impl Unary<RecordBatch, RowGroupBuffer> for DeletedPositionsCollector {
    fn consume(
        &mut self,
        batch: RecordBatch,
        _sender: &mut dyn Sender<RowGroupBuffer>,
        _io: &mut OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let delete_file_id = global_row_group(&batch)
            .values()
            .as_primitive::<UInt32Type>()
            .value(0) as usize;
        let delete_file = self.decoding_delete_files.get(delete_file_id);
        let bitmap_builder = delete_file
            .shared_deleted_positions
            .get_or_create_bitmap_builder(&mut self.allocator)
            .map_err(dispatch::UnaryError::Operator)?;
        (delete_file.collect)(&batch, bitmap_builder).map_err(dispatch::UnaryError::Operator)?;
        // The positions are collected before their rows count as such, so
        // every position is in before the data file's row groups are
        // queued: the last row of the last of the data file's delete files
        // queues them.
        let rows = batch.num_rows();
        if delete_file.rows_left.fetch_sub(rows, Ordering::AcqRel) == rows {
            self.decoding_delete_files.remove(delete_file_id);
            delete_file
                .shared_deleted_positions
                .count_delete_file_as_collected(&self.delete_queues, &mut self.allocator)
                .map_err(dispatch::UnaryError::Operator)?;
        }
        Ok(())
    }
}
