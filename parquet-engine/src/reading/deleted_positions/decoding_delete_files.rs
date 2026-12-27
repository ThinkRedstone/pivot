//! The delete files a scan is decoding, which the stage that cuts a delete
//! file into its row groups and the stage that collects its positions
//! share.
//!
//! A data file may have several delete files, each of several row groups,
//! decoded on different workers. A delete file counts its rows whose
//! positions are not collected yet, over all its row groups, and the data
//! file's [`DataFileDeletesInProgress`] counts the delete files with any
//! such row left.

use super::DataFileDeletesInProgress;
use crate::types::deletes::CollectDeletedPositions;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, RwLock};

/// A delete file whose row groups are being decoded.
pub(super) struct DecodingDeleteFile {
    /// The rows whose positions are not collected yet, over all its row
    /// groups.
    pub(super) rows_left: AtomicUsize,
    pub(super) collect: CollectDeletedPositions,
    /// The deletes of the data file the delete file's positions belong to.
    pub(super) shared_deleted_positions: Arc<DataFileDeletesInProgress>,
}

/// The delete files a scan is decoding, each by its id: its place in the
/// list. Every row group of a delete file goes through the decode stages
/// under that id, so each batch decoded of the delete file names it.
///
/// A worker's collector looks a delete file up for each batch of it.
/// Lookups share the lock; only taking a delete file in or letting go of one
/// holds it alone. The place of a delete file whose rows are all collected
/// is emptied, which frees what the list held of it.
#[derive(Default)]
pub(crate) struct DecodingDeleteFiles {
    delete_files: RwLock<Vec<Option<Arc<DecodingDeleteFile>>>>,
}

impl DecodingDeleteFiles {
    /// Take `delete_file` in. Returns its id.
    pub(super) fn insert(&self, delete_file: DecodingDeleteFile) -> usize {
        let mut delete_files = self.delete_files.write().unwrap();
        delete_files.push(Some(Arc::new(delete_file)));
        delete_files.len() - 1
    }

    /// The delete file of `id`.
    pub(super) fn get(&self, id: usize) -> Arc<DecodingDeleteFile> {
        self.delete_files.read().unwrap()[id]
            .clone()
            .expect("a delete file with a row left to collect is still being decoded")
    }

    /// Let go of the delete file of `id`.
    pub(super) fn remove(&self, id: usize) {
        let removed = self.delete_files.write().unwrap()[id].take();
        // What the delete file held is freed with the lock given back.
        drop(removed);
    }
}
