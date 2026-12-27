//! What a table scan queues and what its workers claim of it: a row group, or
//! a data file whose deleted positions are still to be read, with the row
//! groups that wait for them.

use super::scan_queues::ScanQueues;
use super::speculation::{SpeculationReservation, SpeculationTicket};
use crate::reading::deleted_positions::DeletedRowsKey;
use crate::types::deletes::DataFileDeletes;
use crate::types::metadata::QueryRowGroupMetadata;
use dispatch::io::{OpenFile, ReadAheadCharge};
use std::sync::Arc;

/// A data file whose deleted positions are still to be read, as it
/// waits in a planned queue: its row groups a scan may read, which wait for
/// the positions, are held as their indices in the table.
pub(super) struct PlannedDataFile {
    pub(super) deletes: Arc<DataFileDeletes>,
    /// The data file's row groups, in the order the scan claims them.
    pub(super) row_group_indices: Vec<usize>,
    /// What the cache of deleted rows seemed to keep the data file's deleted
    /// rows by when the scan's queues were filled, for a data file that
    /// waits in what is expected to be in memory: the fetcher of the worker
    /// that claims it takes the rows by it. `None` for a data file that
    /// waits in the expected reads.
    pub(super) cached_rows_key: Option<DeletedRowsKey>,
}

/// A data file whose deleted positions are still to be read, with
/// the row groups of it the scan's filter did not prune, which wait for a
/// read of them. Whoever takes it off a queue reads the positions for those
/// row groups.
pub struct DataFileAwaitingDeletes {
    deletes: Arc<DataFileDeletes>,
    /// The row groups, in the order the scan claims them.
    pub(super) row_groups: Vec<QueryRowGroupMetadata>,
    /// The data file's place in a Top-N scan's allowance of outstanding
    /// claims, held until its row groups are queued with its deleted rows.
    pub(super) reservation: Option<SpeculationReservation>,
    /// What the data file counts against the read-ahead budget of the worker
    /// that reads its deletes, held until its row groups are queued. `None`
    /// until a fetcher asks for its deletes.
    pub(super) read_ahead_charge: Option<ReadAheadCharge>,
    /// The data file's index among the scan's
    /// [planned data files](ScanQueues::planned_data_files).
    pub(super) file_index: usize,
}

impl DataFileAwaitingDeletes {
    pub fn deletes(&self) -> &Arc<DataFileDeletes> {
        &self.deletes
    }

    pub fn row_groups(&self) -> &[QueryRowGroupMetadata] {
        &self.row_groups
    }

    /// The data file, as the caches identify it.
    pub fn open_file(&self) -> &OpenFile {
        let row_group = self.row_groups.first();
        let row_group = row_group.expect("a file is claimed with a row group left to read");
        &row_group.get_metadata().open_file
    }

    /// How many rows the data file stores, deleted ones included.
    pub fn get_file_row_count(&self) -> u64 {
        let row_group = self.row_groups.first();
        let row_group = row_group.expect("a file is claimed with a row group left to read");
        row_group.get_metadata().file_row_count
    }

    /// Hold `read_ahead_charge`, what the data file counts against the
    /// read-ahead budget of the worker that reads its deletes, until its row
    /// groups are queued.
    pub(crate) fn hold_read_ahead_charge(&mut self, read_ahead_charge: ReadAheadCharge) {
        assert!(
            self.read_ahead_charge.is_none(),
            "a data file's deletes are charged once"
        );
        self.read_ahead_charge = Some(read_ahead_charge);
    }
}

/// A data file claimed off a queue with the row groups the scan's filter
/// left it, before the metadata they are read through is built.
///
/// One dropped unbuilt, as an operator that gave up its work drops what it
/// claims, counts the data file's row groups off the scan's: nothing reads
/// their deleted positions and no worker waits for them. The data file's
/// slot of a Top-N scan's allowance goes back with it.
struct ClaimedDataFile {
    queues: Arc<ScanQueues>,
    /// The data file's index among the scan's
    /// [planned data files](ScanQueues::planned_data_files).
    file_index: usize,
    /// The indices in the table of the row groups the filter left the data
    /// file, in the order the scan claims them, until a fetcher builds them.
    row_group_indices: Vec<usize>,
    /// The data file's slot of a Top-N scan's allowance of outstanding
    /// claims.
    reservation: Option<SpeculationReservation>,
}

impl ClaimedDataFile {
    /// The data file with the metadata of its row groups, built on the
    /// calling worker.
    fn build(mut self) -> DataFileAwaitingDeletes {
        // The row groups leave with the built data file, so the drop counts
        // none.
        let row_group_indices = std::mem::take(&mut self.row_group_indices);
        let planned_data_file = &self.queues.planned_data_files[self.file_index];
        DataFileAwaitingDeletes {
            deletes: planned_data_file.deletes.clone(),
            row_groups: row_group_indices
                .into_iter()
                .map(|row_group_index| self.queues.build_claimed_row_group(row_group_index))
                .collect(),
            reservation: self.reservation.take(),
            read_ahead_charge: None,
            file_index: self.file_index,
        }
    }
}

impl Drop for ClaimedDataFile {
    fn drop(&mut self) {
        let row_group_count = self.row_group_indices.len();
        self.queues.note_claimed(row_group_count);
        self.queues.note_deletes_settled(row_group_count);
    }
}

/// What a worker claimed off a scan's queues, as the claim hands it out, with
/// nothing built: the fetcher that takes it builds the metadata its row
/// groups are read through (see [`FetcherInput`]). A claim dropped untaken,
/// as an operator that gave up its work drops what it claims, builds none.
pub struct ScanClaim(ClaimKind);

enum ClaimKind {
    /// The row group at `index` of the table, which waits for no deleted
    /// position, with the queues of its scan: they hold what its metadata is
    /// built from.
    RowGroup {
        queues: Arc<ScanQueues>,
        index: usize,
    },
    /// A row group of a data file whose deleted rows are at hand: it holds
    /// them, pinned, when one falls in it. Its metadata was built with the
    /// data file's.
    RowGroupWithPinnedDeletes(QueryRowGroupMetadata),
    /// A data file whose deleted positions its row groups wait for.
    DataFileAwaitingDeletes(ClaimedDataFile),
}

impl ScanClaim {
    /// Claim `next`, taken off a planned queue of `queues`, for a worker of
    /// `node`: `None` (and the ticket released) when the row-group filter
    /// [prunes](ScanQueues::prune) the row group, or every row group of the
    /// file. A row group is [admitted](ScanQueues::admit_claim); a file
    /// keeps the ticket's slot of the allowance until its row groups are
    /// queued.
    pub(super) fn admit_planned(
        queues: &Arc<ScanQueues>,
        next: PlannedItem,
        ticket: SpeculationTicket<'_>,
        node: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<Self> {
        let claimed = match next {
            PlannedItem::RowGroup(index) => {
                queues.note_claimed(1);
                if queues.prune(&queues.table.row_groups[index], custom_stat_sender) {
                    return None;
                }
                queues.admit_claim(ticket, node);
                ClaimKind::RowGroup {
                    queues: queues.clone(),
                    index,
                }
            }
            PlannedItem::DataFileAwaitingDeletes(file_index) => {
                let row_group_indices =
                    queues.prune_claimed_file(file_index, custom_stat_sender)?;
                ClaimKind::DataFileAwaitingDeletes(ClaimedDataFile {
                    queues: queues.clone(),
                    file_index,
                    row_group_indices,
                    reservation: ticket.hold_for_file(),
                })
            }
        };
        Some(Self(claimed))
    }

    /// Claim a row group with pinned deletes for a worker of `node` (see
    /// [`ScanQueues::admit_row_group_with_pinned_deletes_unless_pruned`]).
    pub(super) fn admit_row_group_with_pinned_deletes(
        queues: &ScanQueues,
        row_group: QueryRowGroupMetadata,
        ticket: SpeculationTicket<'_>,
        node: usize,
        custom_stat_sender: &dispatch::CustomStatSender,
    ) -> Option<Self> {
        let row_group = queues.admit_row_group_with_pinned_deletes_unless_pruned(
            row_group,
            ticket,
            node,
            custom_stat_sender,
        )?;
        Some(Self(ClaimKind::RowGroupWithPinnedDeletes(row_group)))
    }
}

/// What a fetcher takes, off its input channel or off what is expected to
/// need a read, with the metadata its row groups are read through.
pub enum FetcherInput {
    /// A row group whose projected column chunks are fetched.
    RowGroup(QueryRowGroupMetadata),
    /// A data file whose deleted positions its row groups wait for.
    DataFileAwaitingDeletes(DataFileAwaitingDeletes),
}

impl From<QueryRowGroupMetadata> for FetcherInput {
    fn from(row_group: QueryRowGroupMetadata) -> Self {
        Self::RowGroup(row_group)
    }
}

impl From<ScanClaim> for FetcherInput {
    /// Build, on the calling worker, the metadata the claimed row groups
    /// are read through. A row group whose live rows are counted emits that
    /// many with none of its file's deleted positions read.
    fn from(claim: ScanClaim) -> Self {
        match claim.0 {
            ClaimKind::RowGroup { queues, index } => {
                Self::RowGroup(queues.build_claimed_row_group(index))
            }
            ClaimKind::RowGroupWithPinnedDeletes(row_group) => Self::RowGroup(row_group),
            ClaimKind::DataFileAwaitingDeletes(data_file) => {
                Self::DataFileAwaitingDeletes(data_file.build())
            }
        }
    }
}

/// What waits in a planned queue (see [`SourceQueues`]).
///
/// [`SourceQueues`]: super::claim_queues::SourceQueues
#[derive(Clone, Copy)]
pub(super) enum PlannedItem {
    /// The row group at this index of the table, which waits for no deleted
    /// position.
    RowGroup(usize),
    /// The data file at this index of the scan's
    /// [planned data files](ScanQueues::planned_data_files), whose deleted
    /// positions its row groups wait for.
    DataFileAwaitingDeletes(usize),
}
