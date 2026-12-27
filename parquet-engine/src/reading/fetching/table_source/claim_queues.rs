//! The queues a table scan's workers claim from: one filled before any
//! worker claims, one the workers push to as they claim (an [`Injector`]),
//! and the queues of both kinds that the NUMA nodes have in a source of the
//! scan's work.

use super::claims::PlannedItem;
use crate::types::metadata::QueryRowGroupMetadata;
use crossbeam_deque::Injector;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A planned queue per NUMA node.
type NodeQueues<T> = Vec<PrefilledQueue<T>>;

/// A queue a scan's workers claim from.
pub(super) trait ClaimQueue<T> {
    fn is_empty(&self) -> bool;

    /// One attempt to take an item: `None` when the queue is empty or
    /// another worker was at it.
    fn try_take(&self) -> Option<T>;
}

/// A queue filled before any worker claims from it, which hands its items
/// out in the order it was filled in.
///
/// A claim is one add to the index the next claim takes: no other claim
/// defeats it, and it writes that index alone of what the queue's workers
/// share. A
/// scan whose filter prunes most of its row groups takes each of them off a
/// queue, on every worker it prunes on, so what a claim costs here is most
/// of what such a row group costs.
pub(super) struct PrefilledQueue<T> {
    items: Box<[T]>,
    next_index: NextItemIndex,
}

/// The index of the item the next claim of a [`PrefilledQueue`] takes, past the
/// last item once every one is claimed: each claim that found none left
/// advanced it too. Every worker at the queue writes it, so it has cache
/// lines to itself.
#[repr(align(128))]
struct NextItemIndex(AtomicUsize);

impl<T> PrefilledQueue<T> {
    pub(super) fn new(items: Vec<T>) -> Self {
        Self {
            items: items.into(),
            next_index: NextItemIndex(AtomicUsize::new(0)),
        }
    }
}

impl<T: Copy> ClaimQueue<T> for PrefilledQueue<T> {
    fn is_empty(&self) -> bool {
        self.next_index.0.load(Ordering::Relaxed) >= self.items.len()
    }

    fn try_take(&self) -> Option<T> {
        let item_index = self.next_index.0.fetch_add(1, Ordering::Relaxed);
        self.items.get(item_index).copied()
    }
}

/// The queue a scan's workers push to as well as claim from.
impl<T> ClaimQueue<T> for Injector<T> {
    fn is_empty(&self) -> bool {
        Injector::is_empty(self)
    }

    fn try_take(&self) -> Option<T> {
        self.steal().success()
    }
}

/// One of the two sources of work a scan plans when it starts: what is
/// expected to be in memory, or what is expected to need a read. It has a
/// planned queue for each NUMA node, and a scan with a data file awaiting
/// deletes has a queue of row groups with pinned deletes for each too.
pub(super) struct SourceQueues {
    /// What the scan queued for each node when it started, in the order the
    /// scan claims it: row groups with no deletes, and data files awaiting
    /// deletes, a data file standing where the first of its row groups does.
    pub(super) planned: NodeQueues<PlannedItem>,
    /// Row groups of a data file whose deletes are at hand, each holding
    /// its data file's deleted rows when one falls in it, pinned while it
    /// waits. Claimed before what is planned, so the pin is short. The
    /// scan's workers push to these queues as well as claim from them.
    ///
    /// One queue for each NUMA node, and none for a scan with no data file
    /// whose deleted positions are still to be read: it queues no such row
    /// group.
    pub(super) row_groups_with_pinned_deletes: Vec<Injector<QueryRowGroupMetadata>>,
}

impl SourceQueues {
    /// How many NUMA nodes the source has queues for.
    pub(super) fn count_nodes(&self) -> usize {
        self.planned.len()
    }

    /// The queue of row groups with pinned deletes of `node`: `None` for a
    /// scan with no data file whose deleted positions are still to be read,
    /// which has no such queue.
    pub(super) fn find_pinned_deletes_queue(
        &self,
        node: usize,
    ) -> Option<&Injector<QueryRowGroupMetadata>> {
        let queues = &self.row_groups_with_pinned_deletes;
        (!queues.is_empty()).then(|| &queues[node])
    }

    /// Queue `row_group`, one of a data file whose deletes are at hand, for
    /// the workers of `node`.
    pub(super) fn push_row_group_with_pinned_deletes(
        &self,
        node: usize,
        row_group: QueryRowGroupMetadata,
    ) {
        let queue = self.find_pinned_deletes_queue(node);
        queue
            .expect("a scan that queues a row group with pinned deletes has a queue for them")
            .push(row_group);
    }

    /// Whether `node` has a row group with pinned deletes to claim for now.
    pub(super) fn has_row_groups_with_pinned_deletes_at(&self, node: usize) -> bool {
        let queue = self.find_pinned_deletes_queue(node);
        queue.is_some_and(|queue| !queue.is_empty())
    }

    /// Whether no node has a planned item left to claim.
    pub(super) fn is_planned_empty(&self) -> bool {
        self.planned.iter().all(|queue| queue.is_empty())
    }

    /// Whether no node has a row group with pinned deletes to claim for now.
    pub(super) fn is_pinned_deletes_queue_empty(&self) -> bool {
        self.row_groups_with_pinned_deletes
            .iter()
            .all(|queue| queue.is_empty())
    }

    /// Whether `node` has nothing to claim for now, planned or with pinned
    /// deletes.
    pub(super) fn is_empty_at(&self, node: usize) -> bool {
        self.planned[node].is_empty() && !self.has_row_groups_with_pinned_deletes_at(node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefilled_queue_hands_out_its_items_in_the_order_it_was_filled_in() {
        let queue = PrefilledQueue::new(vec![7, 3, 5]);

        let claimed: Vec<usize> = std::iter::from_fn(|| queue.try_take()).collect();

        assert_eq!(claimed, vec![7, 3, 5]);
        assert!(queue.is_empty());
    }

    #[test]
    fn a_prefilled_queue_hands_out_once_each_item_that_workers_claim_at_the_same_time() {
        let queue = PrefilledQueue::new((0..2000).collect());

        let mut claimed: Vec<usize> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| std::iter::from_fn(|| queue.try_take()).collect()))
                .collect();
            let claimed_by_each = workers.into_iter().map(|worker| worker.join().unwrap());
            claimed_by_each
                .flat_map(|claimed: Vec<usize>| claimed)
                .collect()
        });

        claimed.sort_unstable();
        assert_eq!(claimed, (0..2000).collect::<Vec<usize>>());
    }
}
