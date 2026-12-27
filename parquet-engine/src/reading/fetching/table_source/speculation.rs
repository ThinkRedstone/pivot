//! The throttle on a Top-N scan's claims while its boundary converges: the
//! allowance on outstanding claims, and the slots of it a claim holds.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The allowance on outstanding claims while the boundary has not yet proven
/// it can prune (see [`ScanQueues::acquire_speculation_ticket`]). The
/// floor stays flat until admissions outgrow it: letting the allowance rise
/// from the very first admission instead widens the pre-convergence window,
/// measured as a heavy tail on gated scans (occasional runs admit several
/// times the floor before the boundary catches up).
///
/// [`ScanQueues::acquire_speculation_ticket`]:
///     super::scan_queues::ScanQueues::acquire_speculation_ticket
pub(super) const SPECULATION_ALLOWANCE_FLOOR: usize = 16;

/// Shared state for throttling a Top-N scan's claims while its boundary
/// converges.
///
/// A Top-N scan's dynamic boundary starts empty and only *tightens* as the
/// operator consumes rows, so every claim admitted early is judged by a
/// boundary weaker than the one a moment later - and a claim is a read that
/// cannot be retracted. Crucially, a boundary that has a value is not yet a
/// boundary worth trusting: the first published value comes from whichever
/// batch happened to consume first, and letting the whole pool claim the
/// entire scan the instant one appears prunes against that lottery ticket
/// (sometimes near-optimal, sometimes keeping half the table).
///
/// The gate therefore never "opens": every claim holds a ticket, capped by an
/// allowance on *outstanding* claims (claimed but not yet fully decoded,
/// tracked by the scan's shared counter). Row groups are handed out
/// most-promising-first, so the throttled front claims are exactly the ones
/// the boundary needs to converge, and each admitted round tightens it before
/// deeper row groups are judged. Once the boundary is tight enough to prune
/// the next row group, the sorted order means the entire remaining queue
/// prunes too - pruned claims release their ticket immediately, so draining
/// the tail is a cheap stats check per row group, not a read. A boundary that
/// never arms (or a scan the boundary cannot prune) converges to an
/// unthrottled scan through the allowance ramp (see
/// [`ScanQueues::acquire_speculation_ticket`]).
///
/// A file whose deleted positions are still to be read holds one slot of the
/// allowance from its claim until its row groups are queued, so the scan asks
/// for the positions of no more files than it may claim row groups.
///
/// [`ScanQueues::acquire_speculation_ticket`]:
///     super::scan_queues::ScanQueues::acquire_speculation_ticket
pub struct SpeculationGate {
    /// Row groups claimed but not yet fully decoded, scan-wide (incremented on
    /// claim here, decremented as each row group's last decode range is
    /// decoded, or when it is pruned).
    pub(super) outstanding: Arc<AtomicUsize>,
    /// Claims admitted so far. Every admitted claim raises the allowance on
    /// outstanding claims (half this count, floored at
    /// [`SPECULATION_ALLOWANCE_FLOOR`]); pruned claims don't, which is what
    /// keeps a converged scan at the floor while the ramp opens unprunable
    /// scans geometrically.
    pub(super) admitted_claims: AtomicUsize,
}

/// A reserved slot in the speculation allowance, held from queue pop to claim
/// admission (see [`ScanQueues::acquire_speculation_ticket`]). Dropping
/// the ticket releases the reservation, so every claim path that produces no
/// row group gives its slot back without further ceremony.
///
/// [`ScanQueues::acquire_speculation_ticket`]:
///     super::scan_queues::ScanQueues::acquire_speculation_ticket
pub(super) enum SpeculationTicket<'a> {
    /// The scan is not throttled (no Top-N boundary): claims need no
    /// reservation.
    Unthrottled,
    /// A claim's reservation in the speculation allowance.
    Reserved(&'a Arc<SpeculationGate>),
}

impl Drop for SpeculationTicket<'_> {
    fn drop(&mut self) {
        if let SpeculationTicket::Reserved(gate) = self {
            gate.outstanding.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl SpeculationTicket<'_> {
    /// Hand the reservation over to the claimed row group: it becomes the
    /// claim's outstanding count, released when the row group is decoded
    /// instead of by drop.
    pub(super) fn transfer_to_row_group(self) {
        std::mem::forget(self);
    }

    /// Keep the reservation for as long as a claimed file's deleted
    /// positions are on their way.
    pub(super) fn hold_for_file(self) -> Option<SpeculationReservation> {
        let reservation = match &self {
            SpeculationTicket::Unthrottled => None,
            SpeculationTicket::Reserved(gate) => Some(SpeculationReservation(Arc::clone(gate))),
        };
        std::mem::forget(self);
        reservation
    }
}

/// A slot of the speculation allowance held past the claim that reserved it.
/// Dropping it gives the slot back.
pub(super) struct SpeculationReservation(Arc<SpeculationGate>);

impl Drop for SpeculationReservation {
    fn drop(&mut self) {
        self.0.outstanding.fetch_sub(1, Ordering::Relaxed);
    }
}
