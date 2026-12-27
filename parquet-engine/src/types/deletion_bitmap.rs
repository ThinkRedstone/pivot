//! The rows deleted from a data file, by position in the file
//! ([`DeletionBitmap`]).
//!
//! A scan asks three things of a file's deleted rows, all over a range of
//! positions: whether any is deleted, how many are, and which rows are left
//! live, as a bit per row for the decoder.
//!
//! The positions are a 64-bit roaring bitmap in the portable format, read
//! from the bytes it is stored in: nothing is decoded into another form. So
//! a file's deleted rows cost what its deleted positions take in that form,
//! not a bit per row.
//!
//! The format is the number of 32-bit bitmaps, then each one after the high
//! 32 bits of its positions, ascending. A 32-bit bitmap is a list of
//! containers of the positions sharing their high 16 bits: an array of
//! positions, a bitmap of 65536 bits, or a list of runs.
//!
//! The bytes a bitmap is read from are held in pieces, the slabs the cache
//! of deleted rows keeps them in (see [`crate::reading::deleted_positions`]),
//! and whoever writes them there lays them out so that the positions, words
//! or runs of a container lie in one piece. Reading a bitmap walks the bytes
//! once, front to back, and lists where each container's are, an entry per
//! 65536 positions that hold a deleted one, kept on the heap. A question
//! about a range of positions is answered from the containers the range
//! reaches: one wholly inside it by its count alone, the others by their
//! bytes where they are.
//!
//! A bitmap a table format stores, as a read hands its bytes back, is cut
//! wherever the read's pieces end. It is checked where it is
//! ([`CheckedRoaringBitmap`]), read front to back, and no position is read
//! from it there: a scan copies it into the cache of deleted rows, laid out
//! as above, and reads the copy.
//!
//! What is checked of the bytes is their framing: that the bitmaps and the
//! containers ascend and end where the bytes do. The positions within a
//! container are taken to ascend, and a container to hold as many as it
//! says, as the format has its writer store them.

use crate::types::deletion_bitmap_builder::DeletionBitmapBuilder;
use arrow_buffer::{BooleanBuffer, Buffer};
use bytes::Bytes;
use dispatch::memory::{MultiBufferReader, ReaderPosition};
use std::borrow::Cow;
use std::ops::Range;

pub(crate) const WORD_BITS: u64 = u64::BITS as u64;
/// How many positions share a container.
pub(crate) const CONTAINER_POSITIONS: u64 = 1 << 16;
pub(crate) const WORDS_PER_CONTAINER: u64 = CONTAINER_POSITIONS / WORD_BITS;
/// How many containers share a 32-bit bitmap.
pub(crate) const CONTAINERS_PER_BITMAP: u64 = 1 << 16;
/// The cookie of a 32-bit bitmap with run containers; its high 16 bits hold
/// the container count less one.
pub(crate) const COOKIE_WITH_RUNS: u32 = 12347;
/// The cookie of a 32-bit bitmap without run containers.
pub(crate) const COOKIE_WITHOUT_RUNS: u32 = 12346;
/// A bitmap with runs writes container offsets only from this many
/// containers on.
pub(crate) const OFFSETS_FROM_CONTAINERS: usize = 4;
/// A container of more positions than this is a bitmap container.
pub(crate) const ARRAY_CONTAINER_MAX: usize = 4096;
pub(crate) const BITMAP_CONTAINER_BYTES: usize = 8192;

/// A position a table format names as deleted that no row of the data file
/// has.
#[derive(Debug, thiserror::Error)]
#[error("position {position} is deleted from a data file of {row_count} rows")]
pub struct PositionOutsideFile {
    pub position: i128,
    pub row_count: u64,
}

/// Bytes that are no roaring bitmap of a data file's deleted positions.
#[derive(Debug, thiserror::Error)]
pub enum DeletionBitmapError {
    #[error("{0}")]
    Malformed(String),
    #[error(transparent)]
    OutsideFile(#[from] PositionOutsideFile),
}

fn refuse_malformed<T>(message: String) -> Result<T, DeletionBitmapError> {
    Err(DeletionBitmapError::Malformed(message))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContainerKind {
    /// 16-bit positions, ascending.
    Array,
    /// 65536 bits as 64-bit little-endian words.
    Bitmap,
    /// Pairs of a 16-bit first position and a 16-bit length less one,
    /// ascending.
    Runs,
}

/// One container of a bitmap: the deleted positions among
/// `first_position..first_position + 65536`.
#[derive(Clone, Debug)]
struct Container {
    first_position: u64,
    kind: ContainerKind,
    cardinality: u32,
    /// The piece of the bitmap's bytes its positions, words or runs are in,
    /// all of them.
    piece: u32,
    /// Where they are in that piece.
    values: Range<u32>,
}

/// A container as reading a bitmap's bytes front to back finds it.
struct FoundContainer {
    first_position: u64,
    kind: ContainerKind,
    cardinality: u32,
    /// Where its positions, words or runs start: the piece and the byte of
    /// it.
    values_start: ReaderPosition,
    /// Where they start among the bitmap's bytes.
    values_offset: usize,
    values_len: usize,
}

/// A range of one container's positions, as offsets from its first.
#[derive(Clone, Copy)]
struct Reach {
    start: u32,
    end: u32,
}

impl Reach {
    /// Whether it starts at the container's first position: no position of
    /// the container comes before it.
    fn starts_container(self) -> bool {
        self.start == 0
    }

    /// Whether it ends past the container's last position: every position
    /// of the container is short of its end.
    fn ends_container(self) -> bool {
        self.end as u64 == CONTAINER_POSITIONS
    }

    fn is_whole(self) -> bool {
        self.starts_container() && self.ends_container()
    }
}

impl Container {
    /// The position past this container's last, short of it by one for the
    /// container of the highest positions there are.
    fn compute_end_position(&self) -> u64 {
        self.first_position.saturating_add(CONTAINER_POSITIONS)
    }

    /// The part of `positions`, which reach this container, that its
    /// positions cover.
    fn find_reach_of(&self, positions: &Range<u64>) -> Reach {
        let start = positions.start.max(self.first_position) - self.first_position;
        let end = positions.end.min(self.compute_end_position()) - self.first_position;
        Reach {
            start: start as u32,
            end: end as u32,
        }
    }
}

/// A value of an array container, as an offset.
fn read_value(value: &[u8; 2]) -> u32 {
    u16::from_le_bytes(*value) as u32
}

/// The values of an array container from the first at or past the start of
/// `reach` on, where a search of values that ascend finds it: every value,
/// with no search, where `reach` starts the container.
fn skip_values_before_reach(bytes: &[u8], reach: Reach) -> &[[u8; 2]] {
    let values = bytes.as_chunks::<2>().0;
    if reach.starts_container() {
        return values;
    }
    &values[values.partition_point(|value| read_value(value) < reach.start)..]
}

/// The values of an array container within `reach`, where a search of
/// values that ascend finds them: up to the last, with no search, where
/// `reach` ends the container.
fn view_reached_values(bytes: &[u8], reach: Reach) -> &[[u8; 2]] {
    let values = skip_values_before_reach(bytes, reach);
    if reach.ends_container() {
        return values;
    }
    &values[..values.partition_point(|value| read_value(value) < reach.end)]
}

/// Whether an array container holds a value within `reach`: the first one
/// at or past the start of `reach` is short of its end.
fn holds_value_in(bytes: &[u8], reach: Reach) -> bool {
    skip_values_before_reach(bytes, reach)
        .first()
        .is_some_and(|value| read_value(value) < reach.end)
}

/// The values of an array container within `reach`, as offsets. Of values
/// that do not ascend, against the format, the search may find some outside
/// `reach`, which are passed over.
fn list_reached_values(bytes: &[u8], reach: Reach) -> impl Iterator<Item = u32> + '_ {
    view_reached_values(bytes, reach)
        .iter()
        .map(read_value)
        .filter(move |value| (reach.start..reach.end).contains(value))
}

/// A run of a run container, as the offsets of its positions.
fn read_run(run: &[u8; 4]) -> Range<u32> {
    let start = u16::from_le_bytes([run[0], run[1]]) as u32;
    let length = u16::from_le_bytes([run[2], run[3]]) as u32 + 1;
    start..start + length
}

/// The runs of a run container, each as the offsets of its positions.
fn list_runs(bytes: &[u8]) -> impl DoubleEndedIterator<Item = Range<u32>> + '_ {
    bytes.as_chunks::<4>().0.iter().map(read_run)
}

/// The runs of a run container from the first that ends past the start of
/// `reach` on, where a search of runs that ascend finds it: every run, with
/// no search, where `reach` starts the container.
fn skip_runs_before_reach(bytes: &[u8], reach: Reach) -> &[[u8; 4]] {
    let runs = bytes.as_chunks::<4>().0;
    if reach.starts_container() {
        return runs;
    }
    &runs[runs.partition_point(|run| read_run(run).end <= reach.start)..]
}

/// The runs of a run container that hold a position within `reach`, where a
/// search of runs that ascend finds them: up to the first that starts at or
/// past the end of `reach`, or to the last, with no search, where `reach`
/// ends the container.
fn view_reached_runs(bytes: &[u8], reach: Reach) -> &[[u8; 4]] {
    let runs = skip_runs_before_reach(bytes, reach);
    if reach.ends_container() {
        return runs;
    }
    &runs[..runs.partition_point(|run| read_run(run).start < reach.end)]
}

/// Whether a run container holds a position within `reach`: the first run
/// that ends past the start of `reach` starts short of its end.
fn holds_run_in(bytes: &[u8], reach: Reach) -> bool {
    skip_runs_before_reach(bytes, reach)
        .first()
        .is_some_and(|run| read_run(run).start < reach.end)
}

/// The part of each run of a run container within `reach`. Of runs that do
/// not ascend, against the format, the search may find some outside `reach`,
/// which are passed over.
fn list_reached_runs(bytes: &[u8], reach: Reach) -> impl Iterator<Item = Range<u32>> + '_ {
    view_reached_runs(bytes, reach)
        .iter()
        .map(read_run)
        .map(move |run| run.start.max(reach.start)..run.end.min(reach.end))
        .filter(|run| run.start < run.end)
}

/// Word `index` of a bitmap container.
fn load_container_word(bytes: &[u8], index: usize) -> u64 {
    let word = &bytes[index * 8..index * 8 + 8];
    u64::from_le_bytes(word.try_into().expect("a whole word"))
}

/// The words of a bitmap container that `reach` touches, each under its
/// index with the bits outside `reach` cleared.
fn list_reached_words(bytes: &[u8], reach: Reach) -> impl Iterator<Item = (usize, u64)> + '_ {
    let bits = WORD_BITS as u32;
    let first = (reach.start / bits) as usize;
    let last = (reach.end.div_ceil(bits) as usize).saturating_sub(1);
    let words = if reach.end > reach.start {
        first..last + 1
    } else {
        0..0
    };
    words.map(move |index| {
        let mut word = load_container_word(bytes, index);
        if index == first {
            word &= u64::MAX << (reach.start % bits);
        }
        if index == last && !reach.end.is_multiple_of(bits) {
            word &= u64::MAX >> (bits - reach.end % bits);
        }
        (index, word)
    })
}

/// The first and the last word of a bitmap container that `reach`, which
/// holds a position, touches, each under its index with the bits outside
/// `reach` cleared: one word where `reach` touches no other.
fn list_edge_words(bytes: &[u8], reach: Reach) -> impl Iterator<Item = (usize, u64)> + '_ {
    let (first, last) = find_edge_words(reach);
    [first, last]
        .into_iter()
        .take(1 + usize::from(last != first))
        .flat_map(move |edge| list_reached_words(bytes, clip_reach_to_word(reach, edge)))
}

/// The bytes of the words of a bitmap container between the first and the
/// last that `reach`, which holds a position, touches: every bit of them is
/// within `reach`.
fn view_inner_words(bytes: &[u8], reach: Reach) -> &[[u8; 8]] {
    let (first, last) = find_edge_words(reach);
    if last <= first + 1 {
        return &[];
    }
    bytes[(first + 1) * 8..last * 8].as_chunks::<8>().0
}

/// The indices of the first and the last word of a bitmap container that
/// `reach`, which holds a position, touches.
fn find_edge_words(reach: Reach) -> (usize, usize) {
    let bits = WORD_BITS as u32;
    (
        (reach.start / bits) as usize,
        ((reach.end - 1) / bits) as usize,
    )
}

/// How many bits a bitmap container's `bytes` set within `reach`.
fn count_bits_of_words(bytes: &[u8], reach: Reach) -> u64 {
    if reach.start >= reach.end {
        return 0;
    }
    let count_bits = |word: u64| word.count_ones() as u64;
    let in_edge_words: u64 = list_edge_words(bytes, reach)
        .map(|(_, word)| count_bits(word))
        .sum();
    let in_inner_words: u64 = view_inner_words(bytes, reach)
        .iter()
        .map(|word| count_bits(u64::from_le_bytes(*word)))
        .sum();
    in_edge_words + in_inner_words
}

/// Whether a bitmap container's `bytes` set a bit within `reach`.
fn holds_bit_in(bytes: &[u8], reach: Reach) -> bool {
    if reach.start >= reach.end {
        return false;
    }
    list_edge_words(bytes, reach).any(|(_, word)| word != 0)
        || view_inner_words(bytes, reach)
            .iter()
            .any(|word| *word != [0; 8])
}

/// Clear bits `bits` of `words`.
fn clear_bit_range(words: &mut [u64], bits: Range<usize>) {
    let mut bit = bits.start;
    while bit < bits.end {
        let in_word = bit % WORD_BITS as usize;
        let run = (WORD_BITS as usize - in_word).min(bits.end - bit);
        let mask = if run == WORD_BITS as usize {
            u64::MAX
        } else {
            ((1u64 << run) - 1) << in_word
        };
        words[bit / WORD_BITS as usize] &= !mask;
        bit += run;
    }
}

/// Clear in `live` the bits a bitmap container's `bytes` set within `reach`:
/// bit `offset + first_bit` for position `offset` of the container, which is
/// never negative for a position within `reach`.
fn clear_bits_of_words(live: &mut [u64], bytes: &[u8], reach: Reach, first_bit: i64) {
    if reach.start >= reach.end {
        return;
    }
    // The first and last words `reach` touches may reach outside it, and
    // are cleared a masked word at a time.
    for (index, word) in list_edge_words(bytes, reach) {
        clear_bits_of_word(live, word, index as i64 * WORD_BITS as i64 + first_bit);
    }
    let inner = view_inner_words(bytes, reach);
    if inner.is_empty() {
        return;
    }
    // The words between lie wholly within `reach`, and all go to `live` at
    // the same shift.
    let (first, _) = find_edge_words(reach);
    let bit = ((first + 1) as i64 * WORD_BITS as i64 + first_bit) as usize;
    let (into, shift) = (bit / WORD_BITS as usize, bit % WORD_BITS as usize);
    if shift == 0 {
        for (live, word) in live[into..into + inner.len()].iter_mut().zip(inner) {
            *live &= !u64::from_le_bytes(*word);
        }
        return;
    }
    let mut carried = 0;
    for (live, word) in live[into..into + inner.len()].iter_mut().zip(inner) {
        let word = u64::from_le_bytes(*word);
        *live &= !(word << shift | carried);
        carried = word >> (WORD_BITS as usize - shift);
    }
    // The last word of `reach` follows, so `live` has a word for the carry.
    live[into + inner.len()] &= !carried;
}

/// The part of `reach` within word `index` of a bitmap container.
fn clip_reach_to_word(reach: Reach, index: usize) -> Reach {
    let word_start = index as u32 * WORD_BITS as u32;
    Reach {
        start: reach.start.max(word_start),
        end: reach.end.min(word_start + WORD_BITS as u32),
    }
}

/// Clear in `live` the bits `word` sets, its lowest bit being bit `bit` of
/// `live`. A word reaching back before the first bit holds no set bit
/// there.
fn clear_bits_of_word(live: &mut [u64], word: u64, bit: i64) {
    if word == 0 {
        return;
    }
    let (bit, word) = if bit < 0 {
        (0, word >> (-bit) as u32)
    } else {
        (bit as usize, word)
    };
    let (into, shift) = (bit / WORD_BITS as usize, bit % WORD_BITS as usize);
    live[into] &= !(word << shift);
    if shift != 0 && word >> (WORD_BITS as usize - shift) != 0 {
        live[into + 1] &= !(word >> (WORD_BITS as usize - shift));
    }
}

/// The highest position a container of `kind` holds in `values`, as an
/// offset from its first: `None` for a container that holds none.
fn find_last_value(kind: ContainerKind, values: &[u8]) -> Option<u64> {
    match kind {
        ContainerKind::Array => values
            .as_chunks::<2>()
            .0
            .last()
            .map(|value| u16::from_le_bytes(*value) as u64),
        ContainerKind::Runs => list_runs(values).next_back().map(|run| run.end as u64 - 1),
        ContainerKind::Bitmap => (0..WORDS_PER_CONTAINER as usize)
            .rev()
            .map(|index| (index, load_container_word(values, index)))
            .find(|(_, word)| *word != 0)
            .map(|(index, word)| {
                index as u64 * WORD_BITS + (WORD_BITS - 1 - word.leading_zeros() as u64)
            }),
    }
}

/// A 64-bit roaring bitmap of a data file's deleted positions, in the bytes a
/// table format stores it as, held as a read handed them back and checked to
/// be one. No position is read from it: a scan copies it into the cache of
/// deleted rows, where a [`DeletionBitmap`] reads it.
///
/// Holding it holds the bytes: the slots of the cache the read went through.
pub struct CheckedRoaringBitmap {
    /// The bitmap's bytes, in order, cut wherever the read's pieces end.
    pieces: Vec<Bytes>,
    /// Where the positions, words or runs of each container are among the
    /// bytes, ascending.
    container_values: Vec<Range<usize>>,
    deleted_count: u64,
}

impl CheckedRoaringBitmap {
    /// Check that `vector` of `pieces`, the bytes of a read in order, stores
    /// a 64-bit roaring bitmap in the portable format that holds no position
    /// past the rows of a file of `row_count`. The bytes are read front to
    /// back.
    pub fn check(
        pieces: &[Bytes],
        vector: Range<usize>,
        row_count: u64,
    ) -> Result<Self, DeletionBitmapError> {
        let byte_count: usize = pieces.iter().map(Bytes::len).sum();
        if vector.start > vector.end || vector.end > byte_count {
            return refuse_malformed(format!(
                "a bitmap at bytes {vector:?} of the {byte_count} bytes read"
            ));
        }
        let mut position = ReaderPosition::default();
        let mut reader = MultiBufferReader::new(pieces, &mut position);
        reader.skip(vector.start);
        let pieces = reader.copy_out_buffers(vector.len());
        let containers = find_containers(&pieces)?;
        let last = containers.iter().rev().find_map(|container| {
            let values = read_values_of(&pieces, container);
            let offset = find_last_value(container.kind, &values)?;
            Some(container.first_position + offset)
        });
        if let Some(last) = last
            && last >= row_count
        {
            return Err(PositionOutsideFile {
                position: last as i128,
                row_count,
            }
            .into());
        }
        let deleted_count = containers
            .iter()
            .map(|container| container.cardinality as u64);
        let container_values = containers.iter().map(|container| {
            container.values_offset..container.values_offset + container.values_len
        });
        Ok(Self {
            deleted_count: deleted_count.sum(),
            container_values: container_values.collect(),
            pieces,
        })
    }

    /// The bitmap's bytes, in order: bytes a [`DeletionBitmap`] reads as
    /// this bitmap once no container's are cut.
    pub fn get_pieces(&self) -> &[Bytes] {
        &self.pieces
    }

    /// How many bytes the bitmap takes.
    pub(crate) fn count_bytes(&self) -> usize {
        self.pieces.iter().map(Bytes::len).sum()
    }

    /// Where the positions, words or runs of each container are among the
    /// bitmap's bytes, ascending.
    pub(crate) fn list_container_values(&self) -> &[Range<usize>] {
        &self.container_values
    }

    /// How many positions the bitmap deletes, as its containers count them.
    pub(crate) fn count_deleted(&self) -> u64 {
        self.deleted_count
    }
}

/// The positions, words or runs of `container`, which reading `pieces` found:
/// where they are when one piece holds them all, and copied when they cross
/// pieces.
fn read_values_of<'a>(pieces: &'a [Bytes], container: &FoundContainer) -> Cow<'a, [u8]> {
    let start = container.values_start;
    let values = start.offset..start.offset + container.values_len;
    match pieces.get(start.buffer_index) {
        Some(piece) if values.end <= piece.len() => Cow::Borrowed(&piece[values]),
        _ => {
            let mut position = start;
            let mut reader = MultiBufferReader::new(pieces, &mut position);
            Cow::Owned(reader.read_bytes(container.values_len))
        }
    }
}

/// The positions deleted from a data file: a 64-bit roaring bitmap, read
/// where its bytes are. A position past the last one held is not deleted.
///
/// It holds the bytes until it is dropped: its last holder has to drop it on
/// a worker when they are a cache's.
pub struct DeletionBitmap {
    /// The bitmap's bytes, in order, as this engine laid them out: the
    /// positions, words or runs of a container lie in one piece.
    pieces: Vec<Bytes>,
    /// Ascending by their positions.
    containers: Vec<Container>,
}

impl std::fmt::Debug for DeletionBitmap {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let byte_count: usize = self.pieces.iter().map(Bytes::len).sum();
        formatter
            .debug_struct("DeletionBitmap")
            .field("bytes", &byte_count)
            .field("containers", &self.containers.len())
            .finish()
    }
}

impl DeletionBitmap {
    /// The bitmap `pieces` hold between them, in order: a 64-bit roaring
    /// bitmap in the portable format as this engine laid its bytes out, with
    /// the positions, words or runs of each container in one piece.
    pub(crate) fn from_laid_out_pieces(pieces: Vec<Bytes>) -> Self {
        let found = find_containers(&pieces).expect("a bitmap this engine laid out");
        let containers = found.into_iter().map(|found| {
            let start = found.values_start;
            let values = start.offset..start.offset + found.values_len;
            assert!(
                values.end <= pieces[start.buffer_index].len(),
                "a container of a bitmap this engine laid out lies in one piece"
            );
            assert!(
                values.end <= u32::MAX as usize,
                "a piece of a bitmap is shorter than 4 GiB"
            );
            Container {
                first_position: found.first_position,
                kind: found.kind,
                cardinality: found.cardinality,
                piece: start.buffer_index as u32,
                values: values.start as u32..values.end as u32,
            }
        });
        let containers = containers.collect();
        Self { pieces, containers }
    }

    /// The bytes of `container`'s values.
    fn view_values_of(&self, container: &Container) -> &[u8] {
        let values = container.values.start as usize..container.values.end as usize;
        &self.pieces[container.piece as usize][values]
    }

    /// The containers holding positions of `positions`.
    fn find_containers_in(&self, positions: &Range<u64>) -> &[Container] {
        if positions.start >= positions.end {
            return &[];
        }
        let first = self
            .containers
            .partition_point(|container| container.compute_end_position() <= positions.start);
        let past = self
            .containers
            .partition_point(|container| container.first_position < positions.end);
        &self.containers[first..past.max(first)]
    }

    /// Whether any of `positions` is deleted.
    pub fn any_deleted_in(&self, positions: Range<u64>) -> bool {
        self.find_containers_in(&positions)
            .iter()
            .any(|container| self.holds_deleted_in(container, container.find_reach_of(&positions)))
    }

    /// Whether any position of `container` within `reach` is deleted, which
    /// the first one found there says.
    fn holds_deleted_in(&self, container: &Container, reach: Reach) -> bool {
        if reach.is_whole() {
            return container.cardinality > 0;
        }
        let values = self.view_values_of(container);
        match container.kind {
            ContainerKind::Array => holds_value_in(values, reach),
            ContainerKind::Bitmap => holds_bit_in(values, reach),
            ContainerKind::Runs => holds_run_in(values, reach),
        }
    }

    /// How many of `positions` are deleted.
    pub fn count_deleted_in(&self, positions: Range<u64>) -> u64 {
        self.find_containers_in(&positions)
            .iter()
            .map(|container| {
                self.count_in_container(container, container.find_reach_of(&positions))
            })
            .sum()
    }

    /// How many positions of `container` within `reach` are deleted.
    fn count_in_container(&self, container: &Container, reach: Reach) -> u64 {
        if reach.is_whole() {
            return container.cardinality as u64;
        }
        let values = self.view_values_of(container);
        match container.kind {
            ContainerKind::Array => view_reached_values(values, reach).len() as u64,
            ContainerKind::Bitmap => count_bits_of_words(values, reach),
            ContainerKind::Runs => list_reached_runs(values, reach)
                .map(|run| run.len() as u64)
                .sum(),
        }
    }

    /// The deleted positions among `positions`, ascending.
    pub fn list_deleted_in(&self, positions: Range<u64>) -> Vec<u64> {
        let mut deleted = Vec::new();
        for container in self.find_containers_in(&positions) {
            let reach = container.find_reach_of(&positions);
            let first = container.first_position;
            let values = self.view_values_of(container);
            match container.kind {
                ContainerKind::Array => deleted
                    .extend(list_reached_values(values, reach).map(|offset| first + offset as u64)),
                ContainerKind::Bitmap => {
                    for (index, mut word) in list_reached_words(values, reach) {
                        while word != 0 {
                            let bit = word.trailing_zeros() as u64;
                            word &= word - 1;
                            deleted.push(first + index as u64 * WORD_BITS + bit);
                        }
                    }
                }
                ContainerKind::Runs => {
                    for run in list_reached_runs(values, reach) {
                        deleted.extend(run.map(|offset| first + offset as u64));
                    }
                }
            }
        }
        deleted
    }

    /// One bit per position of `positions`, set for those not deleted, when
    /// any of them is deleted.
    pub fn live_rows_in(&self, positions: Range<u64>) -> Option<BooleanBuffer> {
        let containers = self.find_containers_in(&positions);
        let first_holding = containers.iter().position(|container| {
            self.holds_deleted_in(container, container.find_reach_of(&positions))
        })?;
        Some(self.mark_live_rows(&positions, &containers[first_holding..]))
    }

    /// One bit per position of `positions`, cleared for those `containers`
    /// hold: the containers that hold every deleted one of them.
    fn mark_live_rows(&self, positions: &Range<u64>, containers: &[Container]) -> BooleanBuffer {
        let len = (positions.end - positions.start) as usize;
        let mut live = vec![u64::MAX; len.div_ceil(WORD_BITS as usize)];
        for container in containers {
            let reach = container.find_reach_of(positions);
            let values = self.view_values_of(container);
            // The bit of `live` a position of the container goes to is its
            // offset in the container plus this.
            let first_bit = container.first_position.wrapping_sub(positions.start) as i64;
            match container.kind {
                ContainerKind::Array => {
                    for offset in list_reached_values(values, reach) {
                        let bit = (offset as i64 + first_bit) as usize;
                        live[bit / WORD_BITS as usize] &= !(1 << (bit % WORD_BITS as usize));
                    }
                }
                ContainerKind::Bitmap => clear_bits_of_words(&mut live, values, reach, first_bit),
                ContainerKind::Runs => {
                    for run in list_reached_runs(values, reach) {
                        let bits = (run.start as i64 + first_bit) as usize
                            ..(run.end as i64 + first_bit) as usize;
                        clear_bit_range(&mut live, bits);
                    }
                }
            }
        }
        BooleanBuffer::new(Buffer::from_vec(live), 0, len)
    }

    /// Mark every position this bitmap holds deleted in `gathered`.
    pub(crate) fn add_to(
        &self,
        gathered: &DeletionBitmapBuilder,
    ) -> Result<(), PositionOutsideFile> {
        for container in &self.containers {
            let first = container.first_position;
            let values = self.view_values_of(container);
            match container.kind {
                ContainerKind::Array => {
                    let positions = values
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|value| first + u16::from_le_bytes(*value) as u64);
                    gathered.add_ascending_positions(positions)?;
                }
                ContainerKind::Bitmap => {
                    gathered.add_words((first / WORD_BITS) as usize, values)?;
                }
                ContainerKind::Runs => {
                    for run in list_runs(values) {
                        gathered.add_range(first + run.start as u64..first + run.end as u64)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// List the containers of the 64-bit roaring bitmap `pieces` hold between
/// them, in order, reading the bytes front to back. Refused unless the bytes
/// are such a bitmap from their first to their last.
fn find_containers(pieces: &[Bytes]) -> Result<Vec<FoundContainer>, DeletionBitmapError> {
    let mut reader = Reader::new(pieces);
    let bitmap_count = u64::from_le_bytes(reader.take_array()?);
    let mut containers = Vec::new();
    let mut last_key = None;
    for _ in 0..bitmap_count {
        let key = u32::from_le_bytes(reader.take_array()?);
        if last_key.is_some_and(|last| key <= last) {
            return refuse_malformed(format!("bitmap key {key} does not ascend"));
        }
        last_key = Some(key);
        read_bitmap(&mut reader, (key as u64) << 32, &mut containers)?;
    }
    if reader.at != reader.end {
        return refuse_malformed(format!(
            "{} bytes follow the last bitmap",
            reader.end - reader.at
        ));
    }
    Ok(containers)
}

/// Read one 32-bit bitmap of positions `high` on, listing its containers in
/// `containers`.
fn read_bitmap(
    reader: &mut Reader,
    high: u64,
    containers: &mut Vec<FoundContainer>,
) -> Result<(), DeletionBitmapError> {
    let cookie = u32::from_le_bytes(reader.take_array()?);
    let (container_count, run_flags) = if cookie & 0xFFFF == COOKIE_WITH_RUNS {
        let container_count = (cookie >> 16) as usize + 1;
        let run_flags = reader.take(container_count.div_ceil(8))?;
        (container_count, Some(run_flags))
    } else if cookie == COOKIE_WITHOUT_RUNS {
        let container_count = u32::from_le_bytes(reader.take_array()?) as usize;
        (container_count, None)
    } else {
        return refuse_malformed(format!("unknown bitmap cookie {cookie:#x}"));
    };
    if container_count as u64 > CONTAINERS_PER_BITMAP {
        return refuse_malformed(format!("a bitmap of {container_count} containers"));
    }
    let headers = reader.take(container_count * 4)?;
    if run_flags.is_none() || container_count >= OFFSETS_FROM_CONTAINERS {
        reader.skip(container_count * 4)?;
    }
    let mut last_key = None;
    for (index, header) in headers.as_chunks::<4>().0.iter().enumerate() {
        let key = u16::from_le_bytes([header[0], header[1]]);
        if last_key.is_some_and(|last| key <= last) {
            return refuse_malformed(format!("container key {key} does not ascend"));
        }
        last_key = Some(key);
        let cardinality = u16::from_le_bytes([header[2], header[3]]) as usize + 1;
        let is_run = run_flags
            .as_ref()
            .is_some_and(|flags| flags[index / 8] >> (index % 8) & 1 == 1);
        let (kind, len) = if is_run {
            let run_count = u16::from_le_bytes(reader.take_array()?) as usize;
            (ContainerKind::Runs, run_count * 4)
        } else if cardinality <= ARRAY_CONTAINER_MAX {
            (ContainerKind::Array, cardinality * 2)
        } else {
            (ContainerKind::Bitmap, BITMAP_CONTAINER_BYTES)
        };
        let values_start = reader.locate_next_byte();
        let values_offset = reader.at;
        reader.skip(len)?;
        containers.push(FoundContainer {
            first_position: high | (key as u64) << 16,
            kind,
            cardinality: cardinality as u32,
            values_start,
            values_offset,
            values_len: len,
        });
    }
    Ok(())
}

/// The bytes of a bitmap as they are read front to back, in the pieces that
/// hold them. A read past their end is refused before it is made.
struct Reader<'a> {
    pieces: &'a [Bytes],
    /// Where the next byte is, or the end of the piece before its own.
    position: ReaderPosition,
    /// How many bytes are read.
    at: usize,
    /// How many bytes there are.
    end: usize,
}

impl<'a> Reader<'a> {
    fn new(pieces: &'a [Bytes]) -> Self {
        Self {
            pieces,
            position: ReaderPosition::default(),
            at: 0,
            end: pieces.iter().map(Bytes::len).sum(),
        }
    }

    /// Count `len` more bytes as read, refusing more than are left.
    fn count_read(&mut self, len: usize) -> Result<(), DeletionBitmapError> {
        let left = self.end - self.at;
        if len > left {
            return refuse_malformed(format!("it ends {} bytes short", len - left));
        }
        self.at += len;
        Ok(())
    }

    fn skip(&mut self, len: usize) -> Result<(), DeletionBitmapError> {
        self.count_read(len)?;
        MultiBufferReader::new(self.pieces, &mut self.position).skip(len);
        Ok(())
    }

    /// The next `len` bytes: where they are when one piece holds them all,
    /// and copied when they cross pieces.
    fn take(&mut self, len: usize) -> Result<Cow<'a, [u8]>, DeletionBitmapError> {
        let start = self.locate_next_byte();
        self.count_read(len)?;
        let pieces = self.pieces;
        match pieces.get(start.buffer_index) {
            Some(piece) if start.offset + len <= piece.len() => {
                self.position = ReaderPosition {
                    buffer_index: start.buffer_index,
                    offset: start.offset + len,
                };
                Ok(Cow::Borrowed(&piece[start.offset..start.offset + len]))
            }
            _ => {
                let mut reader = MultiBufferReader::new(pieces, &mut self.position);
                Ok(Cow::Owned(reader.read_bytes(len)))
            }
        }
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], DeletionBitmapError> {
        self.count_read(N)?;
        Ok(MultiBufferReader::new(self.pieces, &mut self.position).read_fixed_slice())
    }

    /// Where the next byte is: its piece and its place in it, past every
    /// piece read to its end. The end of the last piece once all are read.
    fn locate_next_byte(&self) -> ReaderPosition {
        let mut next = self.position;
        while next.buffer_index + 1 < self.pieces.len()
            && next.offset == self.pieces[next.buffer_index].len()
        {
            next = ReaderPosition {
                buffer_index: next.buffer_index + 1,
                offset: 0,
            };
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::read_bitmap_of;
    use roaring::RoaringTreemap;

    fn serialize(positions: &RoaringTreemap) -> Vec<u8> {
        let mut bytes = Vec::new();
        positions.serialize_into(&mut bytes).unwrap();
        bytes
    }

    /// `bytes` cut into pieces of `piece_len` bytes, as a read hands bytes
    /// back.
    fn cut(bytes: &[u8], piece_len: usize) -> Vec<Bytes> {
        let pieces = bytes.chunks(piece_len).map(Bytes::copy_from_slice);
        pieces.collect()
    }

    /// Check all of `bytes`, held in pieces of `piece_len` bytes, as the
    /// bitmap of a file of any number of rows.
    fn check_cut(bytes: &[u8], piece_len: usize) -> Result<CheckedRoaringBitmap, String> {
        let checked = CheckedRoaringBitmap::check(&cut(bytes, piece_len), 0..bytes.len(), u64::MAX);
        checked.map_err(|refused| refused.to_string())
    }

    /// The bitmap that reads `bytes`, held in one piece.
    fn read_bytes(bytes: &[u8]) -> DeletionBitmap {
        DeletionBitmap::from_laid_out_pieces(vec![Bytes::copy_from_slice(bytes)])
    }

    /// Positions in an array container, a bitmap container and a run
    /// container, with a few past the first 32 bits.
    fn build_positions_of_every_container_kind() -> RoaringTreemap {
        let mut positions: RoaringTreemap = (0..70_000u64).filter(|p| p % 3 == 0).collect();
        positions.extend([200_000, 200_017, (1 << 32) + 5, (1 << 32) + 70_000]);
        positions.insert_range(300_000..300_500);
        positions.optimize();
        positions
    }

    /// The positions of `range` a bitmap marks as not live.
    fn list_rows_not_live(bitmap: &DeletionBitmap, range: Range<u64>) -> Vec<u64> {
        let Some(live) = bitmap.live_rows_in(range.clone()) else {
            return Vec::new();
        };
        (0..live.len())
            .filter(|&row| !live.value(row))
            .map(|row| range.start + row as u64)
            .collect()
    }

    /// Check every question about `range` against the positions `expected`
    /// holds.
    fn assert_range_is_answered_as(
        bitmap: &DeletionBitmap,
        expected: &RoaringTreemap,
        range: Range<u64>,
    ) {
        let expected: Vec<u64> = expected
            .iter()
            .filter(|position| range.contains(position))
            .collect();
        assert_eq!(bitmap.list_deleted_in(range.clone()), expected, "{range:?}");
        assert_eq!(
            bitmap.count_deleted_in(range.clone()),
            expected.len() as u64,
            "{range:?}"
        );
        assert_eq!(
            bitmap.any_deleted_in(range.clone()),
            !expected.is_empty(),
            "{range:?}"
        );
        assert_eq!(
            bitmap.live_rows_in(range.clone()).is_some(),
            !expected.is_empty(),
            "{range:?}"
        );
        assert_eq!(
            list_rows_not_live(bitmap, range.clone()),
            expected,
            "{range:?}"
        );
    }

    /// A step of a generator of the same numbers every run.
    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn a_bitmap_holds_a_container_of_each_kind() {
        let positions = build_positions_of_every_container_kind();

        let bitmap = read_bitmap_of(&positions);

        let kinds: Vec<ContainerKind> = bitmap.containers.iter().map(|c| c.kind).collect();
        assert!(kinds.contains(&ContainerKind::Array));
        assert!(kinds.contains(&ContainerKind::Bitmap));
        assert!(kinds.contains(&ContainerKind::Runs));
        assert_eq!(
            bitmap.list_deleted_in(0..u64::MAX),
            positions.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn ranges_that_start_and_end_inside_containers_are_answered_as_the_positions_say() {
        let positions = build_positions_of_every_container_kind();
        let bitmap = read_bitmap_of(&positions);
        let ranges = [
            0..1,
            1..3,
            100..65_536,
            65_530..65_600,
            65_536..131_072,
            69_990..200_001,
            200_001..200_017,
            299_990..300_010,
            300_499..300_501,
            (1 << 32) - 10..(1 << 32) + 6,
            (1 << 32) + 6..(1 << 32) + 70_001,
        ];

        for range in ranges {
            let expected: Vec<u64> = positions
                .iter()
                .filter(|position| range.contains(position))
                .collect();
            assert_eq!(bitmap.list_deleted_in(range.clone()), expected, "{range:?}");
            assert_eq!(
                bitmap.count_deleted_in(range.clone()),
                expected.len() as u64
            );
            assert_eq!(bitmap.any_deleted_in(range.clone()), !expected.is_empty());
            assert_eq!(list_rows_not_live(&bitmap, range.clone()), expected);
        }
    }

    #[test]
    fn generated_positions_are_answered_as_the_roaring_crate_answers() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..20 {
            // Some containers get few positions, some many, some runs.
            let mut positions = RoaringTreemap::new();
            for container in 0..6u64 {
                let first = container * 65_536 + (round % 2) * (1 << 32);
                match next_random(&mut state) % 3 {
                    0 => {
                        positions.extend((0..50).map(|_| first + next_random(&mut state) % 65_536))
                    }
                    1 => positions
                        .extend((0..9_000).map(|_| first + next_random(&mut state) % 65_536)),
                    _ => {
                        let start = first + next_random(&mut state) % 60_000;
                        positions.insert_range(start..start + 1 + next_random(&mut state) % 5_000);
                    }
                }
            }
            positions.optimize();
            let bitmap = read_bitmap_of(&positions);
            let base = (round % 2) * (1 << 32);

            for _ in 0..40 {
                let start = base + next_random(&mut state) % 400_000;
                let range = start..start + next_random(&mut state) % 140_000;
                let expected: Vec<u64> = positions
                    .iter()
                    .filter(|position| range.contains(position))
                    .collect();
                assert_eq!(bitmap.list_deleted_in(range.clone()), expected, "{range:?}");
                assert_eq!(
                    bitmap.count_deleted_in(range.clone()),
                    expected.len() as u64
                );
                assert_eq!(bitmap.any_deleted_in(range.clone()), !expected.is_empty());
                assert_eq!(list_rows_not_live(&bitmap, range.clone()), expected);
            }
        }
    }

    #[test]
    fn a_range_inside_a_run_container_is_answered_from_the_runs_it_reaches() {
        let mut positions = RoaringTreemap::new();
        for start in (0..60_000u64).step_by(100) {
            positions.insert_range(start..start + 40);
        }
        positions.optimize();
        let bitmap = read_bitmap_of(&positions);
        let ranges = [
            30_010..30_020,
            30_039..30_101,
            30_040..30_100,
            29_950..30_250,
            0..41,
            59_939..59_941,
            59_940..65_536,
        ];

        for range in ranges {
            assert_range_is_answered_as(&bitmap, &positions, range);
        }
        assert_eq!(bitmap.containers[0].kind, ContainerKind::Runs);
    }

    #[test]
    fn a_range_inside_a_bitmap_container_is_answered_from_the_words_it_reaches() {
        let positions: RoaringTreemap = (0..65_536u64).filter(|p| p % 3 == 0).collect();
        let bitmap = read_bitmap_of(&positions);
        // Within one word, one word, two words, three, and all but the
        // first or the last word.
        let ranges = [
            70..100,
            64..128,
            100..150,
            60..130,
            64..65_536,
            0..65_472,
            1..65_535,
        ];

        for range in ranges {
            assert_range_is_answered_as(&bitmap, &positions, range);
        }
        assert_eq!(bitmap.containers[0].kind, ContainerKind::Bitmap);
    }

    #[test]
    fn a_range_whose_only_deleted_position_is_its_last_holds_a_deleted_one() {
        let mut positions: RoaringTreemap = (0..20_000u64).step_by(2).collect();
        positions.extend([60_000, 200_000, 200_017]);
        positions.insert_range(300_000..300_500);
        positions.optimize();
        let bitmap = read_bitmap_of(&positions);
        // In a bitmap container, an array container and a run container.
        let ranges = [20_000..60_001, 200_001..200_018, 299_000..300_001];

        let answers = ranges.map(|range| {
            let without_the_last = range.start..range.end - 1;
            (
                bitmap.any_deleted_in(range),
                bitmap.any_deleted_in(without_the_last),
            )
        });

        assert_eq!(answers, [(true, false); 3]);
        let kinds: Vec<ContainerKind> = bitmap.containers.iter().map(|c| c.kind).collect();
        assert_eq!(
            kinds,
            [
                ContainerKind::Bitmap,
                ContainerKind::Array,
                ContainerKind::Runs
            ]
        );
    }

    #[test]
    fn positions_past_the_last_deleted_are_live() {
        let bitmap = read_bitmap_of(&[5u64].into_iter().collect());

        let live = bitmap.live_rows_in(0..300).unwrap();

        assert_eq!(live.count_set_bits(), 299);
        assert!(!bitmap.any_deleted_in(6..10_000));
        assert!(bitmap.live_rows_in(6..10_000).is_none());
        assert_eq!(bitmap.count_deleted_in(0..u64::MAX), 1);
    }

    #[test]
    fn the_highest_positions_there_are_are_read_as_any_other() {
        let highest = u64::MAX - 3;
        let bitmap = read_bitmap_of(&[7u64, highest].into_iter().collect());

        let listed = bitmap.list_deleted_in(0..u64::MAX);
        let live = bitmap.live_rows_in(highest - 2..highest + 2).unwrap();

        assert_eq!(listed, [7, highest]);
        assert_eq!(bitmap.count_deleted_in(highest..u64::MAX), 1);
        assert_eq!(
            (0..4).map(|row| live.value(row)).collect::<Vec<_>>(),
            [true, true, false, true]
        );
    }

    #[test]
    fn bytes_cut_at_any_length_are_checked_as_the_bitmap_they_hold_whole() {
        let positions = build_positions_of_every_container_kind();
        let bytes = serialize(&positions);
        let whole = check_cut(&bytes, bytes.len()).unwrap();

        for piece_len in [1, 2, 3, 7, 1000, 8191, 8193] {
            let checked = check_cut(&bytes, piece_len).unwrap();

            assert_eq!(checked.count_deleted(), positions.len(), "{piece_len}");
            assert_eq!(checked.get_pieces().concat(), bytes, "{piece_len}");
            assert_eq!(
                checked.list_container_values(),
                whole.list_container_values(),
                "{piece_len}"
            );
        }
    }

    #[test]
    fn a_bitmap_that_starts_inside_the_bytes_is_checked_from_there() {
        let positions: RoaringTreemap = [3u64, 70_000].into_iter().collect();
        let mut bytes = vec![0xAB; 5];
        bytes.extend(serialize(&positions));
        let end = bytes.len();
        bytes.extend([0xCD; 4]);

        let checked = CheckedRoaringBitmap::check(&cut(&bytes, 4), 5..end, 70_001).unwrap();

        let bitmap = read_bytes(&checked.get_pieces().concat());
        assert_eq!(bitmap.list_deleted_in(0..100_000), [3, 70_000]);
    }

    #[test]
    fn a_position_outside_the_data_file_is_refused_in_every_container_kind() {
        let array: RoaringTreemap = [3u64, 12].into_iter().collect();
        let bitmap: RoaringTreemap = (0..10_000u64).collect();
        let mut runs = RoaringTreemap::new();
        runs.insert_range(100..10_000);
        runs.optimize();

        let outside = [(array, 12), (bitmap, 9_999), (runs, 9_999)].map(|(positions, last)| {
            let bytes = serialize(&positions);
            let len = bytes.len();
            // The last container's bytes cross pieces.
            let pieces = cut(&bytes, len - 1);
            let refused = CheckedRoaringBitmap::check(&pieces, 0..len, last);
            let admitted = CheckedRoaringBitmap::check(&pieces, 0..len, last + 1);
            (refused.err().unwrap().to_string(), admitted.is_ok(), last)
        });

        for (refused, admitted, last) in outside {
            assert!(refused.contains(&format!("position {last} ")), "{refused}");
            assert!(admitted);
        }
    }

    #[test]
    fn bytes_that_end_short_or_run_on_are_refused() {
        let bytes = serialize(&build_positions_of_every_container_kind());
        let len = bytes.len();
        let mut longer = bytes.clone();
        longer.push(0);

        let short = CheckedRoaringBitmap::check(&cut(&bytes, len), 0..len - 1, u64::MAX);
        let long = check_cut(&longer, len);
        let past_the_bytes = CheckedRoaringBitmap::check(&cut(&bytes, len), 0..len + 1, u64::MAX);
        let empty = check_cut(&[], 1);

        assert!(short.err().unwrap().to_string().contains("short"));
        assert!(long.err().unwrap().contains("follow"));
        assert!(
            past_the_bytes
                .err()
                .unwrap()
                .to_string()
                .contains("bytes read")
        );
        assert!(empty.err().unwrap().contains("8 bytes short"));
    }

    #[test]
    fn bytes_cut_short_at_every_length_are_refused_however_they_are_held() {
        let bytes = serialize(&build_positions_of_every_container_kind());

        let refused = [61, 4096].map(|piece_len| {
            let pieces = cut(&bytes, piece_len);
            let lens = 0..bytes.len();
            let refused =
                lens.filter(|len| CheckedRoaringBitmap::check(&pieces, 0..*len, u64::MAX).is_err());
            refused.count()
        });

        assert_eq!(refused, [bytes.len(); 2]);
    }

    #[test]
    fn an_unknown_cookie_and_keys_that_do_not_ascend_are_refused() {
        let positions: RoaringTreemap = [3u64, 70_000, (1 << 32) + 1].into_iter().collect();
        let bytes = serialize(&positions);
        // The count of bitmaps, a bitmap's key, its cookie, its container
        // count, then a key and a count less one per container.
        let mut unknown_cookie = bytes.clone();
        unknown_cookie[12] ^= 0xFF;
        let mut containers_descend = bytes.clone();
        containers_descend[20..22].copy_from_slice(&5u16.to_le_bytes());
        containers_descend[24..26].copy_from_slice(&2u16.to_le_bytes());
        let mut bitmaps_descend = bytes.clone();
        bitmaps_descend[8..12].copy_from_slice(&7u32.to_le_bytes());

        // Held in pieces that cut every number read.
        let errors = [unknown_cookie, containers_descend, bitmaps_descend]
            .map(|bytes| check_cut(&bytes, 3).err().unwrap());

        assert!(errors[0].contains("unknown bitmap cookie"), "{}", errors[0]);
        assert!(errors[1].contains("container key 2"), "{}", errors[1]);
        assert!(errors[2].contains("bitmap key 1"), "{}", errors[2]);
    }

    #[test]
    fn positions_of_an_array_that_do_not_ascend_are_never_read_outside_the_range_asked() {
        let positions: RoaringTreemap = [10u64, 20, 60_000].into_iter().collect();
        let mut bytes = serialize(&positions);
        let values = bytes.len() - 6;
        let descending = [60_000u16, 20, 10].map(u16::to_le_bytes);
        bytes[values..].copy_from_slice(descending.as_flattened());
        let bitmap = read_bytes(&bytes);
        let ranges = (0..40u64).flat_map(|start| (1..40).map(move |len| start..start + len));

        let ranges_read_outside = ranges
            .filter(|range| {
                let listed = bitmap.list_deleted_in(range.clone());
                let not_live = list_rows_not_live(&bitmap, range.clone());
                let mut read = listed.iter().chain(&not_live);
                read.any(|position| !range.contains(position))
            })
            .count();

        assert_eq!(ranges_read_outside, 0);
    }

    #[test]
    fn runs_that_do_not_ascend_are_never_read_outside_the_range_asked() {
        let mut positions = RoaringTreemap::new();
        for start in [10u64, 30, 60_000] {
            positions.insert_range(start..start + 5);
        }
        positions.optimize();
        let mut bytes = serialize(&positions);
        // Each run is its first position and its length less one.
        let runs = bytes.len() - 12;
        let descending = [60_000u16, 4, 30, 4, 10, 4].map(u16::to_le_bytes);
        bytes[runs..].copy_from_slice(descending.as_flattened());
        let bitmap = read_bytes(&bytes);
        let ranges = (0..40u64).flat_map(|start| (1..40).map(move |len| start..start + len));

        let ranges_read_outside = ranges
            .filter(|range| {
                let listed = bitmap.list_deleted_in(range.clone());
                let not_live = list_rows_not_live(&bitmap, range.clone());
                let counted = bitmap.count_deleted_in(range.clone());
                let mut read = listed.iter().chain(&not_live);
                read.any(|position| !range.contains(position)) || counted > range.end - range.start
            })
            .count();

        assert_eq!(ranges_read_outside, 0);
        assert_eq!(bitmap.containers[0].kind, ContainerKind::Runs);
    }

    #[test]
    fn bytes_of_any_content_are_refused_or_read_without_a_panic() {
        let bytes = serialize(&build_positions_of_every_container_kind());
        let mut state = 0x2545_F491_4F6C_DD1Du64;

        for _ in 0..2_000 {
            let mut changed = bytes.clone();
            for _ in 0..1 + next_random(&mut state) % 3 {
                let at = (next_random(&mut state) % 200.min(changed.len() as u64)) as usize;
                changed[at] = next_random(&mut state) as u8;
            }
            if let Ok(checked) = check_cut(&changed, 4096) {
                let bitmap = read_bytes(&checked.get_pieces().concat());
                bitmap.count_deleted_in(10..(1 << 33));
                bitmap.live_rows_in(60_000..140_000);
                bitmap.list_deleted_in(65_000..66_000);
            }
        }
    }
}
