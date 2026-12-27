//! Gathering the positions deleted from a data file
//! ([`DeletionBitmapBuilder`]) and writing them as the roaring bitmap a scan
//! reads ([`RoaringEncoding`], see [`crate::types::deletion_bitmap`]).
//!
//! Positions are gathered a bit per position, which any number of threads
//! fill side by side in whatever order the positions come. Those words are
//! ring memory, which is already mapped: they are megabytes for a large
//! file, and the heap hands memory of that size back to the operating system
//! once freed, to be mapped again, a page fault at a time, for the next
//! file.
//!
//! The words are working memory. Once every position is gathered they are
//! written as a roaring bitmap, each container in the form that takes the
//! fewest bytes, which is what is kept and read; the words go back to the
//! ring with the builder.

use crate::types::deletion_bitmap::{
    ARRAY_CONTAINER_MAX, BITMAP_CONTAINER_BYTES, CONTAINERS_PER_BITMAP, COOKIE_WITH_RUNS,
    COOKIE_WITHOUT_RUNS, ContainerKind, DeletionBitmap, OFFSETS_FROM_CONTAINERS,
    PositionOutsideFile, WORD_BITS, WORDS_PER_CONTAINER,
};
use dispatch::memory::{BUFFER_SIZE, MultiSlabBuffer, SlabAllocator};
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicU64, Ordering};

/// One of the ring's buffers holds whole containers of words, so the words of
/// a container lie in one buffer.
const _: () =
    assert!(((BUFFER_SIZE / size_of::<AtomicU64>()) as u64).is_multiple_of(WORDS_PER_CONTAINER));

/// The deleted positions of a data file of a known row count as they are
/// gathered, on any number of threads at once.
///
/// It holds ring memory, which goes back to the ring when it is dropped:
/// that reaches the memory context of the thread dropping it, so its last
/// holder has to drop it on a worker.
pub struct DeletionBitmapBuilder {
    /// A bit per row of the file, set for the rows deleted, over as many of
    /// the ring's buffers as the words take. They are atomic for the threads
    /// gathering the positions to set bits side by side, and are read once
    /// those are done.
    words: MultiSlabBuffer<AtomicU64>,
    word_count: usize,
    row_count: u64,
}

impl DeletionBitmapBuilder {
    /// A builder for a data file of `row_count` rows, with none deleted,
    /// whose words are carved by `allocator`, on a worker.
    pub fn new(row_count: u64, allocator: &mut SlabAllocator) -> Self {
        let word_count = row_count.div_ceil(WORD_BITS) as usize;
        Self {
            words: allocator.create_multi_slab_buffer(word_count, true),
            word_count,
            row_count,
        }
    }

    /// Mark `positions` deleted, in any order.
    pub fn add_positions(&self, positions: &[i64]) -> Result<(), PositionOutsideFile> {
        // A negative position wraps past every row count.
        self.add_ascending_positions(positions.iter().map(|position| *position as u64))
            .map_err(|outside| PositionOutsideFile {
                position: outside.position as u64 as i64 as i128,
                ..outside
            })
    }

    /// Mark the positions `positions` yields deleted, in any order; ascending
    /// ones share their words' updates.
    pub(crate) fn add_ascending_positions(
        &self,
        positions: impl IntoIterator<Item = u64>,
    ) -> Result<(), PositionOutsideFile> {
        let mut word_index = usize::MAX;
        let mut bits = 0u64;
        for position in positions {
            if position >= self.row_count {
                return Err(self.refuse_outside(position));
            }
            let index = (position / WORD_BITS) as usize;
            if index != word_index {
                self.set_bits(word_index, bits);
                word_index = index;
                bits = 0;
            }
            bits |= 1 << (position % WORD_BITS);
        }
        self.set_bits(word_index, bits);
        Ok(())
    }

    /// Mark the positions of `positions` deleted.
    pub(crate) fn add_range(&self, positions: Range<u64>) -> Result<(), PositionOutsideFile> {
        if positions.end > self.row_count {
            return Err(self.refuse_outside(positions.end - 1));
        }
        let mut position = positions.start;
        while position < positions.end {
            let in_word = position % WORD_BITS;
            let run = (WORD_BITS - in_word).min(positions.end - position);
            let bits = if run == WORD_BITS {
                u64::MAX
            } else {
                ((1u64 << run) - 1) << in_word
            };
            self.set_bits((position / WORD_BITS) as usize, bits);
            position += run;
        }
        Ok(())
    }

    /// Mark deleted the positions whose bits are set in `words`, 64-bit
    /// little-endian words of which the first holds positions
    /// `64 * first_word` on.
    pub(crate) fn add_words(
        &self,
        first_word: usize,
        words: &[u8],
    ) -> Result<(), PositionOutsideFile> {
        let (words, rest) = words.as_chunks::<8>();
        assert!(rest.is_empty(), "whole words");
        for (offset, word) in words.iter().enumerate() {
            let index = first_word + offset;
            let bits = u64::from_le_bytes(*word);
            if bits == 0 {
                continue;
            }
            let last = index as u64 * WORD_BITS + (WORD_BITS - 1 - bits.leading_zeros() as u64);
            if last >= self.row_count {
                return Err(self.refuse_outside(last));
            }
            self.set_bits(index, bits);
        }
        Ok(())
    }

    /// Mark every position `deleted` holds deleted.
    pub(crate) fn add_bitmap(&self, deleted: &DeletionBitmap) -> Result<(), PositionOutsideFile> {
        deleted.add_to(self)
    }

    /// How the positions gathered are written as a roaring bitmap, once no
    /// thread adds to them any longer.
    pub(crate) fn encode(&self) -> RoaringEncoding<'_> {
        RoaringEncoding {
            gathered: self,
            plan: plan_encoding(self.word_count as u64, |index| self.slice_container(index)),
        }
    }

    fn refuse_outside(&self, position: u64) -> PositionOutsideFile {
        PositionOutsideFile {
            position: position as i128,
            row_count: self.row_count,
        }
    }

    fn set_bits(&self, index: usize, bits: u64) {
        if bits != 0 {
            assert!(
                index < self.word_count,
                "word {index} of {}",
                self.word_count
            );
            self.words[index].fetch_or(bits, Ordering::Relaxed);
        }
    }

    /// The words of container `index`, as they lie in their buffer: fewer
    /// than a whole container's where the file's rows end in it.
    fn slice_container(&self, index: u64) -> &[AtomicU64] {
        let first_word = (index * WORDS_PER_CONTAINER) as usize;
        let word_count = (self.word_count - first_word).min(WORDS_PER_CONTAINER as usize);
        self.words.get_contiguous_slice(first_word, word_count)
    }
}

/// The positions a [`DeletionBitmapBuilder`] gathered, as the roaring bitmap
/// they are written as.
pub(crate) struct RoaringEncoding<'a> {
    gathered: &'a DeletionBitmapBuilder,
    plan: EncodingPlan,
}

impl RoaringEncoding<'_> {
    /// How many bytes the bitmap takes.
    pub(crate) fn count_bytes(&self) -> usize {
        self.plan.byte_count
    }

    /// Hand `write` the bitmap's bytes in order, a piece at a time.
    pub(crate) fn write(&self, write: impl FnMut(&[u8])) {
        let slice_container = |index| self.gathered.slice_container(index);
        write_encoding(&self.plan, slice_container, write);
    }

    /// Where each container's bytes are among the bitmap's, in order: the
    /// bytes whoever keeps the bitmap for a scan to read lays out in one
    /// piece (see [`DeletionBitmap`]).
    pub(crate) fn list_container_bytes(&self) -> Vec<Range<usize>> {
        let mut containers = Vec::with_capacity(self.plan.containers.len());
        let mut offset = 8;
        for bitmap in split_into_bitmaps(&self.plan.containers) {
            offset += 4 + count_header_bytes(bitmap);
            for container in bitmap {
                let end = offset + container.count_bytes();
                containers.push(offset..end);
                offset = end;
            }
        }
        containers
    }
}

/// One container of a bitmap still to be written.
struct PlannedContainer {
    /// The container's first position over 65536.
    index: u64,
    kind: ContainerKind,
    cardinality: u32,
    run_count: u32,
}

impl PlannedContainer {
    fn count_bytes(&self) -> usize {
        match self.kind {
            ContainerKind::Array => self.cardinality as usize * 2,
            ContainerKind::Bitmap => BITMAP_CONTAINER_BYTES,
            ContainerKind::Runs => 2 + self.run_count as usize * 4,
        }
    }
}

/// The containers a bit per position is written as, each in the form that
/// takes the fewest bytes.
struct EncodingPlan {
    containers: Vec<PlannedContainer>,
    byte_count: usize,
}

/// How many bytes the header of a 32-bit bitmap of `containers` takes, its
/// cookie included.
fn count_header_bytes(containers: &[PlannedContainer]) -> usize {
    let count = containers.len();
    let has_runs = containers
        .iter()
        .any(|container| container.kind == ContainerKind::Runs);
    if !has_runs {
        return 8 + 8 * count;
    }
    let offsets = if count >= OFFSETS_FROM_CONTAINERS {
        4 * count
    } else {
        0
    };
    4 + count.div_ceil(8) + 4 * count + offsets
}

/// The containers of each 32-bit bitmap of `containers`, in order.
fn split_into_bitmaps(
    containers: &[PlannedContainer],
) -> impl Iterator<Item = &[PlannedContainer]> {
    containers.chunk_by(|a, b| a.index / CONTAINERS_PER_BITMAP == b.index / CONTAINERS_PER_BITMAP)
}

/// How many positions `words`, the words of a container, hold.
fn count_positions(words: &[AtomicU64]) -> u32 {
    words
        .iter()
        .map(|word| word.load(Ordering::Relaxed).count_ones())
        .sum()
}

/// How many runs of positions `words`, the words of a container, hold: a run
/// starts at each set bit whose bit before is clear.
fn count_runs(words: &[AtomicU64]) -> u32 {
    let mut run_count = 0;
    let mut last_bit_before = 0;
    for word in words {
        let word = word.load(Ordering::Relaxed);
        run_count += (word & !(word << 1 | last_bit_before)).count_ones();
        last_bit_before = word >> (WORD_BITS - 1);
    }
    run_count
}

/// Plan the bitmap of the positions whose bits are set in `word_count` words,
/// the first holding positions 0 to 63. `slice_container` hands out the words
/// of a container by its index, as many of them as the `word_count` reach.
fn plan_encoding<Words: Deref<Target = [AtomicU64]>>(
    word_count: u64,
    slice_container: impl Fn(u64) -> Words,
) -> EncodingPlan {
    let mut containers = Vec::new();
    for index in 0..word_count.div_ceil(WORDS_PER_CONTAINER) {
        let words = slice_container(index);
        let cardinality = count_positions(&words);
        if cardinality == 0 {
            continue;
        }
        let run_count = count_runs(&words);
        let kind = if cardinality as usize <= ARRAY_CONTAINER_MAX {
            ContainerKind::Array
        } else {
            ContainerKind::Bitmap
        };
        let mut container = PlannedContainer {
            index,
            kind,
            cardinality,
            run_count,
        };
        if 2 + run_count as usize * 4 < container.count_bytes() {
            container.kind = ContainerKind::Runs;
        }
        containers.push(container);
    }
    let bitmap_bytes: usize = split_into_bitmaps(&containers)
        .map(|bitmap| {
            let values: usize = bitmap.iter().map(PlannedContainer::count_bytes).sum();
            4 + count_header_bytes(bitmap) + values
        })
        .sum();
    EncodingPlan {
        containers,
        byte_count: 8 + bitmap_bytes,
    }
}

/// Hand `write` the bytes of the bitmap `plan` plans, in order, a piece at
/// a time, reading the words it was planned from through `slice_container`
/// again.
fn write_encoding<Words: Deref<Target = [AtomicU64]>>(
    plan: &EncodingPlan,
    slice_container: impl Fn(u64) -> Words,
    mut write: impl FnMut(&[u8]),
) {
    let bitmap_count = split_into_bitmaps(&plan.containers).count();
    write(&(bitmap_count as u64).to_le_bytes());
    let mut piece = Vec::with_capacity(BITMAP_CONTAINER_BYTES);
    for bitmap in split_into_bitmaps(&plan.containers) {
        let key = (bitmap[0].index / CONTAINERS_PER_BITMAP) as u32;
        piece.clear();
        piece.extend_from_slice(&key.to_le_bytes());
        write_header(bitmap, &mut piece);
        write(&piece);
        for container in bitmap {
            piece.clear();
            write_container(container, &slice_container(container.index), &mut piece);
            write(&piece);
        }
    }
}

/// Write the header of the 32-bit bitmap of `containers` into `header`.
fn write_header(containers: &[PlannedContainer], header: &mut Vec<u8>) {
    let count = containers.len();
    let has_runs = containers
        .iter()
        .any(|container| container.kind == ContainerKind::Runs);
    if has_runs {
        let cookie = COOKIE_WITH_RUNS | ((count - 1) as u32) << 16;
        header.extend_from_slice(&cookie.to_le_bytes());
        let mut flags = vec![0u8; count.div_ceil(8)];
        for (index, container) in containers.iter().enumerate() {
            if container.kind == ContainerKind::Runs {
                flags[index / 8] |= 1 << (index % 8);
            }
        }
        header.extend_from_slice(&flags);
    } else {
        header.extend_from_slice(&COOKIE_WITHOUT_RUNS.to_le_bytes());
        header.extend_from_slice(&(count as u32).to_le_bytes());
    }
    for container in containers {
        let key = (container.index % CONTAINERS_PER_BITMAP) as u16;
        header.extend_from_slice(&key.to_le_bytes());
        header.extend_from_slice(&((container.cardinality - 1) as u16).to_le_bytes());
    }
    if !has_runs || count >= OFFSETS_FROM_CONTAINERS {
        // Each container's offset from the bitmap's cookie.
        let mut offset = count_header_bytes(containers);
        for container in containers {
            header.extend_from_slice(&(offset as u32).to_le_bytes());
            offset += container.count_bytes();
        }
    }
}

/// Write the positions of `container` into `values` in its form, from
/// `words`, its words up to the last the file's rows reach.
fn write_container(container: &PlannedContainer, words: &[AtomicU64], values: &mut Vec<u8>) {
    let word_count = words.len() as u64;
    let words = (0..word_count).zip(words.iter().map(|word| word.load(Ordering::Relaxed)));
    match container.kind {
        ContainerKind::Bitmap => {
            for (_, word) in words {
                values.extend_from_slice(&word.to_le_bytes());
            }
            values.resize(BITMAP_CONTAINER_BYTES, 0);
        }
        ContainerKind::Array => {
            for (offset, mut word) in words {
                while word != 0 {
                    let position = offset * WORD_BITS + word.trailing_zeros() as u64;
                    word &= word - 1;
                    values.extend_from_slice(&(position as u16).to_le_bytes());
                }
            }
        }
        ContainerKind::Runs => {
            values.extend_from_slice(&(container.run_count as u16).to_le_bytes());
            let mut run_start = None;
            let end_run = |values: &mut Vec<u8>, start: u64, end: u64| {
                values.extend_from_slice(&(start as u16).to_le_bytes());
                values.extend_from_slice(&((end - start - 1) as u16).to_le_bytes());
            };
            for (offset, word) in words {
                let base = offset * WORD_BITS;
                let mut bit = 0u64;
                // Walk the word by its stretches of equal bits.
                while bit < WORD_BITS {
                    let rest = word >> bit;
                    if run_start.is_none() {
                        if rest == 0 {
                            break;
                        }
                        bit += rest.trailing_zeros() as u64;
                        run_start = Some(base + bit);
                    } else {
                        bit += (!rest).trailing_zeros() as u64;
                        if bit < WORD_BITS {
                            end_run(values, run_start.take().expect("a run is open"), base + bit);
                        }
                    }
                }
            }
            if let Some(start) = run_start {
                end_run(values, start, word_count * WORD_BITS);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{read_bitmap_bytes, read_bitmap_of, read_encoding};
    use dispatch::memory::{BUFFER_SIZE, init_test_free_pool, memory_ctx};
    use roaring::RoaringTreemap;

    /// How many positions the words of one of the ring's buffers hold.
    const POSITIONS_PER_BUFFER: u64 = BUFFER_SIZE as u64 * 8;

    /// Take every buffer the ring has free.
    fn take_free_buffers() -> Vec<usize> {
        std::iter::from_fn(|| memory_ctx().pop_free_idx(false)).collect()
    }

    /// The positions `builder` gathered, as the bitmap it writes reads them.
    fn list_gathered(builder: &DeletionBitmapBuilder) -> Vec<u64> {
        read_encoding(&builder.encode()).list_deleted_in(0..u64::MAX)
    }

    /// The words of one bit per position below `row_count`, set for
    /// `positions`.
    fn build_words_of(positions: &RoaringTreemap, row_count: u64) -> Vec<u64> {
        let mut words = vec![0u64; row_count.div_ceil(WORD_BITS) as usize];
        for position in positions {
            words[(position / WORD_BITS) as usize] |= 1 << (position % WORD_BITS);
        }
        words
    }

    /// The bitmap of the positions `load` sets among `word_count` words, as
    /// it is planned and as it is written.
    fn encode(word_count: u64, load: impl Fn(u64) -> u64 + Copy) -> (EncodingPlan, Vec<u8>) {
        let slice_container = |index: u64| -> Vec<AtomicU64> {
            let first_word = index * WORDS_PER_CONTAINER;
            (first_word..(first_word + WORDS_PER_CONTAINER).min(word_count))
                .map(|word_index| AtomicU64::new(load(word_index)))
                .collect()
        };
        let plan = plan_encoding(word_count, slice_container);
        let mut bytes = Vec::new();
        write_encoding(&plan, slice_container, |piece| {
            bytes.extend_from_slice(piece)
        });
        assert_eq!(bytes.len(), plan.byte_count);
        (plan, bytes)
    }

    fn encode_words(words: &[u64]) -> (EncodingPlan, Vec<u8>) {
        encode(words.len() as u64, |index| words[index as usize])
    }

    /// A step of a generator of the same numbers every run.
    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn a_builder_takes_unsorted_positions_from_several_threads() {
        init_test_free_pool(2);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(1000, &mut allocator);

        std::thread::scope(|scope| {
            scope.spawn(|| builder.add_positions(&[900, 1, 65]).unwrap());
            scope.spawn(|| builder.add_positions(&[2, 999]).unwrap());
        });

        assert_eq!(list_gathered(&builder), [1, 2, 65, 900, 999]);
    }

    #[test]
    fn a_builder_refuses_a_position_outside_the_file() {
        init_test_free_pool(2);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(10, &mut allocator);
        let bitmap = read_bitmap_of(&[2u64, 11].into_iter().collect());

        let past_end = builder.add_positions(&[3, 10]).unwrap_err();
        let negative = builder.add_positions(&[-1]).unwrap_err();
        let in_bitmap = builder.add_bitmap(&bitmap).unwrap_err();

        assert_eq!(past_end.position, 10);
        assert_eq!(negative.position, -1);
        assert_eq!(in_bitmap.position, 11);
    }

    #[test]
    fn a_builder_takes_ranges_and_words() {
        init_test_free_pool(2);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(300, &mut allocator);
        let words: Vec<u8> = [0b1001u64, 1 << 63]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();

        builder.add_range(60..70).unwrap();
        builder.add_words(2, &words).unwrap();
        builder.add_ascending_positions([250, 299]).unwrap();

        let mut expected: Vec<u64> = (60..70).collect();
        expected.extend([128, 131, 250, 255, 299]);
        assert_eq!(list_gathered(&builder), expected);
    }

    #[test]
    fn a_builder_refuses_ranges_and_words_outside_the_file() {
        init_test_free_pool(2);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(100, &mut allocator);

        let range = builder.add_range(90..101).unwrap_err();
        let word = builder
            .add_words(1, &(1u64 << 40).to_le_bytes())
            .unwrap_err();
        let in_last_word = builder.add_ascending_positions([100]).unwrap_err();

        assert_eq!(range.position, 100);
        assert_eq!(word.position, 104);
        assert_eq!(in_last_word.position, 100);
    }

    #[test]
    fn a_builder_takes_the_positions_of_a_bitmap_of_every_container_kind() {
        init_test_free_pool(2);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(400_000, &mut allocator);
        let mut positions: RoaringTreemap = (0..70_000u64).filter(|p| p % 3 == 0).collect();
        positions.extend([200_000, 200_017]);
        positions.insert_range(300_000..300_500);
        positions.optimize();

        builder.add_positions(&[1, 399_999]).unwrap();
        builder.add_bitmap(&read_bitmap_of(&positions)).unwrap();

        positions.extend([1, 399_999]);
        assert_eq!(
            list_gathered(&builder),
            positions.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_builder_holds_positions_on_both_sides_of_a_buffers_end() {
        init_test_free_pool(4);
        let mut allocator = SlabAllocator::new(true);
        let row_count = POSITIONS_PER_BUFFER + 300;
        let builder = DeletionBitmapBuilder::new(row_count, &mut allocator);
        let last_of_first_buffer = POSITIONS_PER_BUFFER - 1;

        builder
            .add_positions(&[5, last_of_first_buffer as i64, POSITIONS_PER_BUFFER as i64])
            .unwrap();
        builder
            .add_range(POSITIONS_PER_BUFFER - 70..POSITIONS_PER_BUFFER - 67)
            .unwrap();
        builder.add_ascending_positions([row_count - 1]).unwrap();

        assert_eq!(
            list_gathered(&builder),
            [
                5,
                POSITIONS_PER_BUFFER - 70,
                POSITIONS_PER_BUFFER - 69,
                POSITIONS_PER_BUFFER - 68,
                POSITIONS_PER_BUFFER - 1,
                POSITIONS_PER_BUFFER,
                row_count - 1,
            ]
        );
    }

    #[test]
    fn a_builder_writes_a_container_the_files_rows_end_in_past_a_buffers_end() {
        init_test_free_pool(8);
        let mut allocator = SlabAllocator::new(true);
        let row_count = POSITIONS_PER_BUFFER + 20_032;
        let end_of_first_buffer = POSITIONS_PER_BUFFER - 100..POSITIONS_PER_BUFFER;
        let rows_past_the_buffer = [
            (POSITIONS_PER_BUFFER..row_count).step_by(2).collect(),
            (POSITIONS_PER_BUFFER + 7..row_count).collect::<Vec<u64>>(),
        ];

        let gathered = rows_past_the_buffer.clone().map(|rows| {
            let builder = DeletionBitmapBuilder::new(row_count, &mut allocator);
            builder.add_range(end_of_first_buffer.clone()).unwrap();
            builder.add_ascending_positions(rows).unwrap();
            list_gathered(&builder)
        });

        for (gathered, rows) in gathered.iter().zip(rows_past_the_buffer) {
            let expected: Vec<u64> = end_of_first_buffer.clone().chain(rows).collect();
            assert_eq!(*gathered, expected);
        }
    }

    #[test]
    fn a_builder_in_ring_memory_some_other_data_was_in_starts_with_no_position_deleted() {
        init_test_free_pool(1);
        let mut allocator = SlabAllocator::new(false);
        allocator
            .get_slab_of_size(4096, false)
            .as_mut_slice()
            .fill(0xFF);

        let builder = DeletionBitmapBuilder::new(20_000, &mut allocator);

        assert!(list_gathered(&builder).is_empty());
    }

    #[test]
    fn the_ring_has_every_buffer_of_a_builder_back_once_it_is_dropped() {
        init_test_free_pool(4);
        let mut allocator = SlabAllocator::new(true);
        let builder = DeletionBitmapBuilder::new(POSITIONS_PER_BUFFER + 300, &mut allocator);
        let bitmap = read_encoding(&builder.encode());
        drop(allocator);
        let free_while_the_builder_is_held = take_free_buffers();
        for &buffer in &free_while_the_builder_is_held {
            memory_ctx().push_free_idx(buffer, false);
        }

        drop(builder);

        assert_eq!(free_while_the_builder_is_held.len(), 2);
        assert_eq!(take_free_buffers().len(), 4);
        assert!(!bitmap.any_deleted_in(0..u64::MAX));
    }

    #[test]
    fn an_encoded_bitmap_reads_back_as_the_positions_it_was_planned_from() {
        let mut positions: RoaringTreemap = (0..70_000u64).filter(|p| p % 3 == 0).collect();
        positions.extend([200_000, 200_017]);
        positions.insert_range(300_000..300_500);
        let words = build_words_of(&positions, 400_000);

        let (plan, bytes) = encode_words(&words);

        let kinds: Vec<ContainerKind> = plan.containers.iter().map(|c| c.kind).collect();
        let read = read_bitmap_bytes(bytes.clone());
        assert_eq!(
            read.list_deleted_in(0..400_000),
            positions.iter().collect::<Vec<_>>()
        );
        assert_eq!(
            RoaringTreemap::deserialize_from(&bytes[..]).unwrap(),
            positions
        );
        assert!(kinds.contains(&ContainerKind::Array));
        assert!(kinds.contains(&ContainerKind::Bitmap));
        assert!(kinds.contains(&ContainerKind::Runs));
    }

    #[test]
    fn positions_past_the_first_32_bits_are_encoded_under_their_own_bitmap() {
        let high_word = (1u64 << 32) / WORD_BITS;
        let word_count = high_word + 2_000;
        let load = |index: u64| match index {
            0 => 0b1000,
            index if index == high_word => 1 << 5,
            index if index == high_word + 1_999 => 1 << 63,
            _ => 0,
        };

        let (_, bytes) = encode(word_count, load);

        let expected = [3, (1 << 32) + 5, (1 << 32) + 2_000 * 64 - 1];
        let read = read_bitmap_bytes(bytes.clone());
        let by_the_crate = RoaringTreemap::deserialize_from(&bytes[..]).unwrap();
        assert_eq!(read.list_deleted_in(0..u64::MAX), expected);
        assert_eq!(by_the_crate.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn runs_that_end_at_a_word_a_container_and_the_last_position_are_encoded_as_runs() {
        let mut positions = RoaringTreemap::new();
        positions.insert_range(60..64);
        positions.insert_range(64..200);
        positions.insert_range(65_000..65_536);
        positions.insert_range(65_536..65_540);
        positions.insert_range(131_000..131_072);
        let words = build_words_of(&positions, 131_072);

        let (plan, bytes) = encode_words(&words);

        let read = read_bitmap_bytes(bytes);
        assert_eq!(
            read.list_deleted_in(0..131_072),
            positions.iter().collect::<Vec<_>>()
        );
        assert!(
            plan.containers
                .iter()
                .all(|container| container.kind == ContainerKind::Runs)
        );
    }

    #[test]
    fn no_position_is_encoded_as_a_bitmap_of_no_container() {
        let (plan, bytes) = encode_words(&[0u64; 2000]);

        let read = read_bitmap_bytes(bytes.clone());

        assert_eq!(bytes.len(), 8);
        assert!(plan.containers.is_empty());
        assert!(!read.any_deleted_in(0..u64::MAX));
    }

    #[test]
    fn few_runs_are_encoded_as_fewer_bytes_than_their_positions() {
        let mut positions = RoaringTreemap::new();
        for start in (0..60_000u64).step_by(100) {
            positions.insert_range(start..start + 4);
        }
        let scattered: RoaringTreemap = (0..60_000u64).step_by(25).collect();

        let (_, in_runs) = encode_words(&build_words_of(&positions, 65_536));
        let (_, as_positions) = encode_words(&build_words_of(&scattered, 65_536));

        assert_eq!(positions.len(), scattered.len());
        assert_eq!(in_runs.len(), 8 + 4 + 4 + 1 + 4 + 2 + 600 * 4);
        assert_eq!(as_positions.len(), 8 + 4 + 8 + 8 + 2400 * 2);
    }

    #[test]
    fn generated_words_are_encoded_as_a_bitmap_the_roaring_crate_reads() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20 {
            // Words of scattered bits, of nearly every bit, of none, and of
            // whole runs, a stretch of each.
            let mut words = Vec::new();
            for _ in 0..8 {
                let stretch = 1 + next_random(&mut state) % 1_500;
                let kind = next_random(&mut state) % 4;
                words.extend((0..stretch).map(|_| match kind {
                    0 => {
                        next_random(&mut state) & next_random(&mut state) & next_random(&mut state)
                    }
                    1 => next_random(&mut state) | next_random(&mut state),
                    2 => 0,
                    _ => u64::MAX,
                }));
            }

            let (_, bytes) = encode_words(&words);

            let expected: Vec<u64> = (0..words.len() as u64 * WORD_BITS)
                .filter(|position| {
                    words[(position / WORD_BITS) as usize] >> (position % WORD_BITS) & 1 == 1
                })
                .collect();
            let by_the_crate = RoaringTreemap::deserialize_from(&bytes[..]).unwrap();
            let read = read_bitmap_bytes(bytes);
            assert_eq!(by_the_crate.iter().collect::<Vec<_>>(), expected);
            assert_eq!(read.list_deleted_in(0..u64::MAX), expected);
        }
    }
}
