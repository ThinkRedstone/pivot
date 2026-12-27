//! Keeping the values a bit mask marks, in place: the rows a decoder has just
//! written, of which a table format deleted some.
//!
//! The values move to the front in order, a word of the mask (64 values) at
//! a time. A word that keeps every value moves as one copy, or not at all
//! while no value has been dropped before it, and a word that keeps none is
//! passed over. Any other word is packed by the width of its values: where
//! the target has a shuffle for values that narrow, a few at a time by a
//! shuffle looked up from their bits of the mask; otherwise eight in one
//! copy where a byte of the mask keeps all eight, and in pairs or one by
//! one where it does not.
//!
//! Bits are packed a word at a time as well: the bits a word of the mask
//! keeps are gathered at its low end and appended to those kept so far.

use arrow_buffer::{ArrowNativeType, BooleanBuffer};

/// Keeps the values of `values` whose bit of `live` is set, one bit per
/// value, at the front of `values` in their order, and returns how many
/// there are. The values past them are left unspecified.
pub fn retain_live_values<T: ArrowNativeType>(values: &mut [T], live: &BooleanBuffer) -> usize {
    assert_eq!(values.len(), live.len(), "one bit per value");
    let values = values.as_mut_ptr();
    let chunks = live.bit_chunks();
    let mut kept = 0;
    let mut first = 0;
    for word in chunks.iter() {
        if word == u64::MAX {
            if kept != first {
                // SAFETY: the word's 64 values are in the slice, and so are
                // the 64 slots from `kept`, which is below `first`.
                unsafe { std::ptr::copy(values.add(first), values.add(kept), 64) };
            }
            kept += 64;
        } else if word != 0 {
            // SAFETY: the word's 64 values are in the slice, from `first`,
            // and `kept` counts the values kept of those before `first`.
            kept = unsafe { pack_word(values, first, kept, word) };
        }
        first += 64;
    }
    let remainder = chunks.remainder_bits();
    for bit in 0..chunks.remainder_len() {
        // SAFETY: `first + bit` is below the slice's length, one value per
        // bit of the mask, and `kept` is no more.
        unsafe { *values.add(kept) = *values.add(first + bit) };
        kept += (remainder >> bit & 1) as usize;
    }
    kept
}

/// Packs the values `word` keeps of the 64 from `first` to where the kept
/// ones end so far, `kept`, and returns where they end then. The values
/// from there up to `first + 64` are left unspecified.
///
/// # Safety
///
/// `values` points at `first + 64` values at least, and `kept` is at most
/// `first`.
#[inline(always)]
unsafe fn pack_word<T: ArrowNativeType>(
    values: *mut T,
    first: usize,
    kept: usize,
    word: u64,
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    match size_of::<T>() {
        // SAFETY: the caller's, with values of the width each takes.
        1 => return unsafe { avx2::pack_word_of_1_byte_values(values.cast(), first, kept, word) },
        2 => return unsafe { avx2::pack_word_of_2_byte_values(values.cast(), first, kept, word) },
        4 => return unsafe { avx2::pack_word_of_4_byte_values(values.cast(), first, kept, word) },
        8 => return unsafe { avx2::pack_word_of_8_byte_values(values.cast(), first, kept, word) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    match size_of::<T>() {
        // SAFETY: the caller's, with values of the width each takes.
        1 => return unsafe { neon::pack_word_of_1_byte_values(values.cast(), first, kept, word) },
        2 => return unsafe { neon::pack_word_of_2_byte_values(values.cast(), first, kept, word) },
        4 => return unsafe { neon::pack_word_of_4_byte_values(values.cast(), first, kept, word) },
        _ => {}
    }
    // SAFETY: the caller's.
    unsafe { pack_word_of_any_width(values, first, kept, word) }
}

/// The most values a word keeps for them to move one by one, each found by
/// its bit: past a quarter of the word, going through the word's bytes is
/// faster.
const MOST_KEPT_ONE_BY_ONE: u32 = 16;

/// [`pack_word`] with no shuffle, for values of any width.
///
/// # Safety
///
/// As [`pack_word`].
#[inline(always)]
unsafe fn pack_word_of_any_width<T: Copy>(
    values: *mut T,
    first: usize,
    mut kept: usize,
    word: u64,
) -> usize {
    if word.count_ones() <= MOST_KEPT_ONE_BY_ONE {
        let mut left = word;
        while left != 0 {
            let bit = left.trailing_zeros() as usize;
            // SAFETY: `first + bit` is one of the word's 64 values, and
            // `kept` is no more.
            unsafe { *values.add(kept) = *values.add(first + bit) };
            kept += 1;
            left &= left - 1;
        }
        return kept;
    }
    for byte in 0..8 {
        let mask = (word >> (byte * 8)) as usize & 0xff;
        let from = first + byte * 8;
        if mask == 0xff {
            // SAFETY: the byte's eight values are of the word's 64, and
            // `kept` is at most `from`.
            unsafe { std::ptr::copy(values.add(from), values.add(kept), 8) };
            kept += 8;
            continue;
        }
        for pair in 0..4 {
            let keeps_first = mask >> (pair * 2) & 1;
            let keeps_second = mask >> (pair * 2 + 1) & 1;
            // Each value is written where the kept ones end, and stays
            // there only when its bit moves that end past it.
            //
            // SAFETY: the pair's two values are of the word's 64. `kept` is
            // at most where the pair starts, so the first write leaves the
            // second value as it was, and the second write is no further
            // than that value.
            unsafe {
                *values.add(kept) = *values.add(from + pair * 2);
                *values.add(kept + keeps_first) = *values.add(from + pair * 2 + 1);
            }
            kept += keeps_first + keeps_second;
        }
    }
    kept
}

/// For every mask of `SLOTS / width` values, each taking `width` slots, the
/// slots of the values it keeps, in order, from the front.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
const fn list_kept_slots<const MASKS: usize, const SLOTS: usize>(
    width: usize,
) -> [[u8; SLOTS]; MASKS] {
    let mut slots = [[0; SLOTS]; MASKS];
    let mut mask = 0;
    while mask < MASKS {
        let mut kept = 0;
        let mut value = 0;
        while value < SLOTS / width {
            if mask >> value & 1 == 1 {
                let mut slot = 0;
                while slot < width {
                    slots[mask][kept * width + slot] = (value * width + slot) as u8;
                    slot += 1;
                }
                kept += 1;
            }
            value += 1;
        }
        mask += 1;
    }
    slots
}

/// For every mask of eight values, the positions of the values it keeps, in
/// order, from the front.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
static KEPT_POSITIONS_OF_EIGHT: [[u8; 8]; 256] = list_kept_slots(1);

/// [`pack_word`] by the shuffles of AVX2, each looked up from the bits of
/// the mask over the values it packs. Every shuffle reads its values whole
/// before it writes as many slots from where the kept ones end, which is at
/// most where those values start: a write never reaches a value not yet
/// read.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::{KEPT_POSITIONS_OF_EIGHT, list_kept_slots};
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi8, _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi8,
        _mm_shuffle_epi8, _mm_storel_epi64, _mm_storeu_si128, _mm_unpacklo_epi8,
        _mm256_cvtepu8_epi32, _mm256_loadu_si256, _mm256_permutevar8x32_epi32, _mm256_storeu_si256,
    };

    /// For every mask of four 8-byte values, the 4-byte halves of the values
    /// it keeps, in order, from the front.
    static KEPT_HALVES_OF_FOUR: [[u32; 8]; 16] = {
        let narrow: [[u8; 8]; 16] = list_kept_slots(2);
        let mut halves = [[0; 8]; 16];
        let mut mask = 0;
        while mask < 16 {
            let mut half = 0;
            while half < 8 {
                halves[mask][half] = narrow[mask][half] as u32;
                half += 1;
            }
            mask += 1;
        }
        halves
    };

    /// Eight values per shuffle.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word).
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_1_byte_values(
        values: *mut u8,
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask = (word >> (byte * 8)) as u8;
            // SAFETY: the table holds eight positions for every mask; the
            // eight values read are of the word's 64, and the eight slots
            // written start at `kept`, at most where those values start.
            unsafe {
                let positions = KEPT_POSITIONS_OF_EIGHT[mask as usize].as_ptr() as *const __m128i;
                let positions = _mm_loadl_epi64(positions);
                let read = _mm_loadl_epi64(values.add(first + byte * 8) as *const __m128i);
                let packed = _mm_shuffle_epi8(read, positions);
                _mm_storel_epi64(values.add(kept) as *mut __m128i, packed);
            }
            kept += mask.count_ones() as usize;
        }
        kept
    }

    /// Eight values per shuffle.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word), in values of 2 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_2_byte_values(
        values: *mut [u8; 2],
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask = (word >> (byte * 8)) as u8;
            // SAFETY: the table holds eight positions for every mask; the
            // eight values read are of the word's 64, and the eight slots
            // written start at `kept`, at most where those values start.
            unsafe {
                let positions = KEPT_POSITIONS_OF_EIGHT[mask as usize].as_ptr() as *const __m128i;
                let low_bytes = _mm_loadl_epi64(positions);
                let low_bytes = _mm_add_epi8(low_bytes, low_bytes);
                let high_bytes = _mm_add_epi8(low_bytes, _mm_set1_epi8(1));
                let bytes = _mm_unpacklo_epi8(low_bytes, high_bytes);
                let read = _mm_loadu_si128(values.add(first + byte * 8) as *const __m128i);
                let packed = _mm_shuffle_epi8(read, bytes);
                _mm_storeu_si128(values.add(kept) as *mut __m128i, packed);
            }
            kept += mask.count_ones() as usize;
        }
        kept
    }

    /// Eight values per shuffle.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word), in values of 4 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_4_byte_values(
        values: *mut [u8; 4],
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask = (word >> (byte * 8)) as u8;
            // SAFETY: the table holds eight positions for every mask; the
            // eight values read are of the word's 64, and the eight slots
            // written start at `kept`, at most where those values start.
            unsafe {
                let positions = KEPT_POSITIONS_OF_EIGHT[mask as usize].as_ptr() as *const __m128i;
                let positions = _mm256_cvtepu8_epi32(_mm_loadl_epi64(positions));
                let read = _mm256_loadu_si256(values.add(first + byte * 8) as *const __m256i);
                let packed = _mm256_permutevar8x32_epi32(read, positions);
                _mm256_storeu_si256(values.add(kept) as *mut __m256i, packed);
            }
            kept += mask.count_ones() as usize;
        }
        kept
    }

    /// Eight values in one copy where a byte of the mask keeps all eight,
    /// and four per shuffle where it does not.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word), in values of 8 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_8_byte_values(
        values: *mut [u8; 8],
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask_of_eight = (word >> (byte * 8)) as usize & 0xff;
            let from = first + byte * 8;
            if mask_of_eight == 0xff {
                // SAFETY: the byte's eight values are of the word's 64, and
                // `kept` is at most `from`.
                unsafe { std::ptr::copy(values.add(from), values.add(kept), 8) };
                kept += 8;
                continue;
            }
            for half in 0..2 {
                let mask = mask_of_eight >> (half * 4) & 0xf;
                // SAFETY: the table holds eight halves for every mask; the
                // four values read are of the word's 64, and the four slots
                // written start at `kept`, at most where those values start.
                unsafe {
                    let halves = KEPT_HALVES_OF_FOUR[mask].as_ptr() as *const __m256i;
                    let halves = _mm256_loadu_si256(halves);
                    let read = _mm256_loadu_si256(values.add(from + half * 4) as *const __m256i);
                    let packed = _mm256_permutevar8x32_epi32(read, halves);
                    _mm256_storeu_si256(values.add(kept) as *mut __m256i, packed);
                }
                kept += mask.count_ones() as usize;
            }
        }
        kept
    }
}

/// [`pack_word`] by the table lookups of NEON, each looked up from the bits
/// of the mask over the values it packs. Every lookup reads its values
/// whole before it writes as many slots from where the kept ones end, which
/// is at most where those values start: a write never reaches a value not
/// yet read.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{KEPT_POSITIONS_OF_EIGHT, list_kept_slots};
    use std::arch::aarch64::{
        vadd_u8, vcombine_u8, vdup_n_u8, vld1_u8, vld1q_u8, vqtbl1q_u8, vst1_u8, vst1q_u8,
        vtbl1_u8, vzip1_u8, vzip2_u8,
    };

    /// For every mask of four 4-byte values, the bytes of the values it
    /// keeps, in order, from the front.
    static KEPT_BYTES_OF_FOUR: [[u8; 16]; 16] = list_kept_slots(4);

    /// Eight values per lookup.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word).
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_1_byte_values(
        values: *mut u8,
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask = (word >> (byte * 8)) as u8;
            // SAFETY: the table holds eight positions for every mask; the
            // eight values read are of the word's 64, and the eight slots
            // written start at `kept`, at most where those values start.
            unsafe {
                let positions = vld1_u8(KEPT_POSITIONS_OF_EIGHT[mask as usize].as_ptr());
                let read = vld1_u8(values.add(first + byte * 8));
                vst1_u8(values.add(kept), vtbl1_u8(read, positions));
            }
            kept += mask.count_ones() as usize;
        }
        kept
    }

    /// Eight values per lookup.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word), in values of 2 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_2_byte_values(
        values: *mut [u8; 2],
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask = (word >> (byte * 8)) as u8;
            // SAFETY: the table holds eight positions for every mask; the
            // eight values read are of the word's 64, and the eight slots
            // written start at `kept`, at most where those values start.
            unsafe {
                let positions = vld1_u8(KEPT_POSITIONS_OF_EIGHT[mask as usize].as_ptr());
                let low_bytes = vadd_u8(positions, positions);
                let high_bytes = vadd_u8(low_bytes, vdup_n_u8(1));
                let bytes = vcombine_u8(
                    vzip1_u8(low_bytes, high_bytes),
                    vzip2_u8(low_bytes, high_bytes),
                );
                let read = vld1q_u8(values.add(first + byte * 8) as *const u8);
                vst1q_u8(values.add(kept) as *mut u8, vqtbl1q_u8(read, bytes));
            }
            kept += mask.count_ones() as usize;
        }
        kept
    }

    /// Eight values in one copy where a byte of the mask keeps all eight,
    /// and four per lookup where it does not.
    ///
    /// # Safety
    ///
    /// As [`pack_word`](super::pack_word), in values of 4 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack_word_of_4_byte_values(
        values: *mut [u8; 4],
        first: usize,
        mut kept: usize,
        word: u64,
    ) -> usize {
        for byte in 0..8 {
            let mask_of_eight = (word >> (byte * 8)) as usize & 0xff;
            let from = first + byte * 8;
            if mask_of_eight == 0xff {
                // SAFETY: the byte's eight values are of the word's 64, and
                // `kept` is at most `from`.
                unsafe { std::ptr::copy(values.add(from), values.add(kept), 8) };
                kept += 8;
                continue;
            }
            for half in 0..2 {
                let mask = mask_of_eight >> (half * 4) & 0xf;
                // SAFETY: the table holds sixteen bytes for every mask; the
                // four values read are of the word's 64, and the four slots
                // written start at `kept`, at most where those values start.
                unsafe {
                    let bytes = vld1q_u8(KEPT_BYTES_OF_FOUR[mask].as_ptr());
                    let read = vld1q_u8(values.add(from + half * 4) as *const u8);
                    vst1q_u8(values.add(kept) as *mut u8, vqtbl1q_u8(read, bytes));
                }
                kept += mask.count_ones() as usize;
            }
        }
        kept
    }
}

/// Keeps the bits of `bits` whose bit of `live` is set, of the first
/// `live.len()` bits, packed at the front in order, and returns how many
/// there are. The bits past them are cleared up to `live.len()`.
pub fn retain_live_bits(bits: &mut [u8], live: &BooleanBuffer) -> usize {
    let chunks = live.bit_chunks();
    let mut kept = KeptBits::default();
    for (index, live_word) in chunks.iter().enumerate() {
        if live_word == 0 {
            continue;
        }
        let word = &bits[index * 8..index * 8 + 8];
        let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
        if live_word == u64::MAX {
            kept.append(bits, word, 64);
        } else {
            kept.append(bits, gather_bits(word, live_word), live_word.count_ones());
        }
    }
    let remainder_len = chunks.remainder_len();
    if remainder_len != 0 {
        let first_byte = chunks.chunk_len() * 8;
        let mut word = [0; 8];
        let bytes = remainder_len.div_ceil(8);
        word[..bytes].copy_from_slice(&bits[first_byte..first_byte + bytes]);
        let live_word = chunks.remainder_bits();
        let gathered = gather_bits(u64::from_le_bytes(word), live_word);
        kept.append(bits, gathered, live_word.count_ones());
    }
    kept.finish(bits, live.len())
}

/// The bits kept so far of a bitmap being packed in place: whole words of
/// them written back to the bitmap's front, and the rest held.
#[derive(Default)]
struct KeptBits {
    /// How many bytes of whole words are written.
    written_bytes: usize,
    /// The bits kept past the written words, from the lowest up, and zeros.
    held: u64,
    /// How many bits `held` holds, fewer than 64.
    held_len: u32,
}

impl KeptBits {
    /// Take in the lowest `count` bits of `gathered`, which is zero past
    /// them. They were gathered of bits that `bits` holds no further than
    /// any bit still to gather, so the word they complete, if they complete
    /// one, is written over bits already gathered.
    #[inline(always)]
    fn append(&mut self, bits: &mut [u8], gathered: u64, count: u32) {
        let filled = self.held | gathered << self.held_len;
        let len = self.held_len + count;
        if len < 64 {
            self.held = filled;
            self.held_len = len;
            return;
        }
        bits[self.written_bytes..self.written_bytes + 8].copy_from_slice(&filled.to_le_bytes());
        self.written_bytes += 8;
        // The bits of `gathered` that did not fit: none of them when it was
        // shifted by nothing, which a shift by 64 cannot say.
        self.held = gathered >> 1 >> (63 - self.held_len);
        self.held_len = len - 64;
    }

    /// Write the held bits after the written words and clear the bits past
    /// them up to bit `len` of `bits`, leaving the bits from `len` on as
    /// they are. Returns how many bits were kept.
    fn finish(self, bits: &mut [u8], len: usize) -> usize {
        let kept = self.written_bytes * 8 + self.held_len as usize;
        let end_byte = len.div_ceil(8);
        let bits_of_last_byte = len % 8;
        let left_as_is = match bits_of_last_byte {
            0 => 0,
            _ => bits[end_byte - 1] & (u8::MAX << bits_of_last_byte),
        };
        let unwritten = &mut bits[self.written_bytes..end_byte];
        let held_bytes = unwritten.len().min(8);
        unwritten[..held_bytes].copy_from_slice(&self.held.to_le_bytes()[..held_bytes]);
        unwritten[held_bytes..].fill(0);
        if bits_of_last_byte != 0 {
            bits[end_byte - 1] |= left_as_is;
        }
        kept
    }
}

/// The bits of `word` at the set bits of `mask`, in order, from the lowest
/// bit up, and zeros past them.
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
#[inline(always)]
fn gather_bits(word: u64, mask: u64) -> u64 {
    // SAFETY: this function is compiled only where the whole build has BMI2.
    unsafe { std::arch::x86_64::_pext_u64(word, mask) }
}

/// The most clear bits of a mask for the gaps they leave to be closed one
/// by one: past that many, moving every bit a power of two at a time is
/// faster.
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
const MOST_GAPS_CLOSED_ONE_BY_ONE: u32 = 8;

/// The bits of `word` at the set bits of `mask`, in order, from the lowest
/// bit up, and zeros past them.
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline(always)]
fn gather_bits(word: u64, mask: u64) -> u64 {
    if (!mask).count_ones() <= MOST_GAPS_CLOSED_ONE_BY_ONE {
        // The bit at each clear bit of the mask is dropped and those above
        // it move down by one, from the highest clear bit to the lowest, so
        // the positions of the ones still to drop stay as the mask has them.
        let mut word = word;
        let mut dropped = !mask;
        while dropped != 0 {
            let below = (1 << dropped.ilog2()) - 1;
            word = word & below | word >> 1 & !below;
            dropped &= below;
        }
        return word;
    }
    // Every bit moves down by the number of clear bits of the mask below
    // it, a power of two at a time: each round finds the bits with an odd
    // number of clear bits below them still to cross, by a prefix XOR of
    // the clear bits, and moves them.
    let mut word = word & mask;
    let mut mask = mask;
    let mut clear_below = !mask << 1;
    for round in 0..6 {
        let mut odd = clear_below ^ clear_below << 1;
        odd ^= odd << 2;
        odd ^= odd << 4;
        odd ^= odd << 8;
        odd ^= odd << 16;
        odd ^= odd << 32;
        let moving = odd & mask;
        mask = mask ^ moving | moving >> (1 << round);
        let moved = word & moving;
        word = word ^ moved | moved >> (1 << round);
        clear_below &= !odd;
    }
    word
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::i256;

    /// Whether a mask that keeps one value in `one_in`, scattered, keeps the
    /// one at `index`.
    fn keeps_scattered(index: usize, one_in: u64) -> bool {
        let mixed = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (mixed >> 32).is_multiple_of(one_in)
    }

    /// The masks the tests keep by. Over every length up to 200 and a few
    /// longer, each starting at every bit of a byte: all, none, few, most,
    /// every other, runs, all but the first, and scattered ones that keep
    /// and that drop one value in two, in eight and in fifty. And every
    /// mask of eight values, over and over along three words.
    fn list_masks() -> impl Iterator<Item = BooleanBuffer> {
        let keeps: [fn(usize) -> bool; 13] = [
            |_| true,
            |_| false,
            |index| index % 97 == 5,
            |index| index % 97 != 5,
            |index| index % 2 == 0,
            |index| index / 70 % 2 == 0,
            |index| index != 0,
            |index| keeps_scattered(index, 2),
            |index| keeps_scattered(index, 8),
            |index| !keeps_scattered(index, 8),
            |index| keeps_scattered(index, 50),
            |index| !keeps_scattered(index, 50),
            |index| index / 70 % 2 == 0 && !keeps_scattered(index, 8),
        ];
        let lengths = (0..=200).chain([1000, 4099, 8192]);
        let sliced = lengths.flat_map(move |len| {
            (0..8).flat_map(move |offset| {
                keeps.into_iter().map(move |keep| {
                    let keep_past_offset = |bit| bit >= offset && keep(bit - offset);
                    BooleanBuffer::collect_bool(offset + len, keep_past_offset).slice(offset, len)
                })
            })
        });
        let of_one_byte =
            (0..=u8::MAX).map(|mask| BooleanBuffer::new(vec![mask; 24].into(), 0, 192));
        sliced.chain(of_one_byte)
    }

    /// The bytes of the value at `index`: no two of them alike, nor like
    /// the bytes of the values near it.
    fn spread_bytes<const WIDTH: usize>(index: usize) -> [u8; WIDTH] {
        std::array::from_fn(|byte| (index * 31 + byte * 97 + index / 251 + 1) as u8)
    }

    fn check_values<T: ArrowNativeType, const WIDTH: usize>(make_value: fn([u8; WIDTH]) -> T) {
        for live in list_masks() {
            let source: Vec<T> = (0..live.len())
                .map(|index| make_value(spread_bytes(index)))
                .collect();
            let expected: Vec<T> = live.set_indices().map(|index| source[index]).collect();
            let mut values = source;

            let kept = retain_live_values(&mut values, &live);

            assert_eq!(&values[..kept], &expected[..], "{} values", live.len());
        }
    }

    #[test]
    fn keeps_the_marked_values_of_1_byte() {
        check_values(u8::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_values_of_2_bytes() {
        check_values(u16::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_values_of_4_bytes() {
        check_values(u32::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_values_of_8_bytes() {
        check_values(u64::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_values_of_16_bytes() {
        check_values(u128::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_values_of_32_bytes() {
        check_values(i256::from_le_bytes);
    }

    #[test]
    fn keeps_the_marked_bits() {
        for live in list_masks() {
            let len = live.len();
            let source =
                BooleanBuffer::collect_bool(len + 9, |bit| bit >= len || keeps_scattered(bit, 2));
            let expected: Vec<bool> = live
                .set_indices()
                .map(|index| source.value(index))
                .collect();
            let mut bits = source.values().to_vec();

            let kept = retain_live_bits(&mut bits, &live);

            let packed = BooleanBuffer::new(bits.into(), 0, len + 9);
            let kept_bits: Vec<bool> = packed.slice(0, kept).iter().collect();
            assert_eq!(kept_bits, expected, "{len} bits");
            assert_eq!(packed.slice(kept, len - kept).count_set_bits(), 0);
            assert_eq!(packed.slice(len, 9).count_set_bits(), 9);
        }
    }
}
