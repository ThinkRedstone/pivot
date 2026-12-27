//! Checking a deletion vector blob as a scan's deleted positions.
//!
//! The blob is `[length: u32 BE][magic: D1 D3 39 64][vector][crc: u32 BE]`,
//! where `length` counts the magic and the vector and the CRC-32 covers them
//! both. The vector is a 64-bit roaring bitmap in the portable format, which
//! is the form a scan reads deleted positions in (see
//! [`parquet_engine::DeletionBitmap`]).
//!
//! So nothing is decoded: the frame and the CRC are checked where a read
//! left the blob's bytes ([`check_deletion_vector`]), front to back, and
//! the scan copies the vector it frames to where it reads it. They are
//! checked every time the blob is read.

use bytes::Bytes;
use dispatch::memory::{MultiBufferReader, ReaderPosition};
use parquet_engine::CheckedRoaringBitmap;

const MAGIC: [u8; 4] = [0xD1, 0xD3, 0x39, 0x64];
/// How many bytes frame the vector: the length, the magic and the CRC.
const LENGTH_BYTES: usize = 4;
const CRC_BYTES: usize = 4;

/// Check `blob`, the bytes of a deletion vector blob in the pieces a read
/// handed them back as, to frame the positions deleted from a data file of
/// `row_count` rows.
pub(crate) fn check_deletion_vector(
    blob: &[Bytes],
    row_count: u64,
) -> Result<CheckedRoaringBitmap, String> {
    let blob_len: usize = blob.iter().map(Bytes::len).sum();
    let ends_short = |short: usize| format!("it ends {short} bytes short");
    if blob_len < LENGTH_BYTES {
        return Err(ends_short(LENGTH_BYTES - blob_len));
    }
    let mut position = ReaderPosition::default();
    let mut reader = MultiBufferReader::new(blob, &mut position);
    let length = u32::from_be_bytes(reader.read_fixed_slice()) as usize;
    let framed_len = LENGTH_BYTES + length + CRC_BYTES;
    if blob_len < framed_len {
        return Err(ends_short(framed_len - blob_len));
    }
    if blob_len > framed_len {
        return Err(format!(
            "{} bytes follow the CRC of a {length}-byte vector",
            blob_len - framed_len
        ));
    }
    let body = reader.copy_out_buffers(length);
    let stored_crc = u32::from_be_bytes(reader.read_fixed_slice());
    let mut crc = crc32fast::Hasher::new();
    for piece in &body {
        crc.update(piece);
    }
    let computed_crc = crc.finalize();
    if computed_crc != stored_crc {
        return Err(format!(
            "CRC mismatch: computed {computed_crc:#010x}, stored {stored_crc:#010x}"
        ));
    }
    if length < MAGIC.len() {
        return Err(ends_short(MAGIC.len() - length));
    }
    let mut position = ReaderPosition::default();
    let magic: [u8; 4] = MultiBufferReader::new(&body, &mut position).read_fixed_slice();
    if magic != MAGIC {
        return Err("the magic bytes are wrong".to_string());
    }
    CheckedRoaringBitmap::check(&body, MAGIC.len()..length, row_count)
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use roaring::RoaringTreemap;

    /// The blob of a deletion vector of `positions`, framed as Iceberg
    /// frames it.
    fn blob_of(positions: &RoaringTreemap) -> Vec<u8> {
        let mut body = MAGIC.to_vec();
        positions.serialize_into(&mut body).unwrap();
        frame(&body)
    }

    /// `body`, the magic and the vector of a blob, with its length and CRC.
    fn frame(body: &[u8]) -> Vec<u8> {
        let mut blob = (body.len() as u32).to_be_bytes().to_vec();
        blob.extend(body);
        blob.extend(crc32fast::hash(body).to_be_bytes());
        blob
    }

    /// The positions `blob` deletes, as a read hands it back when it crosses
    /// pieces of `piece_len` bytes of the cache: those of the vector the
    /// check found in it.
    fn open(blob: &[u8], piece_len: usize, row_count: u64) -> Result<Vec<u64>, String> {
        let pieces: Vec<Bytes> = blob.chunks(piece_len).map(Bytes::copy_from_slice).collect();
        let checked = check_deletion_vector(&pieces, row_count)?;
        let vector = checked.get_pieces().concat();
        let positions = RoaringTreemap::deserialize_from(&vector[..]).unwrap();
        Ok(positions.iter().collect())
    }

    #[test]
    fn finds_array_bitmap_and_run_containers_in_a_blob_held_whole_or_in_pieces() {
        let mut positions: RoaringTreemap = (0..70_000u64).filter(|p| p % 3 == 0).collect();
        positions.extend([200_000, 200_017, (1 << 32) + 9]);
        positions.insert_range(300_000..300_500);
        positions.optimize();
        let blob = blob_of(&positions);

        let whole = open(&blob, blob.len(), (1 << 32) + 10).unwrap();
        let in_pieces = open(&blob, 4096, (1 << 32) + 10).unwrap();

        assert_eq!(whole, positions.iter().collect::<Vec<_>>());
        assert_eq!(in_pieces, whole);
    }

    #[test]
    fn refuses_a_blob_whose_crc_does_not_match() {
        let mut blob = blob_of(&[3u64, 7].into_iter().collect());
        let last = blob.len() - 1;
        blob[last] ^= 1;

        let error = open(&blob, 5, 10).unwrap_err();

        assert!(error.contains("CRC mismatch"), "{error}");
    }

    #[test]
    fn refuses_a_position_outside_the_data_file() {
        let blob = blob_of(&[3u64, 12].into_iter().collect());

        let error = open(&blob, blob.len(), 10).unwrap_err();

        assert!(error.contains("position 12"), "{error}");
    }

    #[test]
    fn refuses_a_blob_cut_short_or_run_on() {
        let blob = blob_of(&[3u64, 12].into_iter().collect());
        let mut longer = blob.clone();
        longer.push(0);

        let short = open(&blob[..blob.len() - 3], 64, 100).unwrap_err();
        let long = open(&longer, 64, 100).unwrap_err();
        let empty = open(&[], 64, 100).unwrap_err();

        assert!(short.contains("3 bytes short"), "{short}");
        assert!(long.contains("1 bytes follow"), "{long}");
        assert!(empty.contains("4 bytes short"), "{empty}");
    }

    #[test]
    fn refuses_a_framed_vector_that_is_no_roaring_bitmap() {
        let mut wrong_magic = vec![0xD1, 0xD3, 0x39, 0x65];
        RoaringTreemap::new()
            .serialize_into(&mut wrong_magic)
            .unwrap();
        let mut cut_vector = MAGIC.to_vec();
        cut_vector.extend(1u64.to_le_bytes());
        let mut unknown_cookie = cut_vector.clone();
        unknown_cookie.extend([0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);

        let wrong_magic = open(&frame(&wrong_magic), 64, 100).unwrap_err();
        let cut_vector = open(&frame(&cut_vector), 64, 100).unwrap_err();
        let unknown_cookie = open(&frame(&unknown_cookie), 64, 100).unwrap_err();
        let no_magic = open(&frame(&[0xD1]), 64, 100).unwrap_err();

        assert!(wrong_magic.contains("magic"), "{wrong_magic}");
        assert!(cut_vector.contains("4 bytes short"), "{cut_vector}");
        assert!(
            unknown_cookie.contains("unknown bitmap cookie"),
            "{unknown_cookie}"
        );
        assert!(no_magic.contains("3 bytes short"), "{no_magic}");
    }
}
