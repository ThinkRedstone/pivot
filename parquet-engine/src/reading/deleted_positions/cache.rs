//! Keeping the deleted rows a scan gathered of a data file, for the scans
//! after it to read as few of the file's deleted positions again as the
//! table's deletes since leave them to.
//!
//! The rows are kept in the cache of deleted rows (see
//! [`dispatch::memory::DeletedRows`]), which lets go of them as it does of
//! pages. It keeps one roaring bitmap per data file (see
//! [`crate::types::deletion_bitmap`]), which takes what the deleted
//! positions take and not a bit per row of the file, and a scan reads it
//! where the cache holds it. The data file is identified as the caches
//! identify a file (see [`OpenFile`]). Beside the bitmap are the objects it
//! was gathered from, each named by where the table's metadata says it is
//! stored and which of its bytes hold the file's positions. No object is
//! opened to ask for the rows.
//!
//! A scan compares the objects the bitmap kept for a data file covers with
//! those the table names for the data file now (see [`CachedDeletedRows`]):
//!
//! - The same objects: the bitmap is the data file's deleted rows, and the
//!   scan reads nothing.
//! - Some of them and no other: the scan reads only the objects the bitmap
//!   does not cover, adds their positions to those it holds, and keeps the
//!   bitmap of them all in its place. So a table that stores each delete of
//!   a data file's rows in one more delete file has only the new delete file
//!   read.
//! - Otherwise, the bitmap holding the rows of an object the table no
//!   longer names for the data file, or none being kept: the scan reads
//!   every object, and keeps what it gathers in place of what was kept.
//!
//! One bitmap is kept per data file, so scans of two versions of a table
//! that name other objects for a data file each replace what the other kept.
//!
//! A blob holds every deleted position of its data file as the bitmap a scan
//! reads, so nothing is gathered from it: the first scan to read the blob
//! copies its bitmap into the cache, where it is the data file's one object.
//! The bitmap is always read from that copy, never from the bytes of the
//! blob.
//!
//! A read answers from the positions, words or runs of one container at a
//! time, so an entry is laid out for each container's to lie in one slab
//! (see [`carve_slabs_around`]): where one would cross from a slot into the
//! next it starts the next slot. Under the cache's kill switch the bitmap is
//! laid out the same way in working memory, which nothing keeps past the
//! scan.
//!
//! A scan asks twice whether the cache holds a data file's deleted rows
//! whole: when it fills its queues, a forecast that pins nothing (see
//! [`DeletedRowsKey::peek_is_cached_whole`]), and when a fetcher is handed a
//! data file they seemed to be held for, when the rows are taken where the
//! cache holds them (see [`DeletedRowsKey::find_whole`]).

use crate::types::deletes::{DataFileDeletes, DeleteFile};
use crate::types::deletion_bitmap::{CheckedRoaringBitmap, DeletionBitmap};
use crate::types::deletion_bitmap_builder::RoaringEncoding;
use bytes::Bytes;
use dispatch::io::OpenFile;
use dispatch::memory::{
    BUFFER_SIZE, Cache, CacheFill, CacheKey, DeletedRows, DeletedRowsMeta, FrozenSlab, ObjectSlice,
    Slab,
};
use std::collections::HashSet;
use std::convert::Infallible;
use std::ops::Range;
use std::sync::Arc;

/// What the cache of deleted rows keeps of one data file, for a scan whose
/// table stores the file's positions in the objects of a [`DeletedRowsKey`].
/// The rows are pinned in the cache for as long as a bitmap of them is
/// held, which its last holder has to drop on a worker.
pub(crate) enum CachedDeletedRows {
    /// The rows of exactly those objects: the data file's deleted rows.
    Whole(DeletionBitmap),
    /// The rows of some of those objects and of no other.
    Partial(PartialDeletedRows),
    /// Nothing the scan can start from.
    Unusable,
}

/// The rows some of the objects of a data file's positions delete.
pub(crate) struct PartialDeletedRows {
    pub(crate) deleted: DeletionBitmap,
    covered_objects: Arc<HashSet<ObjectSlice>>,
}

impl PartialDeletedRows {
    /// Whether the rows hold those `delete_file` deletes.
    pub(crate) fn covers(&self, delete_file: &DeleteFile) -> bool {
        let object = ObjectSlice {
            location: delete_file.file.source.identify(),
            range: delete_file.get_byte_range(),
        };
        self.covered_objects.contains(&object)
    }
}

/// What the deleted rows of one data file are looked up and kept by in the
/// cache: the data file and the objects its positions are stored in.
pub(crate) struct DeletedRowsKey {
    /// The data file. The rows are derived from no byte of it, so they are
    /// kept at no offset of it and span none.
    cache_key: CacheKey,
    /// The objects the table stores the data file's positions in, however
    /// it lists them: each by where it is and the bytes of it a scan reads,
    /// a blob's slice of the file it is stored in or a delete file whole.
    /// That tells it from every other with nothing of it opened.
    objects: Arc<HashSet<ObjectSlice>>,
}

impl DeletedRowsKey {
    /// The key of the rows the positions `deletes` stores delete from
    /// `data_file`.
    pub(crate) fn new(data_file: &OpenFile, deletes: &DataFileDeletes) -> Self {
        let objects = match deletes {
            DataFileDeletes::Blob(blob) => {
                let object = ObjectSlice {
                    location: blob.slice.file.source.identify(),
                    range: blob.slice.range,
                };
                HashSet::from([object])
            }
            DataFileDeletes::DeleteFiles(delete_files) => {
                assert!(
                    !delete_files.is_empty(),
                    "deleted positions are stored somewhere"
                );
                let objects = delete_files.iter().map(|delete_file| ObjectSlice {
                    location: delete_file.file.source.identify(),
                    range: delete_file.get_byte_range(),
                });
                objects.collect()
            }
        };
        Self {
            cache_key: CacheKey::new(data_file.clone(), 0, 0),
            objects: Arc::new(objects),
        }
    }

    /// What the cache keeps of the file's rows that a scan of this key's
    /// objects can use.
    pub(crate) fn find_deleted_rows(&self, cache: &Cache<DeletedRows>) -> CachedDeletedRows {
        let Some(cached) = cache.get(&self.cache_key) else {
            return CachedDeletedRows::Unusable;
        };
        let covered_objects = cached.meta.covered_objects;
        if !covered_objects.is_subset(&self.objects) {
            return CachedDeletedRows::Unusable;
        }
        let deleted = read_cached_rows(cached.bytes);
        if covered_objects.len() == self.objects.len() {
            return CachedDeletedRows::Whole(deleted);
        }
        CachedDeletedRows::Partial(PartialDeletedRows {
            deleted,
            covered_objects,
        })
    }

    /// Whether the cache seems to keep the rows of exactly this key's
    /// objects: whether [`find_deleted_rows`](Self::find_deleted_rows) would
    /// find them [whole](CachedDeletedRows::Whole). Nothing is pinned and the
    /// cache is left as it was, so the rows may be gone by the time they are
    /// looked up.
    pub(crate) fn peek_is_cached_whole(&self, cache: &Cache<DeletedRows>) -> bool {
        let covers_these_objects = cache.inspect_meta(&self.cache_key, |cached| {
            *cached.covered_objects == *self.objects
        });
        covers_these_objects == Some(true)
    }

    /// The file's deleted rows, read where the cache keeps them and pinned
    /// there for as long as the bitmap is held; `None` when it does not keep
    /// the rows of exactly this key's objects.
    pub(crate) fn find_whole(&self, cache: &Cache<DeletedRows>) -> Option<DeletionBitmap> {
        match self.find_deleted_rows(cache) {
            CachedDeletedRows::Whole(deleted) => Some(deleted),
            CachedDeletedRows::Partial(_) | CachedDeletedRows::Unusable => None,
        }
    }

    /// Write `encoding`, the rows of every object of this key as a scan
    /// gathered them, into the cache in place of what it keeps of the file,
    /// and hand back the bitmap that reads them there, pinned for as long as
    /// it is held.
    pub(crate) fn cache_deleted_rows(
        &self,
        cache: &Cache<DeletedRows>,
        encoding: &RoaringEncoding,
    ) -> DeletionBitmap {
        let containers = encoding.list_container_bytes();
        self.cache_roaring_bytes(cache, encoding.count_bytes(), &containers, |write| {
            encoding.write(write)
        })
    }

    /// Copy `checked`, the rows of this key's one object as a read handed
    /// its bytes back, into the cache in place of what it keeps of the file,
    /// and hand back the bitmap that reads them there, pinned for as long as
    /// it is held.
    pub(crate) fn cache_checked_rows(
        &self,
        cache: &Cache<DeletedRows>,
        checked: &CheckedRoaringBitmap,
    ) -> DeletionBitmap {
        let containers = checked.list_container_values();
        self.cache_roaring_bytes(cache, checked.count_bytes(), containers, |write| {
            for piece in checked.get_pieces() {
                write(piece);
            }
        })
    }

    /// Write the `byte_count` bytes of a roaring bitmap, which `write_bitmap`
    /// hands over a piece at a time, into the cache in place of what it
    /// keeps of the file, as the rows of every object of this key, and hand
    /// back the bitmap that reads them there. `containers` are the bytes of
    /// each of its containers, ascending, which are written into one slab.
    fn cache_roaring_bytes(
        &self,
        cache: &Cache<DeletedRows>,
        byte_count: usize,
        containers: &[Range<usize>],
        write_bitmap: impl FnOnce(&mut dyn FnMut(&[u8])),
    ) -> DeletionBitmap {
        let cached = cache.insert(self.cache_key.clone(), |fill| {
            let mut slabs = carve_slabs_around(fill, byte_count, containers).into_iter();
            let mut slab = slabs.next().expect("a bitmap takes at least its count");
            let mut written = 0;
            write_bitmap(&mut |mut piece| {
                while !piece.is_empty() {
                    if written == slab.size() {
                        slab = slabs.next().expect("as many bytes as were planned");
                        written = 0;
                    }
                    let fits = piece.len().min(slab.size() - written);
                    slab.as_mut_slice()[written..written + fits].copy_from_slice(&piece[..fits]);
                    written += fits;
                    piece = &piece[fits..];
                }
            });
            Ok::<_, Infallible>(DeletedRowsMeta {
                covered_objects: self.objects.clone(),
            })
        });
        let Ok(cached) = cached;
        read_cached_rows(cached.bytes)
    }
}

/// Carve `byte_count` bytes from `fill` as slabs, in order, that cut none of
/// `unsplit`, ranges of those bytes in ascending order, each of which fits a
/// slot. A slab ends before a range the slot it is carved from has no room
/// left for, and the range starts the next slot.
fn carve_slabs_around(
    fill: &mut CacheFill,
    byte_count: usize,
    mut unsplit: &[Range<usize>],
) -> Vec<Slab> {
    let mut slabs = Vec::with_capacity(1);
    let mut carved = 0;
    while carved < byte_count {
        let in_this_slot = carved + fill.count_bytes_left_in_slot();
        let mut end = find_cut_before(&mut unsplit, in_this_slot.min(byte_count));
        if end == carved {
            // Nothing fits in what the slot has left.
            let in_next_slot = carved + BUFFER_SIZE;
            end = find_cut_before(&mut unsplit, in_next_slot.min(byte_count));
        }
        assert!(end > carved, "a container fits a slot");
        slabs.push(fill.get_unsplit_bytes(end - carved));
        carved = end;
    }
    slabs
}

/// The last byte at or before `limit` that bytes can be cut at with none of
/// `unsplit`, ranges of them in ascending order, cut: `limit`, or the start
/// of the range it falls inside. The ranges that end by `limit` are dropped
/// from `unsplit`.
fn find_cut_before(unsplit: &mut &[Range<usize>], limit: usize) -> usize {
    while let Some(range) = unsplit.first() {
        if range.end > limit {
            return limit.min(range.start);
        }
        *unsplit = &unsplit[1..];
    }
    limit
}

/// The bitmap that reads the roaring bitmap `slabs` hold between them, as a
/// [`DeletedRowsKey`] laid it out.
fn read_cached_rows(slabs: Vec<FrozenSlab>) -> DeletionBitmap {
    let pieces = slabs.into_iter().map(Bytes::from_owner).collect();
    DeletionBitmap::from_laid_out_pieces(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{build_unread_deletes, read_encoding};
    use crate::types::deletion_bitmap_builder::DeletionBitmapBuilder;
    use dispatch::io::LocalFile;
    use dispatch::memory::{SlabAllocator, init_test_free_pool, memory_ctx};
    use roaring::RoaringTreemap;
    use std::path::Path;

    /// How many rows the file of [`gather_rows_across_slots`] has.
    const ROW_COUNT: u64 = BUFFER_SIZE as u64 * 8 * 2;

    /// The key of the deleted rows of a data file of its own.
    fn build_key() -> DeletedRowsKey {
        let data_file = LocalFile::new(tempfile::tempfile().unwrap(), Path::new("data file"));
        let data_file = OpenFile::Local(data_file.unwrap());
        DeletedRowsKey::new(&data_file, &build_unread_deletes())
    }

    /// Every third position of each 64 of a file of [`ROW_COUNT`] rows, and
    /// its last hundred: containers of a bit per position, more bytes
    /// between them than one slot holds.
    fn gather_rows_across_slots(allocator: &mut SlabAllocator) -> DeletionBitmapBuilder {
        let every_third_of_a_word = (0x9249_2492_4924_9249u64).to_le_bytes();
        let gathered = DeletionBitmapBuilder::new(ROW_COUNT, allocator);
        gathered
            .add_words(0, &every_third_of_a_word.repeat(ROW_COUNT as usize / 64))
            .unwrap();
        gathered.add_range(ROW_COUNT - 100..ROW_COUNT).unwrap();
        gathered
    }

    /// Check that `deleted` holds the rows of [`gather_rows_across_slots`],
    /// `gathered_count` of them.
    fn assert_holds_rows_across_slots(deleted: &DeletionBitmap, gathered_count: u64) {
        let middle = ROW_COUNT / 2;
        assert_eq!(deleted.count_deleted_in(0..ROW_COUNT), gathered_count);
        assert_eq!(
            deleted.list_deleted_in(middle - 4..middle + 4),
            [middle - 4, middle - 1, middle, middle + 3]
        );
        assert_eq!(deleted.count_deleted_in(ROW_COUNT - 100..ROW_COUNT), 100);
    }

    #[test]
    fn deleted_rows_kept_across_slots_of_the_cache_are_found_as_gathered() {
        init_test_free_pool(8);
        let cache = memory_ctx().deleted_rows_cache();
        let mut allocator = SlabAllocator::new(true);
        let gathered = gather_rows_across_slots(&mut allocator);
        let encoding = gathered.encode();
        let key = build_key();

        let cached = key.cache_deleted_rows(cache, &encoding);
        let CachedDeletedRows::Whole(found) = key.find_deleted_rows(cache) else {
            panic!("the rows are kept for the objects they were gathered from");
        };

        let gathered_count = read_encoding(&encoding).count_deleted_in(0..ROW_COUNT);
        assert!(encoding.count_bytes() > BUFFER_SIZE);
        assert_holds_rows_across_slots(&cached, gathered_count);
        assert_holds_rows_across_slots(&found, gathered_count);
    }

    #[test]
    fn a_checked_bitmap_is_copied_across_slots_of_the_cache_with_no_container_cut() {
        init_test_free_pool(8);
        let cache = memory_ctx().deleted_rows_cache();
        let mut allocator = SlabAllocator::new(true);
        let gathered = gather_rows_across_slots(&mut allocator);
        let encoding = gathered.encode();
        let mut bytes = Vec::new();
        encoding.write(|piece| bytes.extend_from_slice(piece));
        // Pieces that end inside containers, as a read's do.
        let pieces: Vec<Bytes> = bytes.chunks(100_000).map(Bytes::copy_from_slice).collect();
        let checked = CheckedRoaringBitmap::check(&pieces, 0..bytes.len(), ROW_COUNT).unwrap();

        let copied = build_key().cache_checked_rows(cache, &checked);

        assert!(checked.count_bytes() > BUFFER_SIZE);
        assert_holds_rows_across_slots(&copied, checked.count_deleted());
    }

    #[test]
    fn a_bitmap_checked_in_pieces_cut_at_any_length_is_copied_as_one_held_whole() {
        init_test_free_pool(4);
        let cache = memory_ctx().deleted_rows_cache();
        // An array container, a bitmap container and a run container.
        let mut positions: RoaringTreemap = (0..70_000u64).filter(|p| p % 3 == 0).collect();
        positions.extend([200_000, 200_017, (1 << 32) + 5]);
        positions.insert_range(300_000..300_500);
        positions.optimize();
        let mut bytes = Vec::new();
        positions.serialize_into(&mut bytes).unwrap();
        let key = build_key();

        let copied = [1, 2, 3, 7, 1000, 8191, 8193].map(|piece_len| {
            let pieces: Vec<Bytes> = bytes
                .chunks(piece_len)
                .map(Bytes::copy_from_slice)
                .collect();
            let checked = CheckedRoaringBitmap::check(&pieces, 0..bytes.len(), u64::MAX).unwrap();
            let copied = key.cache_checked_rows(cache, &checked);
            copied.list_deleted_in(0..u64::MAX)
        });

        let expected: Vec<u64> = positions.iter().collect();
        assert!(copied.iter().all(|listed| *listed == expected));
    }
}
