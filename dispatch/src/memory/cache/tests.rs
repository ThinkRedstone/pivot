//! The generic cache and the caches together: packing, lookups, reclaim,
//! target shares, reinforcement, and eviction across families. Every test
//! installs its own single-worker memory context with the standard setup.

use super::*;
use crate::io::{LocalFile, OpenFile, ReadDestination, ReadFragment};
use crate::memory::context::{init_test_free_pool, memory_ctx};
use crate::memory::evict::{Evict, HandOverEvictor};
use crate::memory::{BUFFER_SIZE, DataflowEvict};
use bytes::Bytes;
use std::cell::RefCell;
use std::convert::Infallible;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

/// How many slots the one region of a test's ring has.
const RING_SLOTS: usize = 128;

/// One shared local file, for tests that key by offset alone.
fn shared_file() -> OpenFile {
    use std::sync::OnceLock;
    static FILE: OnceLock<LocalFile> = OnceLock::new();
    OpenFile::Local(
        FILE.get_or_init(|| {
            LocalFile::new(
                std::fs::File::open("/dev/null").unwrap(),
                std::path::Path::new("/dev/null"),
            )
            .unwrap()
        })
        .clone(),
    )
}

/// A fresh, independent local file (distinct key bucket).
fn new_file() -> OpenFile {
    OpenFile::Local(
        LocalFile::new(
            tempfile::tempfile().unwrap(),
            std::path::Path::new("unnamed temporary file"),
        )
        .unwrap(),
    )
}

fn key(offset: usize) -> CacheKey {
    CacheKey::new(shared_file(), offset, 1)
}

fn key_in(file: &OpenFile, offset: usize, span: usize) -> CacheKey {
    CacheKey::new(file.clone(), offset, span)
}

fn pages() -> &'static PageCaches {
    memory_ctx().page_caches()
}

fn decompressed() -> &'static Cache<DecompressedPage> {
    &pages().decompressed
}

fn compressed() -> &'static CompressedCache {
    &pages().compressed
}

fn deleted_rows() -> &'static Cache<DeletedRows> {
    memory_ctx().deleted_rows_cache()
}

fn clock() -> &'static crate::memory::Clock {
    memory_ctx().clock()
}

fn header(tag: u8) -> Vec<Bytes> {
    vec![Bytes::from(vec![tag])]
}

fn counter() -> Arc<AtomicUsize> {
    Arc::new(AtomicUsize::new(0))
}

/// What a reinforced slot of `cache` gains per touch.
fn lives_at_reinforce(cache: &dyn RingCache) -> u8 {
    memory_ctx().caches().policy(cache.id()).lives_at_reinforce
}

/// Build a `len`-byte page filled with `pattern` straight into `cache`.
fn insert_page(
    cache: &Cache<DecompressedPage>,
    key: CacheKey,
    len: usize,
    pattern: u8,
) -> DecompressedPage {
    insert_page_counting(cache, key, len, pattern, counter())
}

fn insert_page_counting(
    cache: &Cache<DecompressedPage>,
    key: CacheKey,
    len: usize,
    pattern: u8,
    live_pages: Arc<AtomicUsize>,
) -> DecompressedPage {
    cache
        .insert(key, |fill| {
            for mut slab in fill.get_bytes(len) {
                slab.as_mut_slice().fill(pattern);
            }
            Ok::<_, Infallible>(DecompressedPageMeta::new(header(pattern), live_pages))
        })
        .unwrap()
}

/// Keep `word_count` words of deleted rows under `key`, with nothing they
/// were gathered from.
fn insert_deleted_rows(key: CacheKey, word_count: usize) -> DeletedRows {
    let kept = deleted_rows().insert(key, |fill| {
        fill.get_bytes(word_count * size_of::<u64>());
        Ok::<_, Infallible>(DeletedRowsMeta {
            covered_objects: Arc::default(),
        })
    });
    kept.unwrap()
}

/// Keep a few words of deleted rows under `key(offset)` in a slot no other
/// entry is packed into, and let go of them so the slot can be evicted.
/// Returns the slot.
fn insert_deleted_rows_slot(offset: usize) -> usize {
    drop(insert_deleted_rows(key(offset), 4));
    let slot = cursor_slot(deleted_rows());
    release_cursor(deleted_rows());
    slot
}

/// Touch `slot` until it holds as many lives as a slot can.
fn give_every_life(slot: usize) {
    for _ in 0..clock().max_lives() {
        clock().touch(slot);
    }
}

/// How many steps the hands of the two page caches have taken between them.
fn count_page_hand_steps() -> usize {
    clock().hand_position(compressed().id(), 0) + clock().hand_position(decompressed().id(), 0)
}

fn count_deleted_rows_hand_steps() -> usize {
    clock().hand_position(deleted_rows().id(), 0)
}

fn all_bytes_are(page: &DecompressedPage, expected: u8) -> bool {
    page.data
        .iter()
        .flat_map(|b| b.iter())
        .all(|&b| b == expected)
}

fn total_len(page: &DecompressedPage) -> usize {
    page.data.iter().map(Bytes::len).sum()
}

/// The slot this worker's cursor for `cache` points at (where small entries pack).
fn cursor_slot(cache: &dyn RingCache) -> usize {
    memory_ctx().fill_cursor(cache.id()).slot()
}

fn release_cursor(cache: &dyn RingCache) {
    memory_ctx().fill_cursor(cache.id()).release();
}

fn first_fill(fragments: Vec<ReadFragment>) -> MissingExtent {
    let (_, destination) = fragments.into_iter().next().unwrap().into_parts();
    let Some(ReadDestination::CacheFill(extent)) = destination else {
        panic!("expected an uncached range");
    };
    extent
}

/// Cache one whole slot of `shared_file()`'s compressed bytes at slot-aligned offset
/// `slot_number * BUFFER_SIZE`, touched a few times since, so it holds lives
/// like any extent an earlier query used. Returns its slot.
fn insert_compressed_slot(slot_number: usize) -> usize {
    let lookups = compressed().get(&shared_file(), slot_number * BUFFER_SIZE, BUFFER_SIZE);
    let missing = first_fill(lookups);
    missing.commit();
    let slot = memory_ctx().fill_cursor(compressed().id()).slot();
    for _ in 0..3 {
        clock().touch(slot);
    }
    slot
}

/// Cache `[offset, offset + len)` of `shared_file()` compressed and committed. Returns
/// the slot it was packed into.
fn insert_compressed(offset: usize, len: usize) -> usize {
    let lookups = compressed().get(&shared_file(), offset, len);
    let missing = first_fill(lookups);
    missing.commit();
    memory_ctx().fill_cursor(compressed().id()).slot()
}

/// Insert one decompressed page over `[offset, offset + len)` of `shared_file()` that
/// takes a whole slot by itself, then release the cursor so it is evictable.
fn insert_decompressed_slot(offset: usize, len: usize) -> usize {
    insert_page(
        decompressed(),
        key_in(&shared_file(), offset, len),
        BUFFER_SIZE,
        0,
    );
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());
    slot
}

fn compressed_has_misses(offset: usize, len: usize) -> bool {
    compressed()
        .get(&shared_file(), offset, len)
        .into_iter()
        .any(|fragment| fragment.into_parts().1.is_some())
}

/// Read `page_count` pages of `shared_file()` through the pool, from its
/// page `first_page` on: each takes a slot by itself and is let go of as soon
/// as it is read, so the ones read before give way to it.
fn read_pages_through_the_pool(first_page: usize, page_count: usize) {
    for page in first_page..first_page + page_count {
        insert_decompressed_slot(page * BUFFER_SIZE, BUFFER_SIZE);
    }
}

/// Take every slot still in the free pool as working memory, so the next
/// request has to evict.
fn take_every_free_slot() -> Vec<crate::memory::WriteBuffer> {
    std::iter::from_fn(|| memory_ctx().pop_free_idx(true))
        .map(|idx| memory_ctx().ring().try_write(idx).unwrap())
        .collect()
}

// -- Cache<V> on its own --

#[test]
fn get_misses_for_an_absent_key() {
    init_test_free_pool(1);

    assert!(decompressed().get(&key(0)).is_none());
}

#[test]
fn two_pages_pack_into_one_slot() {
    init_test_free_pool(4);

    insert_page(decompressed(), key(0), 100, 0xAA);
    insert_page(decompressed(), key(100), 100, 0xBB);

    let a = decompressed().get(&key(0)).unwrap();
    let b = decompressed().get(&key(100)).unwrap();
    assert_eq!(clock().count_owned(decompressed().id()), 1);
    assert!(all_bytes_are(&a, 0xAA));
    assert!(all_bytes_are(&b, 0xBB));
}

#[test]
fn a_straddling_page_reads_back_its_bytes() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE - 7, 0x11); // leave a 7-byte tail

    let built = insert_page(decompressed(), key(1000), 100, 0x22); // 7 + 93 across two slots

    let hit = decompressed().get(&key(1000)).unwrap();
    assert_eq!(hit.data.len(), 2, "two slabs across the slot boundary");
    assert_eq!(total_len(&hit), 100);
    assert!(all_bytes_are(&hit, 0x22));
    assert!(all_bytes_are(&built, 0x22));
}

#[test]
fn bytes_asked_for_unsplit_start_the_next_slot_where_the_tail_is_too_short() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE - 7, 0x11); // leave a 7-byte tail
    let mut bytes_left = Vec::new();

    let built = decompressed().insert(key(1000), |fill| {
        bytes_left.push(fill.count_bytes_left_in_slot());
        fill.get_unsplit_bytes(100).as_mut_slice().fill(0x22);
        bytes_left.push(fill.count_bytes_left_in_slot());
        Ok::<_, Infallible>(DecompressedPageMeta::new(header(0x22), counter()))
    });

    let built = built.unwrap();
    assert_eq!(bytes_left, [7, BUFFER_SIZE - 100]);
    assert_eq!(built.data.len(), 1, "one slab, in the next slot");
    assert!(all_bytes_are(&built, 0x22));
}

#[test]
fn a_hit_is_ring_backed_and_copy_free() {
    init_test_free_pool(2);
    let built = insert_page(decompressed(), key(0), 8, 0);

    let hit = decompressed().get(&key(0)).unwrap();

    assert_eq!(hit.data[0].as_ptr(), built.data[0].as_ptr());
}

#[test]
fn a_hit_carries_the_header_stored_beside_it() {
    init_test_free_pool(2);
    insert_page(decompressed(), key(0), 8, 9);

    let hit = decompressed().get(&key(0)).unwrap();

    assert_eq!(hit.header, header(9));
}

#[test]
fn a_different_span_at_the_same_offset_misses() {
    init_test_free_pool(2);
    insert_page(decompressed(), key_in(&shared_file(), 0, 100), 8, 0);

    assert!(
        decompressed()
            .get(&key_in(&shared_file(), 0, 200))
            .is_none()
    );
}

#[test]
fn an_insert_for_a_key_that_has_an_entry_takes_the_key_and_both_stay_readable() {
    init_test_free_pool(4);
    let first = insert_page(decompressed(), key(0), 50, 0xAA);

    let second = insert_page(decompressed(), key(0), 50, 0xBB);

    assert!(all_bytes_are(&first, 0xAA));
    assert!(all_bytes_are(&second, 0xBB));
    assert!(all_bytes_are(&decompressed().get(&key(0)).unwrap(), 0xBB));
}

#[test]
fn a_reader_of_an_entry_another_took_the_key_from_still_reads_it() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), 50, 0xAA);
    let held = decompressed().get(&key(0)).unwrap();
    let slot = cursor_slot(decompressed());

    insert_page(decompressed(), key(0), 50, 0xBB);
    release_cursor(decompressed());
    let reclaimed = decompressed().reclaim(slot);

    assert!(reclaimed.is_none(), "the reader pins the slot");
    assert!(all_bytes_are(&held, 0xAA));
}

#[test]
fn evicting_the_slot_of_an_entry_another_took_the_key_from_leaves_the_other() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE, 0xAA);
    let first_slot = cursor_slot(decompressed());
    insert_page(decompressed(), key(0), 50, 0xBB); // in the next slot
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(first_slot).unwrap();

    assert!(reclaimed.dropped.is_empty());
    assert!(all_bytes_are(&decompressed().get(&key(0)).unwrap(), 0xBB));
}

#[test]
fn evicting_a_slot_of_the_entry_that_took_a_key_from_another_drops_it() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE, 0xAA);
    insert_page(decompressed(), key(0), 50, 0xBB); // in the next slot
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(slot).unwrap();

    assert_eq!(reclaimed.dropped.len(), 1);
    assert!(decompressed().get(&key(0)).is_none());
    assert!(decompressed().is_empty());
}

#[test]
fn evicting_the_slot_an_entry_shares_with_the_one_it_took_the_key_from_drops_one_entry() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), 50, 0xAA);
    insert_page(decompressed(), key(0), 50, 0xBB);
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(slot).unwrap();

    assert_eq!(reclaimed.dropped.len(), 1);
    assert!(decompressed().is_empty());
}

#[test]
fn a_failed_build_caches_nothing_and_leaves_the_slot_recyclable() {
    init_test_free_pool(4);
    let failed = decompressed().insert(key(0), |fill| {
        fill.get_bytes(64);
        Err::<DecompressedPageMeta, &str>("decompress failed")
    });
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(slot);

    assert!(matches!(failed, Err("decompress failed")));
    assert!(reclaimed.is_some(), "only a stale tenant, freely recycled");
    assert!(decompressed().is_empty());
}

#[test]
fn the_live_page_count_tracks_residency() {
    init_test_free_pool(4);
    let live = counter();
    insert_page_counting(decompressed(), key(0), 8, 0, live.clone());
    insert_page_counting(decompressed(), key(0), 8, 0, live.clone()); // takes the key
    let while_cached = live.load(std::sync::atomic::Ordering::Relaxed);

    decompressed().clear();

    assert_eq!(while_cached, 1);
    assert_eq!(live.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn reclaim_evicts_every_tenant_of_the_slot() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), 100, 1);
    insert_page(decompressed(), key(100), 100, 2);
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(slot).unwrap();

    assert_eq!(reclaimed.buffer.slot_idx, slot);
    assert_eq!(reclaimed.dropped.len(), 2);
    assert!(decompressed().get(&key(0)).is_none());
    assert!(decompressed().get(&key(100)).is_none());
    assert!(decompressed().is_empty());
}

#[test]
fn evicting_one_slot_of_a_straddler_kills_the_entry_whole() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE - 7, 0x11);
    insert_page(decompressed(), key(1000), 100, 0x22); // 7 in slot A, 93 in slot B
    let second_slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    let reclaimed = decompressed().reclaim(second_slot);

    assert!(reclaimed.is_some());
    assert!(
        decompressed().get(&key(1000)).is_none(),
        "straddler died whole"
    );
    assert!(decompressed().get(&key(0)).is_some());
}

#[test]
fn a_stale_partner_slot_recycles_cleanly() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), BUFFER_SIZE - 7, 0x11);
    let first_slot = cursor_slot(decompressed());
    insert_page(decompressed(), key(1000), 100, 0x22);
    let second_slot = cursor_slot(decompressed());
    release_cursor(decompressed());
    decompressed().reclaim(second_slot); // strands the straddler's bytes in first_slot

    let reclaimed = decompressed().reclaim(first_slot);

    assert!(reclaimed.is_some(), "stale tenant filtered, slot recycled");
    assert!(decompressed().is_empty());
}

#[test]
fn evicting_a_files_last_entry_releases_its_file_handle() {
    init_test_free_pool(2);
    let open_file = new_file();
    let OpenFile::Local(file) = &open_file else {
        unreachable!()
    };
    insert_page(decompressed(), key_in(&open_file, 0, 1), 8, 0);
    let slot = cursor_slot(decompressed());
    release_cursor(decompressed());

    decompressed().reclaim(slot);

    assert_eq!(file.strong_count(), 1);
}

#[test]
fn reclaim_is_none_for_an_unowned_slot() {
    init_test_free_pool(1);

    assert!(decompressed().reclaim(0).is_none());
}

#[test]
fn clear_drops_everything() {
    init_test_free_pool(4);
    insert_page(decompressed(), key(0), 8, 0);
    insert_page(decompressed(), key(100), 8, 0);

    let dropped = decompressed().clear();

    assert_eq!(dropped, 2);
    assert!(decompressed().is_empty());
    assert_eq!(clock().count_owned(decompressed().id()), 0);
}

#[test]
fn a_disabled_cache_builds_into_working_memory_and_never_hits() {
    init_test_free_pool(2);
    let cache: Cache<DecompressedPage> = Cache::with_enabled(CacheId::new(0), 128, false);

    let built = insert_page(&cache, key(0), 8, 7);

    assert!(all_bytes_are(&built, 7));
    assert!(cache.get(&key(0)).is_none());
    assert!(cache.is_empty());
}

#[test]
fn a_disabled_cache_hands_out_unsplit_bytes_of_working_memory() {
    init_test_free_pool(2);
    let cache: Cache<DecompressedPage> = Cache::with_enabled(CacheId::new(0), 128, false);
    let mut bytes_left = None;

    let built = cache.insert(key(0), |fill| {
        bytes_left = Some(fill.count_bytes_left_in_slot());
        fill.get_unsplit_bytes(8).as_mut_slice().fill(7);
        Ok::<_, Infallible>(DecompressedPageMeta::new(header(7), counter()))
    });

    assert_eq!(bytes_left, Some(0));
    assert!(all_bytes_are(&built.unwrap(), 7));
    assert!(cache.is_empty());
}

#[test]
fn a_disabled_cache_answers_a_range_lookup_with_one_gap() {
    init_test_free_pool(2);
    let cache: Cache<DecompressedPage> = Cache::with_enabled(CacheId::new(0), 128, false);
    insert_page(&cache, key_in(&shared_file(), 0, 10), 8, 9);

    let segments = cache.get_range(&shared_file(), 0, 10);

    assert_eq!(shapes(&segments), vec![Shape::Gap(0, 10)]);
}

#[test]
fn is_empty_tracks_the_entry_count() {
    init_test_free_pool(2);
    assert!(decompressed().is_empty());

    insert_page(decompressed(), key(0), 8, 0);
    let while_cached = decompressed().is_empty();
    decompressed().clear();

    assert!(!while_cached);
    assert!(decompressed().is_empty());
}

// -- get_range --

#[derive(Debug, PartialEq, Eq)]
enum Shape {
    Gap(usize, usize),
    Cached(usize, usize, u8),
}

fn shapes(segments: &[Segment<DecompressedPage>]) -> Vec<Shape> {
    segments
        .iter()
        .map(|s| match s {
            Segment::Gap { offset, len } => Shape::Gap(*offset, *len),
            Segment::Cached {
                offset,
                span,
                value,
            } => Shape::Cached(*offset, *span, value.header[0][0]),
        })
        .collect()
}

#[test]
fn resident_ranges_clip_hits_and_skip_unfinished_blocks() {
    init_test_free_pool(2);
    let file = shared_file();
    let reads = compressed().get(&file, 0, BUFFER_SIZE);
    let prefix = BUFFER_SIZE / 2;
    first_fill(reads).commit_prefix(prefix);

    let segments = compressed().resident_ranges(&file, prefix - 10, 30);

    assert!(matches!(segments.as_slice(), [
        Segment::Cached { span: 10, value, .. },
        Segment::Gap { offset, len: 20 }
    ] if *offset == prefix && value.len() == 10));
}

#[test]
fn resident_ranges_return_gaps_on_both_sides_of_a_hit() {
    init_test_free_pool(2);
    let file = shared_file();
    let reads = compressed().get(&file, BUFFER_SIZE, BUFFER_SIZE);
    first_fill(reads).commit();

    let segments = compressed().resident_ranges(&file, BUFFER_SIZE - 10, BUFFER_SIZE + 30);

    assert!(matches!(
        segments.as_slice(),
        [
            Segment::Gap { len: 10, .. },
            Segment::Cached {
                offset: BUFFER_SIZE,
                span: BUFFER_SIZE,
                ..
            },
            Segment::Gap { len: 20, .. },
        ]
    ));
}

#[test]
fn get_range_over_an_empty_cache_is_one_gap() {
    init_test_free_pool(1);

    let segments = decompressed().get_range(&shared_file(), 100, 50);

    assert_eq!(shapes(&segments), vec![Shape::Gap(100, 50)]);
}

#[test]
fn get_range_finds_a_hit_surrounded_by_gaps() {
    init_test_free_pool(2);
    insert_page(decompressed(), key_in(&shared_file(), 10, 5), 8, 7);
    release_cursor(decompressed());

    let segments = decompressed().get_range(&shared_file(), 0, 20);

    assert_eq!(
        shapes(&segments),
        vec![
            Shape::Gap(0, 10),
            Shape::Cached(10, 5, 7),
            Shape::Gap(15, 5)
        ]
    );
}

#[test]
fn get_range_has_no_gap_between_adjacent_hits() {
    init_test_free_pool(2);
    insert_page(decompressed(), key_in(&shared_file(), 0, 5), 8, 1);
    insert_page(decompressed(), key_in(&shared_file(), 5, 5), 8, 2);
    release_cursor(decompressed());

    let segments = decompressed().get_range(&shared_file(), 0, 10);

    assert_eq!(
        shapes(&segments),
        vec![Shape::Cached(0, 5, 1), Shape::Cached(5, 5, 2)]
    );
}

// -- forecasts --

#[test]
fn inspecting_an_entrys_meta_leaves_its_slot_unpinned_and_unaged() {
    init_test_free_pool(2);
    drop(insert_deleted_rows(key(7), 4));
    let slot = cursor_slot(deleted_rows());
    release_cursor(deleted_rows());
    let lives_before = clock().lives(slot);

    let covered = deleted_rows().inspect_meta(&key(7), |meta| meta.covered_objects.len());

    assert_eq!(covered, Some(0));
    assert_eq!(clock().lives(slot), lives_before);
    assert!(deleted_rows().reclaim(slot).is_some());
}

#[test]
fn a_key_with_no_entry_has_no_meta_to_inspect() {
    init_test_free_pool(2);
    drop(insert_deleted_rows(key(7), 4));

    let inspected = deleted_rows().inspect_meta(&key(8), |_| ());

    assert!(inspected.is_none());
}

// -- the caches together --

#[test]
fn evict_takes_the_deleted_rows_no_reader_holds() {
    init_test_free_pool(2);
    drop(insert_deleted_rows(key(7), 4));
    release_cursor(deleted_rows());

    drop(memory_ctx().evict());

    assert_eq!(clock().count_owned(deleted_rows().id()), 0);
    assert!(deleted_rows().get(&key(7)).is_none());
}

#[test]
fn evict_takes_a_page_while_a_reader_holds_the_deleted_rows() {
    init_test_free_pool(4);
    let held = insert_deleted_rows(key(7), 4);
    release_cursor(deleted_rows());
    insert_decompressed_slot(4096, 4096);

    drop(memory_ctx().evict());

    assert_eq!(clock().count_owned(decompressed().id()), 0);
    assert_eq!(held.bytes.len(), 1);
    assert!(deleted_rows().get(&key(7)).is_some());
}

#[test]
fn deleted_rows_hand_takes_half_the_steps_the_page_hands_take() {
    init_test_free_pool(4);
    let deleted_rows_slot = insert_deleted_rows_slot(7);
    let page_slot = insert_decompressed_slot(4096, 4096);
    give_every_life(deleted_rows_slot);
    give_every_life(page_slot);

    drop(memory_ctx().evict());

    assert_eq!(clock().count_owned(decompressed().id()), 0);
    assert!(count_page_hand_steps() > usize::from(clock().max_lives()) * RING_SLOTS);
    assert_eq!(count_deleted_rows_hand_steps(), count_page_hand_steps() / 2);
}

#[test]
fn deleted_rows_keep_half_their_lives_when_a_page_holding_as_many_is_taken() {
    init_test_free_pool(4);
    let deleted_rows_slot = insert_deleted_rows_slot(7);
    let page_slot = insert_decompressed_slot(4096, 4096);
    give_every_life(deleted_rows_slot);
    give_every_life(page_slot);

    drop(memory_ctx().evict());

    assert_eq!(clock().count_owned(decompressed().id()), 0);
    assert_eq!(clock().lives(deleted_rows_slot), clock().max_lives() / 2);
}

/// The first eviction ages every bitmap on its way round to the first one,
/// so each eviction after it finds the next bitmap with no life left, a step
/// of the deleted-rows hand away.
#[test]
fn deleted_rows_hand_takes_half_the_steps_of_the_page_hands_across_short_evictions() {
    init_test_free_pool(18);
    give_every_life(insert_decompressed_slot(4096, 4096));
    for bitmap in 0..16 {
        insert_deleted_rows_slot(bitmap);
    }
    drop(memory_ctx().evict());
    let deleted_rows_steps_before = count_deleted_rows_hand_steps();
    let page_steps_before = count_page_hand_steps();

    for _ in 0..8 {
        drop(memory_ctx().evict());
    }

    let deleted_rows_steps = count_deleted_rows_hand_steps() - deleted_rows_steps_before;
    let page_steps = count_page_hand_steps() - page_steps_before;
    assert_eq!(clock().count_owned(deleted_rows().id()), 7);
    assert_eq!((deleted_rows_steps, page_steps), (8, 16));
}

#[test]
fn evict_takes_deleted_rows_without_asking_the_operators_when_no_page_is_cached() {
    init_test_free_pool(2);
    let deleted_rows_slot = insert_deleted_rows_slot(7);
    let operators_asked = Rc::new(RefCell::new(Vec::new()));
    let operator: Box<dyn Evict> = Box::new(HandOverEvictor {
        label: "group",
        log: operators_asked.clone(),
        buffer: RefCell::new(Some(memory_ctx().get_write_buffer(false))),
    });
    memory_ctx().register_dataflow_evictors(7, DataflowEvict::new(vec![Some(operator)], &[]));

    let evicted = memory_ctx().evict();

    assert_eq!(evicted.slot_idx, deleted_rows_slot);
    assert!(operators_asked.borrow().is_empty());
    memory_ctx().unregister_dataflow_evictors(7);
}

#[test]
fn evict_moves_only_the_page_hands_when_no_deleted_rows_are_cached() {
    init_test_free_pool(2);
    let page_slot = insert_decompressed_slot(4096, 4096);

    let evicted = memory_ctx().evict();

    assert_eq!(evicted.slot_idx, page_slot);
    assert_eq!(count_page_hand_steps(), RING_SLOTS + page_slot + 1);
    assert_eq!(count_deleted_rows_hand_steps(), 0);
}

#[test]
fn deleted_rows_every_query_reads_outlast_the_pages_it_reads_through_a_full_ring() {
    init_test_free_pool(RING_SLOTS);
    insert_deleted_rows_slot(7);
    let pages_per_query = RING_SLOTS * 3 / 2;

    let found_by_each_query: Vec<bool> = (0..8)
        .map(|query| {
            let found = deleted_rows().get(&key(7)).is_some();
            read_pages_through_the_pool(query * pages_per_query, pages_per_query);
            found
        })
        .collect();

    assert_eq!(found_by_each_query, vec![true; 8]);
    assert!(deleted_rows().get(&key(7)).is_some());
}

#[test]
fn deleted_rows_no_query_reads_give_way_to_pages_before_the_ones_read() {
    init_test_free_pool(16);
    for bitmap in 0..4 {
        insert_deleted_rows_slot(bitmap);
    }
    let read_keys = 0..2;
    for _ in 0..3 {
        for read in read_keys.clone() {
            drop(deleted_rows().get(&key(read)));
        }
    }

    read_pages_through_the_pool(0, 48);

    let is_cached = |bitmap| deleted_rows().get(&key(bitmap)).is_some();
    assert!(read_keys.clone().all(is_cached));
    assert!(!(2..4).any(is_cached));
}

/// The one page slot is this worker's to fill, so it counts as a slot the
/// pages could give and is never given.
#[test]
fn deleted_rows_give_way_once_the_pages_give_nothing() {
    init_test_free_pool(2);
    insert_deleted_rows_slot(7);
    insert_page(decompressed(), key_in(&shared_file(), 4096, 4096), 8, 0);

    drop(memory_ctx().evict());

    assert_eq!(clock().count_owned(deleted_rows().id()), 0);
    assert_eq!(clock().count_owned(decompressed().id()), 1);
}

#[test]
fn evict_takes_decompressed_while_compressed_is_under_target() {
    init_test_free_pool(16);
    insert_compressed(0, 4096);
    release_cursor(compressed());
    for i in 0..10 {
        insert_decompressed_slot((10 + i) * 4096, 4096); // compressed is 1 of 11: 9%
    }

    memory_ctx().evict();

    assert!(
        !compressed_has_misses(0, 4096),
        "compressed is under its share and keeps its extent"
    );
    assert_eq!(clock().count_owned(decompressed().id()), 9);
}

#[test]
fn evict_takes_compressed_while_over_its_target_share() {
    init_test_free_pool(8);
    insert_compressed(0, 4096);
    release_cursor(compressed());
    insert_decompressed_slot(10 * 4096, 4096); // 1 of each: compressed 50%, over target

    memory_ctx().evict();

    assert_eq!(clock().count_owned(compressed().id()), 0);
    assert_eq!(clock().count_owned(decompressed().id()), 1);
}

/// Compressed is on its target, so decompressed is the one to give, but
/// readers hold every decompressed slot. Compressed gives instead of the ring
/// looking exhausted.
#[test]
fn working_memory_takes_compressed_slots_when_every_decompressed_one_is_pinned() {
    init_test_free_pool(128);
    for slot_number in 0..30 {
        insert_compressed_slot(slot_number); // 30 of 100: exactly on target
    }
    release_cursor(compressed());
    let _pinned: Vec<DecompressedPage> = (0..70)
        .map(|i| {
            insert_decompressed_slot((100 + i) * BUFFER_SIZE, 4096);
            decompressed()
                .get(&key_in(&shared_file(), (100 + i) * BUFFER_SIZE, 4096))
                .unwrap()
        })
        .collect();
    let _working_memory = take_every_free_slot();

    let _buffer = memory_ctx().get_write_buffer(true);

    assert_eq!(clock().count_owned(compressed().id()), 29);
}

/// The cache over its share has a slot with lives to spend beside a pinned
/// zero-life one: its hand keeps aging that slot and takes it once drained,
/// and its sibling is left alone the whole time.
#[test]
fn an_ageing_slot_gives_way_before_the_sibling_is_swept() {
    init_test_free_pool(8);
    let pinned_slot = insert_compressed(0, BUFFER_SIZE);
    release_cursor(compressed());
    let _reader = memory_ctx().ring().try_read(pinned_slot).unwrap();
    insert_compressed_slot(1); // a second compressed slot, holding more lives
    release_cursor(compressed());
    insert_decompressed_slot(10 * 4096, 4096); // compressed 2 of 3: over target

    drop(memory_ctx().evict());

    assert_eq!(
        clock().count_owned(compressed().id()),
        1,
        "the ageing slot gave way"
    );
    assert_eq!(
        clock().count_owned(decompressed().id()),
        1,
        "the sibling was left alone"
    );
    assert_eq!(clock().owner(pinned_slot), Some(compressed().id()));
    assert_eq!(clock().hand_position(decompressed().id(), 0), 0);
}

/// Compressed is over its share, but readers hold every compressed slot. Its
/// hand is left where it is and decompressed gives at once, instead of the
/// ring looking exhausted.
#[test]
fn a_cache_whose_every_slot_is_pinned_is_not_swept() {
    init_test_free_pool(8);
    let mut readers = Vec::new();
    for offset in [0, BUFFER_SIZE] {
        let slot = insert_compressed(offset, BUFFER_SIZE);
        release_cursor(compressed());
        readers.push(memory_ctx().ring().try_read(slot).unwrap());
    }
    for i in 0..3 {
        insert_decompressed_slot((10 + i) * 4096, 4096); // compressed 2 of 5: over target
    }

    drop(memory_ctx().evict());

    assert_eq!(
        clock().count_owned(compressed().id()),
        2,
        "the pinned slots survive"
    );
    assert_eq!(
        clock().count_owned(decompressed().id()),
        2,
        "decompressed gave"
    );
    assert_eq!(clock().hand_position(compressed().id(), 0), 0);
}

/// Each cache's slots age by passes of its own hand. Evictions that take from
/// decompressed leave the compressed slots their lives, however many there
/// are.
#[test]
fn evicting_from_one_cache_does_not_age_its_sibling() {
    init_test_free_pool(16);
    let compressed_slot = insert_compressed(0, 4096);
    release_cursor(compressed());
    for i in 0..10 {
        insert_decompressed_slot((10 + i) * 4096, 4096); // compressed is 1 of 11: 9%
    }
    let lives_before = clock().lives(compressed_slot);

    for _ in 0..5 {
        drop(memory_ctx().evict());
    }

    assert_eq!(clock().count_owned(decompressed().id()), 5);
    assert_eq!(clock().lives(compressed_slot), lives_before);
}

#[test]
fn evicting_a_compressed_extent_reinforces_its_decompressed_twin() {
    init_test_free_pool(8);
    insert_compressed(0, 4096);
    release_cursor(compressed());
    let twin_slot = insert_decompressed_slot(0, 4096); // same file range
    assert_eq!(clock().lives(twin_slot), 1);

    memory_ctx().evict(); // compressed at 50% is the one to go

    assert_eq!(clock().count_owned(compressed().id()), 0);
    assert_eq!(
        clock().lives(twin_slot),
        1 + lives_at_reinforce(decompressed())
    );
}

#[test]
fn evicting_a_decompressed_page_reinforces_its_compressed_source() {
    init_test_free_pool(8);
    let source_slot = insert_compressed(0, 4096);
    release_cursor(compressed());
    let page_slot = insert_decompressed_slot(0, 4096);
    let lives_before = clock().lives(source_slot);

    memory_ctx()
        .caches()
        .reclaim(decompressed().id(), page_slot)
        .unwrap();

    assert_eq!(
        clock().lives(source_slot),
        lives_before + lives_at_reinforce(compressed())
    );
}

/// The member to evict is chosen from whatever counts the caller supplies,
/// which the evictor makes its own region's: a family over target in one
/// region and under in another gives from a different member in each.
#[test]
fn the_member_to_evict_is_judged_by_the_counts_of_the_region_being_swept() {
    init_test_free_pool(1);
    let pages = memory_ctx().caches().family_of(compressed().id());
    let compressed_heavy_region = |id: CacheId| {
        if id == compressed().id() { 3 } else { 1 }
    };
    let decompressed_heavy_region = |id: CacheId| {
        if id == compressed().id() { 1 } else { 3 }
    };

    let first = pages.choose_member_to_evict(compressed_heavy_region, |_| true, 0);
    let second = pages.choose_member_to_evict(decompressed_heavy_region, |_| true, 0);

    assert_eq!(first, Some(compressed().id()));
    assert_eq!(second, Some(decompressed().id()));
}
