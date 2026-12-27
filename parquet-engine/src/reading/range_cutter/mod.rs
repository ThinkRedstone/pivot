//! Cuts each row group's rows into [`DecodeRange`]s as its pages arrive.
//!
//! One cutter runs on every worker, fed the decompressed pages of the row
//! groups that worker claimed. It collects them per read request in a
//! [`RowGroupPages`], and as soon as every column has the pages covering
//! the next range, emits that range as a job carrying those pages for the
//! decoders. The jobs go out in row order, so the worker's own decoder
//! follows the row group as one stream while idle peers take the ranges it
//! has not reached.
//!
//! The cutter builds each column's dictionary as its page arrives, once for
//! the row group; every range carries it for its decoder to read through.
//! A dictionary that excludes a pushed-down equality constant prunes the
//! row group there and then: none of its data pages is decoded, and the
//! decompressor drops the ones still to come.

pub(crate) mod row_group_pages;
pub use row_group_pages::DecodeRange;

use crate::reading::decoding::leaf_decoders::{BuiltDictionary, LeafDecoder};
use crate::reading::decoding::{DecodePlan, ScanEqualityPredicate, WorkerAllocator};
use crate::reading::scan_live_stats::ROW_GROUP_PRUNED_BY_DICTIONARY;
use crate::types::page::{DecompressedPage, DecompressedPageType};
use ahash::HashMap;
use dispatch::OperatorBuildContext;
use dispatch::{Built, BuiltUnary};
use dispatch::{Sender, Unary, UnaryFactory};
use row_group_pages::{PageContent, RowGroupPages};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Factory for creating [`RangeCutter`] instances, one per worker thread.
pub struct RangeCutterFactory {
    /// Pushed-down equality predicates for dictionary pruning (may be empty).
    pub eq_predicates: Arc<Vec<ScanEqualityPredicate>>,
    /// The scan's claimed-but-not-yet-decoded row-group count, shared with
    /// the row-group injector, which throttles the speculative claims of an
    /// unarmed Top-N scan against it. A row group counts until its last
    /// range is decoded, on whichever worker; one that is pruned or empty
    /// is released here.
    pub outstanding_row_groups: Option<Arc<AtomicUsize>>,
    /// The worker's allocator for the dictionaries it builds.
    pub allocator: Arc<WorkerAllocator>,
}

impl UnaryFactory<DecompressedPage, DecodeRange> for RangeCutterFactory {
    type Unary = RangeCutter;

    fn build_unary(self, context: &OperatorBuildContext) -> BuiltUnary<Self::Unary> {
        Built::new(RangeCutter::new(
            self.eq_predicates,
            self.outstanding_row_groups,
            self.allocator,
            context.create_custom_stat_sender(),
        ))
    }
}

/// A row group whose pages are still arriving.
struct OpenRowGroup {
    pages: RowGroupPages,
    /// How many ranges, from the first, have been emitted.
    emitted: usize,
    /// The cutter's own leaf decoders, which build the dictionaries and
    /// decide the pruning.
    leaf_decoders: Vec<Box<dyn LeafDecoder>>,
}

/// Collects the pages of this worker's row groups and emits their
/// [`DecodeRange`]s.
pub struct RangeCutter {
    eq_predicates: Arc<Vec<ScanEqualityPredicate>>,
    /// Slab allocator for the dictionaries built here, the worker's own.
    allocator: Arc<WorkerAllocator>,
    /// What this cutter reports each row group a dictionary prunes through.
    /// It sends nothing for a query without live stats.
    custom_stat_sender: dispatch::CustomStatSender,
    /// Reads still waiting for pages, keyed by request ID. One input
    /// group can have several projections or ranges in flight.
    open: HashMap<usize, OpenRowGroup>,
    outstanding_row_groups: Option<Arc<AtomicUsize>>,
}

impl RangeCutter {
    pub fn new(
        eq_predicates: Arc<Vec<ScanEqualityPredicate>>,
        outstanding_row_groups: Option<Arc<AtomicUsize>>,
        allocator: Arc<WorkerAllocator>,
        custom_stat_sender: dispatch::CustomStatSender,
    ) -> Self {
        Self {
            eq_predicates,
            allocator,
            custom_stat_sender,
            open: HashMap::default(),
            outstanding_row_groups,
        }
    }

    /// Late pages carry the same closed flag. Keeping it on the request
    /// lets us forget the ID as soon as we emit the last range.
    fn close(&mut self, request_id: usize) {
        let open = self
            .open
            .remove(&request_id)
            .expect("a request is closed once");
        open.pages.metadata().mark_closed();
        if let Some(outstanding) = &self.outstanding_row_groups
            && (open.pages.range_count() == 0 || open.pages.metadata().is_pruned())
        {
            outstanding.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Emits the ranges that became ready, closing the row group after its
    /// last one.
    fn emit_ready_ranges(
        &mut self,
        request_id: usize,
        sender: &mut dyn Sender<DecodeRange>,
    ) -> dispatch::UnaryResult<()> {
        let open = self
            .open
            .get_mut(&request_id)
            .expect("ranges are emitted for an open row group");
        let ready = open.pages.ready_ranges();
        for index in open.emitted..ready {
            sender.send(open.pages.cut_range(index))?;
        }
        open.emitted = ready;
        if open.emitted == open.pages.range_count() {
            self.close(request_id);
        }
        Ok(())
    }
}

impl Unary<DecompressedPage, DecodeRange> for RangeCutter {
    fn consume(
        &mut self,
        page: DecompressedPage,
        output: &mut dyn Sender<DecodeRange>,
        _io: &mut dispatch::OperatorIO,
    ) -> dispatch::UnaryResult<()> {
        let metadata = page.query_row_group_metadata.clone();
        let request_id = metadata.request_id();
        if metadata.is_closed() {
            return Ok(());
        }
        if !self.open.contains_key(&request_id) {
            let plan = Arc::new(
                DecodePlan::new(&metadata, metadata.projection(), &self.eq_predicates)
                    .map_err(crate::op_err)?,
            );
            let leaf_decoders = plan
                .create_leaf_decoders(&metadata)
                .map_err(crate::op_err)?;
            let pages =
                RowGroupPages::new(metadata.clone(), plan, self.outstanding_row_groups.clone());
            self.open.insert(
                request_id,
                OpenRowGroup {
                    pages,
                    emitted: 0,
                    leaf_decoders,
                },
            );
        }
        let open = self.open.get_mut(&request_id).unwrap();
        let column = page.column_idx;
        match page.data {
            DecompressedPageType::Dict { header, data } => {
                // Built once here, for every decoder of the row group to
                // read through; a dictionary excluding the pushed-down
                // constant prunes the row group before any range is cut.
                let leaf = &open.leaf_decoders[column];
                let built = self
                    .allocator
                    .with(|allocator| leaf.build_dictionary(header, data, allocator));
                match built {
                    BuiltDictionary::Pruned => {
                        // Seen by every page of this row group still in
                        // flight: the decompressor drops its remaining data
                        // pages.
                        metadata.mark_pruned();
                        self.custom_stat_sender
                            .report(ROW_GROUP_PRUNED_BY_DICTIONARY, || {
                                metadata.row_group_metadata.describe_for_live_stats()
                            });
                        self.close(request_id);
                        return Ok(());
                    }
                    BuiltDictionary::Built(dictionary) => {
                        open.pages.insert_dictionary(column, dictionary)
                    }
                }
            }
            DecompressedPageType::Data(data) => {
                let rows = data.header.num_values as u32;
                open.pages.insert_page(
                    column,
                    page.idx,
                    page.first_row,
                    rows,
                    PageContent::Data(data),
                );
            }
            DecompressedPageType::SkippedData { header } => {
                let rows = header.num_values as u32;
                open.pages.insert_page(
                    column,
                    page.idx,
                    page.first_row,
                    rows,
                    PageContent::Skipped(header),
                );
            }
        }
        self.emit_ready_ranges(request_id, output)
    }

    fn finish(&mut self, _output: &mut dyn Sender<DecodeRange>) -> dispatch::UnaryResult<bool> {
        Ok(self.open.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading::decoding::tests::{
        cut, encode_i32s, i32_schema, make_data_page, make_rle_data_page, make_test_table,
        new_cutter, row_number_pages,
    };
    use crate::thrift::headers::PageHeader;
    use crate::types::metadata::{
        ColumnChunkMeta, QueryRowGroupMetadata, RowGroupMetadata, RowSelection,
    };
    use crate::types::table::ParquetTable;
    use arrow_array::{ArrayRef, Int32Array, Scalar};
    use bytes::Bytes;
    use dispatch::memory::init_test_free_pool;
    use dispatch::test_utils::{feed_unary, run_unary_to_completion};

    /// A table over one dictionary encoded `Int32` column.
    fn i32_dictionary_table(num_rows: i64) -> Arc<ParquetTable> {
        let file = dispatch::io::LocalFile::new(
            std::fs::File::open("/dev/null").unwrap(),
            std::path::Path::new("/dev/null"),
        )
        .unwrap();
        Arc::new(ParquetTable::new(vec![Arc::new(RowGroupMetadata {
            open_file: dispatch::io::OpenFile::Local(file),
            schema: i32_schema(&["a"]),
            columns: vec![ColumnChunkMeta {
                codec: crate::thrift::general::CompressionCodec::SNAPPY,
                dictionary_page_offset: Some(0),
                data_page_offset: 0,
                total_compressed_size: 0,
                total_uncompressed_size: 0,
                max_def_level: 0,
                physical_type: 0,
                fixed_len_byte_width: None,
                data_pages_all_dictionary: true,
                absent: false,
                pages: 0..0,
            }],
            statistics: Arc::default(),
            num_rows,
            file_row_offset: 0,
            file_row_count: num_rows as u64,
            deletes: None,
            file_row_group_idx: 0,
            page_locations: Arc::from([]),
            live_decompressed_pages: Arc::new(AtomicUsize::new(0)),
        })]))
    }

    fn i32_dict_page(metadata: QueryRowGroupMetadata, entries: &[i32]) -> DecompressedPage {
        let header = PageHeader::for_dict_page(entries.len() as i32);
        DecompressedPage {
            worker_id: 0,
            query_row_group_metadata: metadata,
            column_idx: 0,
            idx: 0,
            first_row: 0,
            data: DecompressedPageType::Dict {
                header: header.dictionary_page_header.unwrap(),
                data: vec![Bytes::from(encode_i32s(entries))],
            },
        }
    }

    fn i32_eq_predicate(value: i32) -> ScanEqualityPredicate {
        ScanEqualityPredicate {
            column_idx: 0,
            path: Vec::new(),
            value: Scalar::new(Arc::new(Int32Array::from(vec![value])) as ArrayRef),
        }
    }

    fn range_starts(ranges: &[DecodeRange]) -> Vec<u32> {
        ranges.iter().map(|range| range.rows().start).collect()
    }

    #[test]
    fn a_row_group_is_cut_into_ranges_in_row_order() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a"]), 40_000);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);

        let ranges = cut(row_number_pages(&metadata, 40_000, 20_000));

        assert_eq!(range_starts(&ranges), vec![0, 16_384, 32_768]);
        assert_eq!(ranges[2].rows(), 32_768..40_000);
    }

    /// The second page arrives first: no range is ready until the first
    /// page fills the gap, then every range is.
    #[test]
    fn a_range_waits_for_the_pages_before_it() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a"]), 40_000);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let mut pages = row_number_pages(&metadata, 40_000, 20_000);
        let first_page = pages.remove(0);
        let mut cutter = new_cutter(Vec::new());

        let before = feed_unary(&mut cutter, pages);
        let ranges = feed_unary(&mut cutter, vec![first_page]);

        assert!(before.is_empty());
        assert_eq!(range_starts(&ranges), vec![0, 16_384, 32_768]);
    }

    #[test]
    fn a_range_waits_for_every_column() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a", "b"]), 3);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let page_a = make_data_page(metadata.clone(), 0, encode_i32s(&[10, 20, 30]), 3, 0, 0);
        let page_b = make_data_page(metadata, 1, encode_i32s(&[40, 50, 60]), 3, 0, 0);
        let mut cutter = new_cutter(Vec::new());

        let after_one = feed_unary(&mut cutter, vec![page_a]);
        let after_both = feed_unary(&mut cutter, vec![page_b]);

        assert!(after_one.is_empty());
        assert_eq!(after_both.len(), 1);
    }

    #[test]
    fn a_page_arriving_after_the_last_range_is_dropped() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a"]), 3);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let page = make_data_page(metadata.clone(), 0, encode_i32s(&[10, 20, 30]), 3, 0, 0);
        let late_page = make_data_page(metadata, 0, encode_i32s(&[99]), 1, 1, 3);

        let ranges = cut(vec![page, late_page]);

        assert_eq!(ranges.len(), 1);
    }

    /// The scan's outstanding count is released once the row group's last
    /// range is decoded.
    #[test]
    fn the_outstanding_count_is_released_after_the_last_range_is_decoded() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a"]), 3);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let page = make_data_page(metadata, 0, encode_i32s(&[10, 20, 30]), 3, 0, 0);
        let outstanding = Arc::new(AtomicUsize::new(1));
        let cutter = RangeCutter::new(
            Arc::new(Vec::new()),
            Some(outstanding.clone()),
            Arc::new(WorkerAllocator::new()),
            dispatch::CustomStatSender::default(),
        );

        let mut ranges = run_unary_to_completion(cutter, vec![page]);

        let before_decode = outstanding.load(Ordering::Relaxed);
        ranges.remove(0).decoded();
        assert_eq!((before_decode, outstanding.load(Ordering::Relaxed)), (1, 0));
    }

    /// A dictionary that excludes the pushed-down constant prunes the row
    /// group as soon as it arrives, and no range is emitted.
    #[test]
    fn a_dictionary_excluding_the_constant_prunes_the_row_group() {
        init_test_free_pool(4);
        let table = i32_dictionary_table(3);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let dict = i32_dict_page(metadata.clone(), &[10, 20]);
        let cutter = RangeCutter::new(
            Arc::new(vec![i32_eq_predicate(5)]),
            None,
            Arc::new(WorkerAllocator::new()),
            dispatch::CustomStatSender::default(),
        );

        let ranges = run_unary_to_completion(cutter, vec![dict]);

        assert!(ranges.is_empty());
        assert!(metadata.is_pruned());
    }

    /// The footer records no dictionary page, yet the chunk has one and a
    /// data page indexing it overtakes it: the range waits for the
    /// dictionary and carries it.
    #[test]
    fn a_range_waits_for_a_dictionary_the_footer_does_not_record() {
        init_test_free_pool(4);
        let table = make_test_table(i32_schema(&["a"]), 3);
        let metadata = crate::test_utils::first_row_group_metadata(&table, RowSelection::All);
        let page = make_rle_data_page(metadata.clone(), 0, &[1, 0, 1], 0);
        let dict = i32_dict_page(metadata, &[10, 20]);
        let mut cutter = new_cutter(Vec::new());

        let before = feed_unary(&mut cutter, vec![page]);
        let ranges = feed_unary(&mut cutter, vec![dict]);

        assert!(before.is_empty());
        assert_eq!(ranges.len(), 1);
        assert!(ranges[0].column(0).dictionary.is_some());
    }
}
