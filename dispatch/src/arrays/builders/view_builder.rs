//! [`ViewBuilder`]: an [`ArrayBuilder`] that produces Arrow byte-view
//! arrays (`StringViewArray` or `BinaryViewArray`, per the `V` type parameter).
//!
//! Each value is stored as a 128-bit *view*. Short values (≤ 12 bytes)
//! are inlined; longer values reference a `(block_id, offset)` into the
//! `buffers` list. The builder accumulates views in a slab-allocated buffer
//! and converts to the finished array with zero copies on
//! [`into_array`](ArrayBuilder::into_array). The two flavours share this one
//! physical layout; `V` only decides the array type the leaf's schema declares.

use std::marker::PhantomData;
use std::sync::Arc;

use arrow_array::types::ByteViewType;
use arrow_array::{ArrayRef, GenericByteViewArray, builder::make_view};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};

use super::ArrayBuilder;
use super::bitmap_builder::expand_present;
use crate::arrays::retain_live_values;
use crate::memory::{SlabAllocator, SlabBuffer};

/// Accumulates 128-bit views and their backing data blocks, then finalises
/// into a `GenericByteViewArray<V>`.
///
/// Does not reuse `GenericByteViewBuilder` because it needs slab-allocated
/// storage and direct control over the view buffer.
pub struct ViewBuilder<V: ByteViewType> {
    /// Slab-allocated buffer of 128-bit views (one per value).
    pub views: SlabBuffer<u128>,
    /// Number of views pushed so far.
    len: usize,
    /// Data blocks referenced by non-inline views.
    pub buffers: Vec<Buffer>,
    phantom: PhantomData<V>,
}

impl<V: ByteViewType> ViewBuilder<V> {
    /// Registers a data block and returns its block ID (used in non-inline
    /// views to reference string data).
    ///
    /// A page decoder registers the buffer it is reading from once per run it
    /// decodes, and a page is consumed as many runs when nulls or a pushed-down
    /// filter mask break it up. The same buffer offered again right after
    /// itself gets its existing id back, so the array names each page once
    /// however many runs were cut from it. Only the last entry is compared:
    /// runs from one page are consecutive, and a buffer that comes back after
    /// another was registered in between is rare enough to take a fresh entry.
    pub fn append_block(&mut self, block: Buffer) -> u32 {
        if let Some(last) = self.buffers.last()
            && last.as_ptr() == block.as_ptr()
            && last.len() == block.len()
        {
            return self.buffers.len() as u32 - 1;
        }
        let block_id = self.buffers.len() as u32;
        self.buffers.push(block);
        block_id
    }

    /// # Safety
    /// This method is only safe when:
    /// - `block` is a valid index, i.e., the return value of `append_block`
    /// - `offset` and `offset + len` are valid indices into the buffer
    /// - The `(offset, offset + len)` is valid value for the native type.
    pub unsafe fn append_view_unchecked(&mut self, block: u32, offset: u32, len: u32) {
        let b = unsafe { self.buffers.get_unchecked(block as usize) };
        let end = offset.saturating_add(len);
        let b = unsafe { b.get_unchecked(offset as usize..end as usize) };

        let view = make_view(b, block, offset);

        self.views[self.len] = view;
        self.len += 1;
    }

    /// Directly append a view to the view array.
    /// This is used when we create a StringViewArray from a dictionary whose values are StringViewArray.
    ///
    /// # Safety
    /// The `view` must be a valid view as per the ByteView spec.
    pub unsafe fn append_raw_view_unchecked(&mut self, view: &u128) {
        self.views[self.len] = *view;
        self.len += 1;
    }
}

impl<V: ByteViewType> ArrayBuilder for ViewBuilder<V> {
    type Element = u128;

    fn with_capacity(allocator: &mut SlabAllocator, capacity: usize) -> Self {
        Self {
            views: allocator.create_slab_buffer(capacity, false),
            len: 0,
            buffers: vec![],
            phantom: PhantomData,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, element: &Self::Element, amount: usize) {
        for _ in 0..amount {
            self.views[self.len] = *element;
            self.len += 1;
        }
    }

    #[inline]
    fn spare_mut(&mut self, count: usize) -> &mut [u128] {
        let start = self.len;
        self.len += count;
        unsafe { std::slice::from_raw_parts_mut(self.views.ptr_at_index(start), count) }
    }

    fn expand_present(&mut self, rows: usize, present: usize, presence: &[u8], first_bit: usize) {
        let start = self.len - present;
        self.len = start + rows;
        // A zero view is an empty inline value, which is what a null slot
        // must hold for the array to be safe to interpret.
        let slots = unsafe { std::slice::from_raw_parts_mut(self.views.ptr_at_index(start), rows) };
        expand_present(slots, present, presence, first_bit, 0);
    }

    fn retain_live(&mut self, live: &BooleanBuffer) {
        // SAFETY: the first `len` views are written. A view kept points into
        // a block the builder still holds.
        let views = unsafe { std::slice::from_raw_parts_mut(self.views.ptr_at_index(0), self.len) };
        self.len = retain_live_values(views, live);
    }

    fn into_array(self, null_buffer: Option<Buffer>) -> ArrayRef {
        let len = self.len;
        let buffer = self.views.into_buffer(len * size_of::<u128>());
        let scalar_buffer = ScalarBuffer::new(buffer, 0, len);
        let nulls = null_buffer
            .map(|b| NullBuffer::new(BooleanBuffer::new(b, 0, len)))
            .filter(|n| n.null_count() != 0);
        // Safety: every view was built with `make_view` over an in-bounds
        // slice of its block, or is the zeroed view (a valid empty inline
        // string) written under null slots. For the string flavour, the bytes
        // come from a column the resolved schema types as UTF-8 text.
        unsafe {
            Arc::new(GenericByteViewArray::<V>::new_unchecked(
                scalar_buffer,
                self.buffers,
                nulls,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::init_test_free_pool;
    use arrow_array::types::StringViewType;

    #[test]
    fn registering_the_same_buffer_again_returns_its_existing_id() {
        init_test_free_pool(4);
        let mut allocator = SlabAllocator::new(true);
        let mut builder = ViewBuilder::<StringViewType>::with_capacity(&mut allocator, 4);
        let page = Buffer::from(vec![0u8; 64]);

        let first = builder.append_block(page.clone());
        let again = builder.append_block(page.clone());

        assert_eq!(first, again);
        assert_eq!(builder.buffers.len(), 1);
    }

    #[test]
    fn a_different_buffer_gets_a_new_id() {
        init_test_free_pool(4);
        let mut allocator = SlabAllocator::new(true);
        let mut builder = ViewBuilder::<StringViewType>::with_capacity(&mut allocator, 4);

        let first = builder.append_block(Buffer::from(vec![0u8; 64]));
        let second = builder.append_block(Buffer::from(vec![1u8; 64]));

        assert_ne!(first, second);
        assert_eq!(builder.buffers.len(), 2);
    }
}
