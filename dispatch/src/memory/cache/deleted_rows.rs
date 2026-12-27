//! The deleted-rows family: the rows a table format deleted from a data
//! file, as a scan gathered them ([`DeletedRows`]).
//!
//! A table format stores the rows it deleted from a data file in objects of
//! its own, and a scan gathers them. The cache keeps one entry per data file:
//! the bytes whoever keeps the rows writes them as, which may be split
//! across slots at any byte, and beside them the objects they were gathered
//! from, each by where it is stored and the bytes of it that were read
//! ([`ObjectSlice`]).
//!
//! The objects a table stores a file's deleted rows in change as it deletes
//! more of them, so whoever looks an entry up compares the objects it covers
//! with those the table names now. An entry that covers exactly those holds
//! the file's deleted rows, and one that covers only some of them holds the
//! rows those delete, which the rows of the others are added to.
//!
//! An entry is derived from the objects of deletes and not from the bytes of
//! the data file, so it is no other form of what the pages family holds: the
//! cache is a family of its own.

use crate::io::FileRange;
use crate::memory::cache::cached::Cached;
use crate::memory::slab::FrozenSlab;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

/// Where an object is stored, which tells it from every other with nothing
/// of it opened.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ObjectLocation {
    /// The path of a local file.
    Local(PathBuf),
    /// A remote URL to the end of its path.
    Remote(String),
}

/// The bytes of an object that deleted rows were gathered from: a whole
/// object, or the part of one that holds the rows of one data file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ObjectSlice {
    pub location: ObjectLocation,
    pub range: FileRange,
}

/// The rows deleted from a data file, pinned for as long as this is held.
pub struct DeletedRows {
    /// The bytes the rows were written as, in order.
    pub bytes: Vec<FrozenSlab>,
    pub meta: DeletedRowsMeta,
}

/// What the cache keeps beside the bytes of a file's deleted rows.
#[derive(Clone)]
pub struct DeletedRowsMeta {
    /// The objects the rows were gathered from, every one of them. Where an
    /// object is stored names it for good: an object of deletes is never
    /// rewritten in place.
    pub covered_objects: Arc<HashSet<ObjectSlice>>,
}

impl Cached for DeletedRows {
    type Meta = DeletedRowsMeta;

    fn from_slabs(meta: &Self::Meta, slabs: Vec<FrozenSlab>) -> Self {
        Self {
            bytes: slabs,
            meta: meta.clone(),
        }
    }
}
