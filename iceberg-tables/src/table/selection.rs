//! Which files a scan reads, selected through the parts of the table's data
//! manifests the cache holds ([`manifest_reader`](super::manifest_reader)),
//! of which a scan reads the columns its filters compare.
//!
//! A scan's files come in the order its version fixes and nothing sorts:
//! partition by partition in their order, a partition's manifests in
//! manifest-list order, and a manifest's files as it lists them.
//!
//! What a scan's filters require is resolved once (`FileSelector`): of a
//! manifest by its manifest-list entry, of a partition by its tuple, and of
//! a file by the bounds its manifest records for the columns the filters
//! compare. The filters are bound to the table's schema once, and
//! projected once onto each partition spec the table lists. A scan's
//! partitions are those the manifests the filters cannot rule out hold a
//! file of, whose tuple the filters keep.

use std::sync::Arc;

use arrow_buffer::BooleanBuffer;
use iceberg::expr::{BoundPredicate, PredicateOperator};
use iceberg::spec::{Datum, PartitionSpecRef, Schema, SchemaRef, TableMetadata};
use object_storage::ObjectPath;
use planner::expression::Expression;

use super::manifest_reader::{ManifestReader, PartitionSlice, WantedPartitions};
use super::{SelectedFiles, Table};
use crate::files::deletes::SelectedDataFile;
use crate::files::manifest_list::ListedManifest;
use crate::files::manifest_parts::CachedPartitionFiles;
use crate::files::partition::Partition;
use crate::files::pruning::{self, ComparedColumn, FieldRange, PartitionPruner};
use crate::{Error, Result};

/// Which declared columns may hold a NULL, and which a NaN, in the files a
/// scan selected.
struct SelectedColumnStats {
    /// The field id of each declared column; `None` for a column the
    /// table's schema gives none.
    field_ids: Vec<Option<i32>>,
    /// Whether the table's schema lets a file hold a NULL in each declared
    /// column.
    declared_nullability: Vec<bool>,
    /// Whether some selected file may hold a NULL in each declared column.
    may_hold_nulls: Vec<bool>,
    /// Whether some selected file may hold a NaN in each declared column.
    may_hold_nans: Vec<bool>,
    is_any_file_selected: bool,
}

impl SelectedColumnStats {
    fn new(table: &Table) -> Self {
        let schema = table.metadata().current_schema();
        Self {
            field_ids: table
                .columns()
                .iter()
                .map(|column| schema.field_id_by_name(&column.name))
                .collect(),
            declared_nullability: table.declared_nullability(),
            may_hold_nulls: vec![false; table.columns().len()],
            may_hold_nans: vec![false; table.columns().len()],
            is_any_file_selected: false,
        }
    }

    /// Count the files of `files` whose bit `is_selected` has set among
    /// the selected: a column may hold a NULL in one unless its manifest
    /// entry counts none, which an entry of a file written without the
    /// column does not. A column the table's schema lets no file hold a
    /// NULL in is not looked at. A column may hold a NaN in one unless its
    /// manifest entry counts none.
    fn observe(&mut self, files: &CachedPartitionFiles, is_selected: &BooleanBuffer) {
        if is_selected.count_set_bits() == 0 {
            return;
        }
        self.is_any_file_selected = true;
        let columns = self.field_ids.iter().zip(&self.declared_nullability);
        for ((field_id, is_declared_nullable), may_hold_nulls) in
            columns.zip(&mut self.may_hold_nulls)
        {
            if *may_hold_nulls || !is_declared_nullable {
                continue;
            }
            *may_hold_nulls = match field_id.and_then(|field_id| files.find_stats_field(field_id)) {
                None => true,
                Some(field_position) => files.may_hold_nulls(is_selected, field_position),
            };
        }
        for (field_id, may_hold_nans) in self.field_ids.iter().zip(&mut self.may_hold_nans) {
            if *may_hold_nans {
                continue;
            }
            *may_hold_nans =
                match field_id.and_then(|field_id| files.find_nan_counted_field(field_id)) {
                    None => true,
                    Some(field_position) => files.may_hold_nans(is_selected, field_position),
                };
        }
    }

    /// Whether the manifest of every selected file counts no NaN of each
    /// declared column. `false` for every column when no file is selected.
    fn list_nan_free(&self) -> Vec<bool> {
        self.may_hold_nans
            .iter()
            .map(|may_hold_nans| self.is_any_file_selected && !may_hold_nans)
            .collect()
    }

    /// Whether each declared column may hold a NULL in a selected file.
    fn into_nullability(self) -> Vec<bool> {
        self.declared_nullability
            .iter()
            .zip(self.may_hold_nulls)
            .map(|(is_declared_nullable, may_hold_nulls)| {
                *is_declared_nullable && (may_hold_nulls || !self.is_any_file_selected)
            })
            .collect()
    }
}

impl Table {
    /// What a scan over the filters of `selector` selects: the files it reads, each located
    /// for reading, those that the files' partition values and column
    /// bounds cannot rule out, by partition in their order, a partition's
    /// manifests in manifest-list order and a manifest's files as it lists
    /// them; how many of them each partition holds; the parts of the
    /// table's manifests they were selected through; whether each declared
    /// column may hold a NULL in one of them; and whether their manifests
    /// count no NaN of it in any of them.
    ///
    /// Only the manifests whose manifest-list entries the filters cannot
    /// rule out are looked at, and of those only the partitions the
    /// filters keep are read. A manifest is read and parsed only for a
    /// part of it the cache does not hold, and one parsed to learn its
    /// partitions leaves the files of the kept ones with the reader.
    pub(crate) fn select_scan_files(&self, selector: &FileSelector) -> Result<SelectedFiles> {
        let mut reader = ManifestReader::new(self, selector.compared_field_ids().collect());
        let partition_slices = self.load_matching_slices(selector, &mut reader)?;

        let mut files = Vec::new();
        let mut partitions = Vec::new();
        let mut column_stats = SelectedColumnStats::new(self);
        for slices in &partition_slices {
            let files_before = files.len();
            for slice in slices {
                let is_selected = selector.select_files(slice);
                column_stats.observe(&slice.files, &is_selected);
                for position in is_selected.set_indices() {
                    let located = self.location.locate_file_at_path(
                        &ObjectPath::new(slice.files.path(position)),
                        slice.files.size(position),
                    )?;
                    let file_uri = slice.files.file_uri(position);
                    let recorded_file_uri =
                        (file_uri != located.file.path.as_str()).then(|| file_uri.to_string());
                    files.push(SelectedDataFile {
                        located,
                        recorded_file_uri,
                        sequence_number: slice.files.commit_sequence(position),
                    });
                }
            }
            let selected_count = files.len() - files_before;
            if selected_count > 0 {
                partitions.push((Arc::clone(&slices[0].partition), selected_count));
            }
        }
        tracing::debug!(
            table = %self.name,
            partitions = partition_slices.len(),
            files = files.len(),
            "selected Iceberg files"
        );
        Ok(SelectedFiles {
            files,
            partitions,
            read_parts: reader.read_parts,
            nan_free: column_stats.list_nan_free(),
            nullability: column_stats.into_nullability(),
        })
    }

    /// The files of each partition whose values the filters of `selector`
    /// keep, by partition in their order, with the bounds `reader` reads: a
    /// slice for each manifest the filters cannot rule out that holds one, in
    /// manifest-list order.
    pub(crate) fn load_matching_slices(
        &self,
        selector: &FileSelector,
        reader: &mut ManifestReader<'_>,
    ) -> Result<Vec<Vec<Arc<PartitionSlice>>>> {
        let manifests = selector.select_manifests(self.manifest_list.list_data_manifests());
        let mut tuple_values = Vec::new();
        let mut keeps = |partition: &Arc<Partition>| {
            selector
                .may_partition_match(partition, &mut tuple_values)
                .map_err(|source| Error::InvalidPartitionMetadata {
                    table: self.name.to_string(),
                    source: Box::new(source),
                })
        };
        let partitions =
            reader.match_partitions(&manifests, WantedPartitions::Matching(&mut keeps))?;
        reader.load_slices(&partitions)
    }
}

/// What a scan's filters require of a table's partitions and files,
/// resolved once for all of them: a file is described by the bounds its
/// manifest records for its columns, and by the partition values of the
/// spec it was written under when the table lists that spec.
pub(crate) struct FileSelector {
    row_filters: Vec<BoundPredicate>,
    /// What the filters require of a tuple of each partition spec the table
    /// lists, in spec id order.
    partition_pruners: Vec<(i32, PartitionPruner)>,
    /// How the table's files record the columns the filters compare.
    columns: ColumnsByFileSchema,
}

impl FileSelector {
    /// What `filters` require of the files of the table `metadata`
    /// describes.
    pub(crate) fn new(metadata: &TableMetadata, filters: &[Expression]) -> iceberg::Result<Self> {
        let schema = metadata.current_schema();
        let row_filters = pruning::bind_filters(schema, filters);
        let mut partition_pruners = Vec::new();
        for partition_spec in metadata.partition_specs_iter() {
            let pruner = PartitionPruner::new(schema, partition_spec, &row_filters)?;
            partition_pruners.push((partition_spec.spec_id(), pruner));
        }
        partition_pruners.sort_unstable_by_key(|(spec_id, _)| *spec_id);
        Ok(Self {
            columns: ColumnsByFileSchema::resolve(metadata, &row_filters),
            row_filters,
            partition_pruners,
        })
    }

    /// Those of `manifests` whose files may hold a row satisfying every
    /// filter, by the partition summaries of their manifest-list entries
    /// against what the filters require of a tuple of each one's spec. A
    /// manifest of a spec the table does not list is kept.
    pub(crate) fn select_manifests<'m>(
        &self,
        manifests: &'m [ListedManifest],
    ) -> Vec<&'m ListedManifest> {
        let may_match = |manifest: &&ListedManifest| {
            let pruner = find_by_id(&self.partition_pruners, manifest.file().partition_spec_id);
            pruner.is_none_or(|pruner| manifest.may_match_predicate(pruner.partition_filter()))
        };
        manifests.iter().filter(may_match).collect()
    }

    /// Whether a file of `partition` may hold a row satisfying every filter,
    /// by the partition's tuple alone. `values` is scratch space the caller
    /// keeps from one partition to the next.
    pub(crate) fn may_partition_match(
        &self,
        partition: &Partition,
        values: &mut Vec<FieldRange>,
    ) -> iceberg::Result<bool> {
        match find_by_id(&self.partition_pruners, partition.spec_id()) {
            Some(pruner) => pruner.may_partition_match(partition.tuple(), values),
            None => Ok(true),
        }
    }

    /// The ids of the fields the filters read, each once:
    /// the columns whose bounds [`select_files`](Self::select_files) reads.
    pub(crate) fn compared_field_ids(&self) -> impl Iterator<Item = i32> {
        self.columns.list_field_ids()
    }

    /// The files of `slice`, those of one partition whose tuple the
    /// filters keep in one manifest, read with the bounds of the compared
    /// columns, whose column bounds may hold a row satisfying every filter:
    /// a bit for each file, set for one that is.
    pub(crate) fn select_files(&self, slice: &PartitionSlice) -> BooleanBuffer {
        let selection = self.columns.select_bounds(slice);
        let mut selected = BooleanBuffer::new_set(selection.file_count);
        for row_filter in &self.row_filters {
            selected &= &selection.may_match_predicate(row_filter);
        }
        selected
    }
}

/// What a deletion's conditions require of a file for all of them to be true
/// of its every row, resolved once for all files: a condition is true of
/// every row by the values of the file's partition, of the spec it was
/// written under when the table lists that spec, or by the bounds its
/// manifest records for its columns.
pub(crate) struct WholeFileSelector {
    /// What makes each condition true of a row.
    conditions: Vec<BoundPredicate>,
    /// The table's current schema, which the conditions are bound to.
    schema: SchemaRef,
    /// The partition specs the table lists, in spec id order.
    partition_specs: Vec<(i32, PartitionSpecRef)>,
    /// How the table's files record the columns the conditions read.
    columns: ColumnsByFileSchema,
}

impl WholeFileSelector {
    /// What `conditions` require of a file of the table `metadata`
    /// describes to be true of its every row.
    pub(crate) fn new(metadata: &TableMetadata, conditions: &[Expression]) -> Self {
        let schema = metadata.current_schema();
        let conditions = pruning::bind_conditions_strictly(schema, conditions);
        let mut partition_specs: Vec<(i32, PartitionSpecRef)> = metadata
            .partition_specs_iter()
            .map(|partition_spec| (partition_spec.spec_id(), partition_spec.clone()))
            .collect();
        partition_specs.sort_unstable_by_key(|(spec_id, _)| *spec_id);
        Self {
            columns: ColumnsByFileSchema::resolve(metadata, &conditions),
            conditions,
            schema: schema.clone(),
            partition_specs,
        }
    }

    /// The ids of the fields the conditions read, each once: the columns
    /// whose bounds [`select_files`](Self::select_files) reads.
    pub(crate) fn compared_field_ids(&self) -> impl Iterator<Item = i32> {
        self.columns.list_field_ids()
    }

    /// The files of `slice`, those of one partition in one manifest, read
    /// with the bounds of the compared columns, whose every row the
    /// conditions are all true of: a bit for each file, set for one that is.
    /// Each condition is so by the partition's tuple or by the file's
    /// bounds. `partition_values` is scratch space the caller keeps from one
    /// slice to the next.
    pub(crate) fn select_files(
        &self,
        slice: &PartitionSlice,
        partition_values: &mut Vec<FieldRange>,
    ) -> iceberg::Result<BooleanBuffer> {
        partition_values.clear();
        let partition = &slice.partition;
        if let Some(partition_spec) = find_by_id(&self.partition_specs, partition.spec_id()) {
            let tuple = partition.tuple();
            pruning::read_source_ranges(&self.schema, partition_spec, tuple, partition_values)?;
        }
        let selection = self.columns.select_bounds(slice);
        let mut selected = BooleanBuffer::new_set(selection.file_count);
        for condition in &self.conditions {
            if !pruning::must_match_predicate(condition, partition_values) {
                selected &= &selection.must_match_predicate(condition);
            }
        }
        Ok(selected)
    }
}

/// How files record the columns some predicates read, by the schema a file
/// was written under.
struct ColumnsByFileSchema {
    /// The columns for each schema the table lists, in schema id order.
    by_schema_id: Vec<(i32, Vec<ComparedColumn>)>,
    /// The columns for a file whose schema the table no longer lists.
    for_unlisted_schema: Vec<ComparedColumn>,
}

impl ColumnsByFileSchema {
    /// The columns `predicates` read, as the files of the table `metadata`
    /// describes record them.
    fn resolve(metadata: &TableMetadata, predicates: &[BoundPredicate]) -> Self {
        let compared_columns = pruning::list_compared_fields(predicates);
        let resolve_columns = |file_schema: Option<&Schema>| -> Vec<ComparedColumn> {
            compared_columns
                .iter()
                .map(|column| ComparedColumn::resolve(column, file_schema))
                .collect()
        };
        let mut by_schema_id: Vec<(i32, Vec<ComparedColumn>)> = metadata
            .schemas_iter()
            .map(|file_schema| (file_schema.schema_id(), resolve_columns(Some(file_schema))))
            .collect();
        by_schema_id.sort_unstable_by_key(|(schema_id, _)| *schema_id);
        Self {
            by_schema_id,
            for_unlisted_schema: resolve_columns(None),
        }
    }

    /// The ids of the columns, each once.
    fn list_field_ids(&self) -> impl Iterator<Item = i32> {
        self.for_unlisted_schema
            .iter()
            .map(ComparedColumn::field_id)
    }

    /// What the manifest of `slice` records of the columns in its files.
    fn select_bounds<'s>(&'s self, slice: &'s PartitionSlice) -> BoundsSelection<'s> {
        let files = &slice.files;
        let columns = match find_by_id(&self.by_schema_id, files.schema_id()) {
            Some(columns) => columns,
            None => &self.for_unlisted_schema,
        };
        BoundsSelection {
            columns,
            file_count: files.count_files(),
            slice,
        }
    }
}

/// What one manifest records of the columns some predicates read, in the
/// files of one partition: which of those files may hold something a
/// predicate is true for, and which hold nothing else.
struct BoundsSelection<'s> {
    /// How the files of the manifest record the compared columns.
    columns: &'s [ComparedColumn],
    file_count: usize,
    /// The files, with what the manifest records of the compared columns
    /// in them.
    slice: &'s PartitionSlice,
}

impl BoundsSelection<'_> {
    /// A bit for each file: whether it may hold something `predicate` is
    /// true for, what [`pruning::may_match_predicate`] answers of the file's
    /// manifest entry. The bits of a predicate's two sides are combined a
    /// word at a time.
    fn may_match_predicate(&self, predicate: &BoundPredicate) -> BooleanBuffer {
        match predicate {
            BoundPredicate::AlwaysFalse => BooleanBuffer::new_unset(self.file_count),
            BoundPredicate::And(children) => {
                let [left, right] = children.inputs();
                &self.may_match_predicate(left) & &self.may_match_predicate(right)
            }
            BoundPredicate::Or(children) => {
                let [left, right] = children.inputs();
                &self.may_match_predicate(left) | &self.may_match_predicate(right)
            }
            BoundPredicate::Unary(test) => {
                let field_id = test.term().field().id;
                match test.op() {
                    PredicateOperator::IsNull => self.may_hold_null(field_id),
                    PredicateOperator::NotNull => self.may_hold_value(field_id),
                    _ => BooleanBuffer::new_set(self.file_count),
                }
            }
            BoundPredicate::Binary(comparison) => self.may_match_comparison(
                comparison.term().field().id,
                comparison.op(),
                std::iter::once(comparison.literal()),
            ),
            // A field is in the set when it equals one of its values.
            BoundPredicate::Set(set) if set.op() == PredicateOperator::In => self
                .may_match_comparison(
                    set.term().field().id,
                    PredicateOperator::Eq,
                    set.literals().iter(),
                ),
            _ => BooleanBuffer::new_set(self.file_count),
        }
    }

    /// A bit for each file: whether `predicate` is true of its every row,
    /// what [`pruning::must_match_predicate`] answers of the file's manifest
    /// entry.
    fn must_match_predicate(&self, predicate: &BoundPredicate) -> BooleanBuffer {
        match predicate {
            BoundPredicate::AlwaysTrue => BooleanBuffer::new_set(self.file_count),
            BoundPredicate::And(children) => {
                let [left, right] = children.inputs();
                &self.must_match_predicate(left) & &self.must_match_predicate(right)
            }
            BoundPredicate::Or(children) => {
                let [left, right] = children.inputs();
                &self.must_match_predicate(left) | &self.must_match_predicate(right)
            }
            BoundPredicate::Unary(test) => {
                let field_id = test.term().field().id;
                match test.op() {
                    PredicateOperator::IsNull => !&self.may_hold_value(field_id),
                    PredicateOperator::NotNull => !&self.may_hold_null(field_id),
                    _ => BooleanBuffer::new_unset(self.file_count),
                }
            }
            // The field satisfies a comparison in every row when it is NULL
            // in none, and no value may satisfy the opposite comparison.
            BoundPredicate::Binary(comparison) => {
                let field = comparison.term().field();
                let may_satisfy_opposite = self.may_match_comparison(
                    field.id,
                    comparison.op().negate(),
                    std::iter::once(comparison.literal()),
                );
                if field.required {
                    !&may_satisfy_opposite
                } else {
                    !&(&self.may_hold_null(field.id) | &may_satisfy_opposite)
                }
            }
            _ => BooleanBuffer::new_unset(self.file_count),
        }
    }

    fn find_column(&self, field_id: i32) -> Option<&ComparedColumn> {
        let mut columns = self.columns.iter();
        columns.find(|column| column.field_id() == field_id)
    }

    /// A bit for each file: whether the field `field_id` may be NULL in some
    /// row. A file the manifest records nothing of the field for may hold one.
    fn may_hold_null(&self, field_id: i32) -> BooleanBuffer {
        let files = &self.slice.files;
        match files.find_stats_field(field_id) {
            Some(field_position) => !&files.select_null_free(field_position),
            None => BooleanBuffer::new_set(self.file_count),
        }
    }

    /// A bit for each file: whether the field `field_id` may have an actual
    /// value in some row, not NULL.
    fn may_hold_value(&self, field_id: i32) -> BooleanBuffer {
        if let Some(bounds) = self.slice.find_bounds(field_id) {
            return !&bounds.only_nulls;
        }
        // The manifest records nothing of the field: a file without the
        // column is NULL in every row, and any other may have a value.
        let is_written = self
            .find_column(field_id)
            .is_none_or(ComparedColumn::is_written);
        if is_written {
            BooleanBuffer::new_set(self.file_count)
        } else {
            BooleanBuffer::new_unset(self.file_count)
        }
    }

    /// A bit for each file: whether it may hold a value of the field
    /// `field_id` that satisfies `<operator> constant` for one of
    /// `constants`. A field that is none of the compared columns is
    /// unknown, and may.
    fn may_match_comparison<'c>(
        &self,
        field_id: i32,
        operator: PredicateOperator,
        constants: impl ExactSizeIterator<Item = &'c Datum>,
    ) -> BooleanBuffer {
        let Some(column) = self.find_column(field_id) else {
            return BooleanBuffer::new_set(self.file_count);
        };
        let constant_count = constants.len();
        match self.slice.may_match_comparison(column, operator, constants) {
            Some(may_match) => may_match,
            // The manifest records nothing of the column: its values are
            // unknown in a file that has the column, and all NULL in one
            // that does not.
            None if column.is_written() && constant_count > 0 => {
                BooleanBuffer::new_set(self.file_count)
            }
            None => BooleanBuffer::new_unset(self.file_count),
        }
    }
}

/// The entry under `id` of `entries`, which are in id order.
fn find_by_id<Entry>(entries: &[(i32, Entry)], id: i32) -> Option<&Entry> {
    let position = entries
        .binary_search_by_key(&id, |(entry_id, _)| *entry_id)
        .ok()?;
    Some(&entries[position].1)
}
