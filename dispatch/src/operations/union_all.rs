//! A UNION ALL concatenates the rows of several chains into one stream.
//!
//! Every input chain sends its batches into one ordinary work-stealing
//! channel, which a single [`UnionAll`] stage reads the way every stage reads
//! its input. The graph carries an edge from each input's tail to that stage,
//! so it converges on all of them: it finishes only once every input chain
//! has, and a lull on one input is never mistaken for the end.
//!
//! The inputs emit batches of their own schemas, which agree in column types
//! but not necessarily in field names or declared nullability. Downstream
//! stages may take the first batch's schema as the schema of all (a sort's
//! merge does), so the stage restamps every batch with one uniform schema.

use crate::api::{BuildContext, OperatorFactory, OperatorGraphBuilder};
use crate::operations::channels::{ChannelFactory, Sender};
use crate::operations::unary::{self, ConvergingUnaryOperatorFactory, Unary, UnaryFactory};
use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

/// The stage the inputs of a UNION ALL converge on. It forwards each batch
/// under the uniform output schema.
pub struct UnionAll {
    /// Whether each output column can hold NULLs. Every restamped field is
    /// declared with this nullability, so it has to be sound for every input.
    nullable: Arc<Vec<bool>>,
    /// The uniform schema the most recent batch was restamped to. Inputs
    /// build a new schema for every batch, so the next batch is matched to
    /// this one by what its columns hold rather than by pointer, and most
    /// batches reuse it instead of rebuilding the fields.
    latest_uniform_schema: Option<SchemaRef>,
}

impl UnionAll {
    pub fn new(nullable: Arc<Vec<bool>>) -> Self {
        Self {
            nullable,
            latest_uniform_schema: None,
        }
    }

    /// Build the uniform schema for batches arriving with `input` as their
    /// schema, or reuse the latest one when it fits.
    ///
    /// Field data types are kept per batch rather than fixed up front: a
    /// variant column's physical layout differs per file, so only its tag
    /// and nullability are uniform, not its struct shape.
    fn build_uniform_schema(&mut self, input: &SchemaRef) -> SchemaRef {
        assert_eq!(
            input.fields().len(),
            self.nullable.len(),
            "a UNION ALL input emits exactly the union's columns"
        );
        if let Some(uniform) = &self.latest_uniform_schema
            && uniform
                .fields()
                .iter()
                .zip(input.fields())
                .all(|(uniform_field, input_field)| {
                    uniform_field.data_type() == input_field.data_type()
                        && uniform_field.metadata() == input_field.metadata()
                })
        {
            return uniform.clone();
        }
        let fields: Vec<_> = input
            .fields()
            .iter()
            .zip(self.nullable.iter())
            .enumerate()
            .map(|(i, (field, &nullable))| {
                field
                    .as_ref()
                    .clone()
                    .with_name(format!("col{i}"))
                    .with_nullable(nullable)
            })
            .collect();
        let uniform = Arc::new(Schema::new(fields));
        self.latest_uniform_schema = Some(uniform.clone());
        uniform
    }
}

impl Unary<RecordBatch, RecordBatch> for UnionAll {
    fn consume(
        &mut self,
        batch: RecordBatch,
        sender: &mut dyn Sender<RecordBatch>,
        _io: &mut crate::io::OperatorIO,
    ) -> unary::Result<()> {
        let schema = self.build_uniform_schema(batch.schema_ref());
        let (_, columns, _) = batch.into_parts();
        let restamped = RecordBatch::try_new(schema, columns)
            .expect("a UNION ALL input's batch matches the union's declared columns");
        sender.send(restamped)?;
        Ok(())
    }
}

impl UnaryFactory<RecordBatch, RecordBatch> for UnionAll {
    type Unary = Self;
    fn build_unary(self, _: &crate::OperatorBuildContext) -> crate::Built<Self> {
        crate::Built::new(self)
    }
}

/// Feed several record-batch streams into the same transform. The transform
/// decides whether to keep the original schemas or normalize them for SQL.
pub struct MergedInputsFactory<C, UF> {
    /// The head of each input chain, in input order.
    pub inputs: Vec<Box<dyn OperatorFactory<RecordBatch>>>,
    /// This worker's endpoint of the channel every input sends into.
    pub channel_factory: C,
    /// How many workers' converging stages have not finished yet.
    pub siblings_left: Arc<AtomicUsize>,
    pub transform: UF,
    /// The plan node the converging stage is created for (see
    /// [`OperatorDescription::plan_node_id`](crate::OperatorDescription::plan_node_id)).
    pub plan_node_id: Option<crate::Identifier>,
}

impl<C, UF, O: 'static> OperatorFactory<O> for MergedInputsFactory<C, UF>
where
    C: ChannelFactory<RecordBatch>,
    C::Sender: Clone,
    UF: UnaryFactory<RecordBatch, O>,
{
    /// Build the converging stage over the first input's chain, then every
    /// other input as a side graph feeding that same stage.
    fn build(
        self: Box<Self>,
        sender: Box<dyn Sender<O>>,
        context: &mut BuildContext,
    ) -> OperatorGraphBuilder {
        let mut inputs = self.inputs.into_iter();
        let first_input = inputs.next().expect("at least one input stream");
        Box::new(ConvergingUnaryOperatorFactory::new(
            first_input,
            inputs.collect(),
            self.transform,
            self.channel_factory,
            self.siblings_left,
            self.plan_node_id,
        ))
        .build(sender, context)
    }
}
