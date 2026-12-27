//! Factories that produce [`UnaryOperator`]s during the build step.
//!
//! Two factory types:
//!
//! - [`UnaryOperatorFactory`] — Chains a head factory (`OP`) with a [`UnaryFactory`] and
//!   a [`ChannelFactory`]. When built, it creates the channel, builds the head (passing
//!   it the channel's sender), and creates a [`UnaryOperator`] reading from the channel's
//!   receiver and writing to the downstream sender.
//!
//! - [`RootUnaryOperatorFactory`] — Same but for the root of a dataflow (no head).
//!   Uses a [`RootChannelFactory`] that only produces a receiver (the sender lives
//!   externally, e.g. a shared injector queue).

use crate::Identifier;
use crate::api::OperatorGraphBuilder;
use crate::api::{BuildContext, OperatorBuildContext, OperatorFactory};
use crate::operations::Built;
use crate::operations::channels::ChannelFactory;
use crate::operations::channels::{RootChannelFactory, Sender};
use crate::operations::unary::{Unary, UnaryOperator};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

/// A built [`Unary`] and its optional evictor; see [`Built`].
pub type BuiltUnary<U> = Built<U>;

/// Creates a [`Unary`] transform instance. Consumed once per worker during the build step.
pub trait UnaryFactory<I, O>: Send + 'static {
    type Unary: Unary<I, O>;

    /// Build the transform, as [`Built::new`] or, when it keeps ring slots
    /// outside the caches, [`Built::with_evictor`]. `context` says which
    /// operator of which dataflow the transform is, and hands out the sender
    /// of that operator's custom stats; most transforms ignore it.
    fn build_unary(self, context: &OperatorBuildContext) -> BuiltUnary<Self::Unary>;
}

/// An [`OperatorFactory`] that chains a head factory with a unary stage.
///
/// Type parameters:
/// - `I` — input type (what this operator reads from its channel)
/// - `O` — output type (what this operator sends downstream)
/// - `UF` — the [`UnaryFactory`] that creates the transform
/// - `C` — the [`ChannelFactory`] connecting the head to this operator
/// - `OP` — the head's [`OperatorFactory`] (upstream)
///
/// When [`build`](OperatorFactory::build) is called:
/// 1. The channel factory produces `(tx, rx)`
/// 2. The head is built with `tx` as its output sender
/// 3. A [`UnaryOperator`] is created with the `UF`'s transform, `rx`, and the downstream sender
pub struct UnaryOperatorFactory<
    I,
    O,
    UF: UnaryFactory<I, O>,
    C: ChannelFactory<I>,
    OP: OperatorFactory<I>,
> {
    head: OP,
    siblings_left: Arc<AtomicUsize>,
    unary_factory: UF,
    channel_factory: C,
    /// The plan node the operator is created for (see
    /// [`OperatorDescription::plan_node_id`](crate::OperatorDescription::plan_node_id)).
    plan_node_id: Option<Identifier>,
    _phantom: std::marker::PhantomData<fn(I) -> O>,
}

impl<I, O, UF: UnaryFactory<I, O>, C: ChannelFactory<I>, OP: OperatorFactory<I>>
    UnaryOperatorFactory<I, O, UF, C, OP>
{
    pub fn new(
        head: OP,
        unary_factory: UF,
        channel_factory: C,
        siblings_left: Arc<AtomicUsize>,
        plan_node_id: Option<Identifier>,
    ) -> Self {
        Self {
            head,
            siblings_left,
            unary_factory,
            channel_factory,
            plan_node_id,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<I: 'static, O: 'static, UF: UnaryFactory<I, O>, C: ChannelFactory<I>, OP: OperatorFactory<I>>
    OperatorFactory<O> for UnaryOperatorFactory<I, O, UF, C, OP>
{
    fn build(
        self: Box<Self>,
        sender: Box<dyn Sender<O>>,
        context: &mut BuildContext,
    ) -> OperatorGraphBuilder {
        let (tx, rx) = self.channel_factory.build();
        let chain = Box::new(self.head).build(Box::new(tx), context);
        let operator_context = context.create_next_operator_context(self.plan_node_id);
        let sender = context.count_rows_sent(operator_context.operator_idx, sender);
        let Built {
            inner: unary,
            evictor,
        } = self.unary_factory.build_unary(&operator_context);
        chain.with(
            operator_context.operator_idx,
            Box::new(UnaryOperator::new(unary, rx, sender, self.siblings_left)),
            evictor,
        )
    }
}

/// An [`OperatorFactory`] of a unary stage that several chains converge on.
///
/// Every input chain sends into the one channel the stage reads, the way
/// every stage reads its input. The graph carries an edge from each input's
/// tail to the stage, so the stage finishes only once every input chain has,
/// and a lull on one input is never mistaken for the end.
///
/// A worker with no work in the stage or after it looks for some in the
/// input chains one after the other, the last input's whole chain first: an
/// earlier input is asked only when no stage of a later one has work.
///
/// The first input keeps its type, as the head of a [`UnaryOperatorFactory`]
/// does, and with no other input the stage is the one that factory builds.
pub struct ConvergingUnaryOperatorFactory<I, O, UF, C, OP>
where
    UF: UnaryFactory<I, O>,
    C: ChannelFactory<I>,
    OP: OperatorFactory<I>,
{
    /// The head of the first input chain.
    first_input: OP,
    /// The head of every other input chain, in input order.
    other_inputs: Vec<Box<dyn OperatorFactory<I>>>,
    siblings_left: Arc<AtomicUsize>,
    unary_factory: UF,
    /// This worker's endpoint of the channel every input sends into.
    channel_factory: C,
    /// The plan node the stage is created for (see
    /// [`OperatorDescription::plan_node_id`](crate::OperatorDescription::plan_node_id)).
    plan_node_id: Option<Identifier>,
    _phantom: std::marker::PhantomData<fn(I) -> O>,
}

impl<I, O, UF, C, OP> ConvergingUnaryOperatorFactory<I, O, UF, C, OP>
where
    UF: UnaryFactory<I, O>,
    C: ChannelFactory<I>,
    OP: OperatorFactory<I>,
{
    pub fn new(
        first_input: OP,
        other_inputs: Vec<Box<dyn OperatorFactory<I>>>,
        unary_factory: UF,
        channel_factory: C,
        siblings_left: Arc<AtomicUsize>,
        plan_node_id: Option<Identifier>,
    ) -> Self {
        Self {
            first_input,
            other_inputs,
            siblings_left,
            unary_factory,
            channel_factory,
            plan_node_id,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<I: 'static, O: 'static, UF, C, OP> OperatorFactory<O>
    for ConvergingUnaryOperatorFactory<I, O, UF, C, OP>
where
    UF: UnaryFactory<I, O>,
    C: ChannelFactory<I>,
    C::Sender: Clone,
    OP: OperatorFactory<I>,
{
    /// Build the stage over the first input's chain, then every other input
    /// as a side graph feeding that same stage.
    fn build(
        self: Box<Self>,
        sender: Box<dyn Sender<O>>,
        context: &mut BuildContext,
    ) -> OperatorGraphBuilder {
        let (tx, rx) = self.channel_factory.build();
        let first_chain = Box::new(self.first_input).build(Box::new(tx.clone()), context);
        let operator_context = context.create_next_operator_context(self.plan_node_id);
        let sender = context.count_rows_sent(operator_context.operator_idx, sender);
        let Built {
            inner: unary,
            evictor,
        } = self.unary_factory.build_unary(&operator_context);
        let mut graph = first_chain.with(
            operator_context.operator_idx,
            Box::new(UnaryOperator::new(unary, rx, sender, self.siblings_left)),
            evictor,
        );
        for input in self.other_inputs {
            let side = input.build(Box::new(tx.clone()), context);
            graph = graph.with_input_side_graph(side);
        }
        graph
    }
}

/// Like [`UnaryOperatorFactory`], but for the root of a dataflow (no upstream head).
///
/// Uses a [`RootChannelFactory`] that only produces a receiver — the sender lives
/// externally (e.g. a shared [`Injector`](crossbeam_deque::Injector) queue that
/// distributes row group requests across workers).
pub struct RootUnaryOperatorFactory<I, O, UF: UnaryFactory<I, O>, C: RootChannelFactory<I>> {
    siblings_left: Arc<AtomicUsize>,
    unary_factory: UF,
    channel_factory: C,
    /// The plan node the operator is created for (see
    /// [`OperatorDescription::plan_node_id`](crate::OperatorDescription::plan_node_id)).
    plan_node_id: Option<Identifier>,
    _phantom: std::marker::PhantomData<fn(I) -> O>,
}

impl<I, O, UF: UnaryFactory<I, O>, C: RootChannelFactory<I>> RootUnaryOperatorFactory<I, O, UF, C> {
    pub fn new(
        unary_factory: UF,
        channel_factory: C,
        siblings_left: Arc<AtomicUsize>,
        plan_node_id: Option<Identifier>,
    ) -> Self {
        Self {
            siblings_left,
            unary_factory,
            channel_factory,
            plan_node_id,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<I: 'static, O: 'static, UF: UnaryFactory<I, O>, C: RootChannelFactory<I>> OperatorFactory<O>
    for RootUnaryOperatorFactory<I, O, UF, C>
{
    fn build(
        self: Box<Self>,
        sender: Box<dyn Sender<O>>,
        context: &mut BuildContext,
    ) -> OperatorGraphBuilder {
        let operator_context = context.create_next_operator_context(self.plan_node_id);
        let sender = context.count_rows_sent(operator_context.operator_idx, sender);
        let rx = self.channel_factory.build(&operator_context);
        let Built {
            inner: unary,
            evictor,
        } = self.unary_factory.build_unary(&operator_context);
        OperatorGraphBuilder::root(
            operator_context.operator_idx,
            Box::new(UnaryOperator::new(unary, rx, sender, self.siblings_left)),
            evictor,
        )
    }
}
