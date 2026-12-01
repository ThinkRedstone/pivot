//! PostgreSQL wire adapters around the transport-neutral query executor.

use std::fmt::Debug;
use std::sync::Arc;

use crate::execution::{
    Command, ExecuteOptions, Execution, ScalarValue, StatementOutput, is_truthy,
};
use crate::server::arrow_to_pgwire::{PGRowBatch, build_field_info, encode_batch};
use crate::server::auth::Authenticator;
use crate::server::copy_session;
use crate::server::parameters::{
    PivotQueryParser, PreparedStatement, decode_parameters, pg_types_for_parameters,
};
use crate::server::peer_hang_up::PeerHangUp;
use arrow_schema::{Field, Schema};
use async_trait::async_trait;
use catalog::connections::{ConnectionRegistry, RegisteredConnection};
use catalog::metastore::Metastore;
use dispatch::{LiveStatsMessage, LiveStatsSubscription};
use futures::{Sink, SinkExt, stream};
use pgwire::api::auth::StartupHandler;
use pgwire::api::cancel::{CancelHandler, DefaultCancelHandler};
use pgwire::api::copy::CopyHandler;
use pgwire::api::portal::{Format, Portal};
use pgwire::api::query::{ExtendedQueryHandler, SimpleQueryHandler};
use pgwire::api::results::{
    CopyResponse, DescribePortalResponse, DescribeStatementResponse, FieldFormat, FieldInfo,
    QueryResponse, Response, Tag,
};
use pgwire::api::stmt::StoredStatement;
use pgwire::api::store::PortalStore;
use pgwire::api::{
    ClientInfo, ClientPortalStore, ConnectionManager, PgWireConnectionState, PgWireServerHandlers,
};
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::messages::PgWireBackendMessage;
use pgwire::messages::copy::{CopyData, CopyDone, CopyFail};
use pgwire::messages::response::NoticeResponse;
use planner::CopyFormat;
use std::time::Duration;
use tracing::{info, warn};

/// Per-connection flag toggled with `SET pivot_stats = true`.
const STATS_FLAG: &str = crate::execution::STATS_VARIABLE;

/// Per-connection setting written by `SET live_stats_interval_ms = <ms>`:
/// the interval in milliseconds, present only while live stats are on.
const LIVE_STATS_INTERVAL_SETTING: &str = crate::execution::LIVE_STATS_INTERVAL_VARIABLE;

/// What every live-stats notice starts with, followed by one message as JSON
/// (see [`dispatch::LiveStatsMessage::to_json`]).
const LIVE_STATS_NOTICE_PREFIX: &str = "live_stats: ";

/// Per-connection flag toggled with `SET perf = 1`.
#[cfg(feature = "perf")]
const PERF_FLAG: &str = "perf";

pub(super) fn into_pgwire_error(error: crate::execution::Error) -> PgWireError {
    user_error(error.to_string())
}

pub(super) fn user_error(message: String) -> PgWireError {
    let info = ErrorInfo::new("ERROR".to_string(), "XX000".to_string(), message);
    PgWireError::UserError(Box::new(info))
}

/// The fatal error that ends a session whose client is gone.
fn client_lost_error() -> PgWireError {
    let info = ErrorInfo::new(
        "FATAL".to_string(),
        "08006".to_string(),
        "connection to client lost".to_string(),
    );
    PgWireError::UserError(Box::new(info))
}

fn fields_for_columns(
    columns: Vec<crate::execution::ResultColumn>,
    format: FieldFormat,
) -> Arc<Vec<FieldInfo>> {
    let schema = Arc::new(Schema::new(
        columns
            .into_iter()
            .map(|column| Field::new(column.name, column.data_type, true))
            .collect::<Vec<_>>(),
    ));
    build_field_info(&schema, format)
}

fn build_query_response(
    columns: Vec<crate::execution::ResultColumn>,
    batches: Vec<PGRowBatch>,
    format: FieldFormat,
) -> Response {
    let fields = batches.first().map_or_else(
        || fields_for_columns(columns, format),
        |batch| batch.fields.clone(),
    );
    Response::Query(QueryResponse::new(
        fields,
        stream::iter(batches.into_iter().flat_map(|batch| batch.rows).map(Ok)),
    ))
}

fn build_command_response(command: Command) -> Response {
    match command {
        Command::Insert { rows } => {
            Response::Execution(Tag::new("INSERT").with_oid(0).with_rows(rows))
        }
        Command::Delete { rows } => {
            Response::Execution(Tag::new("DELETE").with_rows(rows as usize))
        }
        Command::CreateTable => Response::Execution(Tag::new("CREATE TABLE")),
        Command::CreateSchema => Response::Execution(Tag::new("CREATE SCHEMA")),
        Command::CreateUser => Response::Execution(Tag::new("CREATE USER")),
        Command::DropTable => Response::Execution(Tag::new("DROP TABLE")),
        Command::Compact => Response::Execution(Tag::new("COMPACT")),
        Command::Vacuum => Response::Execution(Tag::new("VACUUM")),
        Command::Begin => Response::Execution(Tag::new("BEGIN")),
        Command::Commit => Response::Execution(Tag::new("COMMIT")),
        Command::Rollback => Response::Execution(Tag::new("ROLLBACK")),
    }
}

/// One connection's pgwire query frontend for the shared executor.
pub struct PivotQueryHandler {
    executor: Arc<crate::execution::Executor>,
    query_parser: Arc<PivotQueryParser>,
    /// Tells when this connection's client has gone away.
    peer_hang_up: PeerHangUp,
}

impl PivotQueryHandler {
    pub fn new(executor: Arc<crate::execution::Executor>, peer_hang_up: PeerHangUp) -> Self {
        Self {
            query_parser: Arc::new(PivotQueryParser::new(executor.clone())),
            executor,
            peer_hang_up,
        }
    }

    async fn run_query(
        &self,
        query: &str,
        parameters: Vec<ScalarValue>,
        format: FieldFormat,
        collect_stats: bool,
        with_perf: bool,
        live_stats: Option<LiveStatsSubscription>,
    ) -> crate::execution::Result<Execution<PGRowBatch>> {
        #[cfg(feature = "perf")]
        let mut perf_guard = if with_perf {
            let sql = query.to_string();
            tokio::task::spawn_blocking(move || crate::server::perf::start(&sql))
                .await
                .ok()
                .flatten()
        } else {
            None
        };
        #[cfg(not(feature = "perf"))]
        let _ = with_perf;
        #[cfg(feature = "perf")]
        let profile = perf_guard.is_some();
        #[cfg(not(feature = "perf"))]
        let profile = false;

        let result = self
            .executor
            .execute_with_output(
                query.to_string(),
                parameters,
                ExecuteOptions {
                    collect_stats,
                    profile,
                    live_stats,
                },
                move |batch| {
                    encode_batch(batch, format)
                        .map_err(|error| dispatch::UnaryError::Operator(Box::new(error)))
                },
            )
            .await;

        #[cfg(feature = "perf")]
        if let Some(perf) = perf_guard.take() {
            let _ = tokio::task::spawn_blocking(move || drop(perf)).await;
        }
        result
    }
}

fn apply_set<C: ClientInfo>(
    client: &mut C,
    name: &str,
    value: Option<&str>,
) -> PgWireResult<Response> {
    // The session time zone is fixed to UTC: every timestamptz renders,
    // parses, and truncates in UTC. A `SET TimeZone` to a UTC spelling is
    // accepted (drivers send one at startup), anything else is refused so a
    // client never gets UTC answers while believing another zone applies.
    // `RESET TimeZone` restores the default, which is UTC already.
    if name.eq_ignore_ascii_case("timezone")
        && let Some(zone) = value
        && !is_utc_zone(zone)
    {
        return Err(user_error(format!(
            "unsupported TimeZone {zone:?}: this server runs sessions in UTC only"
        )));
    }
    if name.eq_ignore_ascii_case(STATS_FLAG) {
        if value.is_some_and(is_truthy) {
            client
                .metadata_mut()
                .insert(STATS_FLAG.to_string(), "on".to_string());
        } else {
            client.metadata_mut().remove(STATS_FLAG);
        }
    }
    if name.eq_ignore_ascii_case(LIVE_STATS_INTERVAL_SETTING) {
        let interval_ms = match value {
            Some(value) => value.trim_matches('\'').parse::<u64>().map_err(|_| {
                user_error(format!(
                    "{LIVE_STATS_INTERVAL_SETTING} takes a whole number of milliseconds, got {value:?}"
                ))
            })?,
            None => 0,
        };
        if interval_ms == 0 {
            client.metadata_mut().remove(LIVE_STATS_INTERVAL_SETTING);
        } else {
            client.metadata_mut().insert(
                LIVE_STATS_INTERVAL_SETTING.to_string(),
                interval_ms.to_string(),
            );
        }
    }
    #[cfg(feature = "perf")]
    if name.eq_ignore_ascii_case(PERF_FLAG) {
        if value.is_some_and(is_truthy) {
            client
                .metadata_mut()
                .insert(PERF_FLAG.to_string(), "on".to_string());
        } else {
            client.metadata_mut().remove(PERF_FLAG);
        }
    }
    Ok(Response::Execution(Tag::new(if value.is_none() {
        "RESET"
    } else {
        "SET"
    })))
}

/// The `TimeZone` spellings that mean UTC. Offset spellings are not expanded
/// beyond the common zero offsets; a session asking for any other zone is
/// refused rather than quietly served UTC.
fn is_utc_zone(zone: &str) -> bool {
    matches!(
        zone.to_ascii_lowercase().trim_matches('\''),
        "utc" | "etc/utc" | "gmt" | "etc/gmt" | "+00" | "+00:00" | "00:00"
    )
}

fn stats_on<C: ClientInfo>(client: &C) -> bool {
    client
        .metadata()
        .get(STATS_FLAG)
        .is_some_and(|value| value == "on")
}

/// How often the connection asked for live stats, or `None` when it did not.
///
/// `SET` stores only a positive number, but a client can also send the
/// setting as a startup parameter, which nothing has checked: there too 0
/// means off, and anything that is not a whole number of milliseconds is an
/// error.
fn read_live_stats_interval<C: ClientInfo>(client: &C) -> PgWireResult<Option<Duration>> {
    let Some(interval_ms) = client.metadata().get(LIVE_STATS_INTERVAL_SETTING) else {
        return Ok(None);
    };
    let interval_ms = interval_ms.parse::<u64>().map_err(|_| {
        user_error(format!(
            "{LIVE_STATS_INTERVAL_SETTING} takes a whole number of milliseconds, got {interval_ms:?}"
        ))
    })?;
    Ok((interval_ms > 0).then(|| Duration::from_millis(interval_ms)))
}

/// Send the client `first`, when there is one, and then every message
/// already waiting in `receiver`, each as a notice: the
/// [`LIVE_STATS_NOTICE_PREFIX`] and then the message as JSON.
///
/// The connection is flushed once, after the last of them. A scan reports
/// every row group it touches in a message of its own, so a query sends
/// hundreds of them, and a write to the socket for each one costs more than
/// the notice itself. The messages that arrive during one flush go out
/// together in the next.
async fn send_waiting_live_stats<C>(
    client: &mut C,
    first: Option<LiveStatsMessage>,
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<LiveStatsMessage>,
) -> PgWireResult<()>
where
    C: Sink<PgWireBackendMessage> + Unpin + Send + Sync,
    C::Error: Debug,
    PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
{
    let mut next_message = first.or_else(|| receiver.try_recv().ok());
    if next_message.is_none() {
        return Ok(());
    }
    while let Some(message) = next_message {
        let notice = NoticeResponse::from(ErrorInfo::new(
            "INFO".to_string(),
            "00000".to_string(),
            format!("{LIVE_STATS_NOTICE_PREFIX}{}", message.to_json()),
        ));
        client
            .feed(PgWireBackendMessage::NoticeResponse(notice))
            .await?;
        next_message = receiver.try_recv().ok();
    }
    client.flush().await?;
    Ok(())
}

#[cfg(feature = "perf")]
fn perf_on<C: ClientInfo>(client: &C) -> bool {
    client
        .metadata()
        .get(PERF_FLAG)
        .is_some_and(|value| value == "on")
}

#[async_trait]
impl CopyHandler for PivotQueryHandler {
    async fn on_copy_data<C>(&self, client: &mut C, data: CopyData) -> PgWireResult<()>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        copy_session::push_copy(client, data.data)
            .await
            .map_err(copy_session::Error::into_pgwire)
    }

    async fn on_copy_done<C>(&self, client: &mut C, _done: CopyDone) -> PgWireResult<()>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let count = copy_session::finish_copy(client).await.map_err(|error| {
            warn!(%error, "copy from stdin failed");
            error.into_pgwire()
        })?;
        info!(rows = count, "copy from stdin committed");
        client
            .send(PgWireBackendMessage::CommandComplete(
                Tag::new("COPY").with_rows(count).into(),
            ))
            .await?;
        // In the extended protocol pgwire leaves the connection in copy-in
        // state; step out of it so the client's trailing Sync reaches the
        // extended handler and gets its ReadyForQuery. (The simple-protocol
        // loop resets the state itself.)
        if matches!(client.state(), PgWireConnectionState::CopyInProgress(true)) {
            client.set_state(PgWireConnectionState::ReadyForQuery);
        }
        Ok(())
    }

    async fn on_copy_fail<C>(&self, client: &mut C, fail: CopyFail) -> PgWireError
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        copy_session::abort_copy(client).await;
        copy_session::Error::ClientAbort(fail.message).into_pgwire()
    }
}

impl PivotQueryHandler {
    /// Execute one statement and build its wire response, its rows encoded
    /// in `format`. Shared by the simple and extended protocols; a COPY FROM
    /// STDIN switches the connection into copy-in mode on the way out.
    async fn execute_statement<C>(
        &self,
        client: &mut C,
        query: &str,
        parameters: Vec<ScalarValue>,
        format: FieldFormat,
    ) -> PgWireResult<Response>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let with_stats = stats_on(client);
        #[cfg(feature = "perf")]
        let with_perf = perf_on(client);
        #[cfg(not(feature = "perf"))]
        let with_perf = false;

        // Reported as this connection's statement until it drops: when this
        // function returns, or for a COPY FROM STDIN when the copy ends.
        let running_statement = client
            .session_extensions()
            .get::<RegisteredConnection>()
            .expect("a connection is registered when its startup completes")
            .run_statement(query);

        info!(sql = %query, "query received");
        // For a connection that asked for live stats, the workers running the
        // statement send their messages into a channel, and the loop below
        // forwards each one to the client as it arrives.
        let (live_stats, mut live_stats_receiver) = match read_live_stats_interval(client)? {
            Some(interval) => {
                let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
                let subscription = LiveStatsSubscription {
                    interval,
                    // The receiver is gone only once this statement's reply
                    // is, and nobody is left to read the message then.
                    sender: Arc::new(move |message: LiveStatsMessage| {
                        let _ = sender.send(message);
                    }),
                };
                (Some(subscription), Some(receiver))
            }
            None => (None, None),
        };
        let run_query =
            self.run_query(query, parameters, format, with_stats, with_perf, live_stats);
        tokio::pin!(run_query);
        let peer_hang_up = self.peer_hang_up.wait();
        tokio::pin!(peer_hang_up);
        // A statement nobody is waiting for is dropped, which cancels it.
        let execution = loop {
            tokio::select! {
                execution = &mut run_query => break execution,
                hung_up = &mut peer_hang_up => {
                    hung_up?;
                    info!(sql = %query, "client disconnected, query cancelled");
                    return Err(client_lost_error());
                }
                message = async {
                    match &mut live_stats_receiver {
                        Some(receiver) => receiver.recv().await,
                        None => std::future::pending().await,
                    }
                } => match (message, &mut live_stats_receiver) {
                    (Some(message), Some(receiver)) => {
                        send_waiting_live_stats(client, Some(message), receiver).await?
                    }
                    // Every sender is gone, so nothing more will arrive.
                    _ => live_stats_receiver = None,
                },
            }
        };
        // Every worker has sent its last message by the time the statement's
        // execution returns, whether it succeeded or failed. Forward the ones
        // the loop had not got to.
        if let Some(receiver) = &mut live_stats_receiver {
            send_waiting_live_stats(client, None, receiver).await?;
        }
        let execution = execution.map_err(|error| {
            warn!(%error, sql = %query, "query failed");
            into_pgwire_error(error)
        })?;

        if with_stats {
            let notice = NoticeResponse::from(ErrorInfo::new(
                "INFO".to_string(),
                "00000".to_string(),
                execution.stats.summary(),
            ));
            client
                .send(PgWireBackendMessage::NoticeResponse(notice))
                .await?;
        }

        let response = match execution.output {
            StatementOutput::Rows { columns, batches } => {
                build_query_response(columns, batches, format)
            }
            StatementOutput::Command(command) => build_command_response(command),
            StatementOutput::Set { name, value } => apply_set(client, &name, value.as_deref())?,
            StatementOutput::CopyFromStdin(ingest) => {
                // The CopyInResponse's format code tells clients whether the
                // payload is text rows (which psql reads from the terminal or
                // a file as is) or binary (the Arrow IPC stream, exempt from
                // any text handling).
                let format_code: i8 = match ingest.format() {
                    CopyFormat::Text(_) => 0,
                    CopyFormat::ArrowIpc => 1,
                };
                let columns = copy_session::begin_copy(client, *ingest, running_statement)
                    .await
                    .map_err(|error| {
                        warn!(%error, sql = %query, "copy from stdin failed to start");
                        error.into_pgwire()
                    })?;
                info!(sql = %query, "copy from stdin started");
                Response::CopyIn(CopyResponse::new(format_code, columns, stream::empty()))
            }
        };

        info!(sql = %query, "query succeeded");
        Ok(response)
    }
}

#[async_trait]
impl SimpleQueryHandler for PivotQueryHandler {
    async fn do_query<C>(&self, client: &mut C, query: &str) -> PgWireResult<Vec<Response>>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        Ok(vec![
            self.execute_statement(client, query, Vec::new(), FieldFormat::Text)
                .await?,
        ])
    }
}

/// The one wire format a Bind's result-column format request asks every
/// column to use. Rows are encoded in a single format, so a request mixing
/// text and binary columns is refused.
fn resolve_result_format(format: &Format) -> PgWireResult<FieldFormat> {
    match format {
        Format::UnifiedText => Ok(FieldFormat::Text),
        Format::UnifiedBinary => Ok(FieldFormat::Binary),
        Format::Individual(codes) => {
            let formats = codes.iter().map(|c| FieldFormat::from(*c));
            if formats.clone().all(|f| f == FieldFormat::Text) {
                Ok(FieldFormat::Text)
            } else if formats.clone().all(|f| f == FieldFormat::Binary) {
                Ok(FieldFormat::Binary)
            } else {
                Err(user_error(
                    "result format codes mix text and binary columns, which is not supported"
                        .into(),
                ))
            }
        }
    }
}

#[async_trait]
impl ExtendedQueryHandler for PivotQueryHandler {
    type Statement = PreparedStatement;
    type QueryParser = PivotQueryParser;

    fn query_parser(&self) -> Arc<Self::QueryParser> {
        self.query_parser.clone()
    }

    async fn do_describe_statement<C>(
        &self,
        _client: &mut C,
        target: &StoredStatement<Self::Statement>,
    ) -> PgWireResult<DescribeStatementResponse>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let statement = &target.statement;
        let parameter_types = pg_types_for_parameters(statement)?;
        Ok(match &statement.columns {
            // Result formats are only chosen at Bind, so a statement
            // describes its columns as text, as a Postgres server does.
            Some(columns) => DescribeStatementResponse::new(
                parameter_types,
                fields_for_columns(columns.clone(), FieldFormat::Text)
                    .as_ref()
                    .clone(),
            ),
            None => DescribeStatementResponse::new(parameter_types, Vec::new()),
        })
    }

    async fn do_describe_portal<C>(
        &self,
        _client: &mut C,
        target: &Portal<Self::Statement>,
    ) -> PgWireResult<DescribePortalResponse>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let format = resolve_result_format(&target.result_column_format)?;
        Ok(match &target.statement.statement.columns {
            Some(columns) => DescribePortalResponse::new(
                fields_for_columns(columns.clone(), format).as_ref().clone(),
            ),
            None => DescribePortalResponse::new(Vec::new()),
        })
    }

    async fn do_query<C>(
        &self,
        client: &mut C,
        portal: &Portal<Self::Statement>,
        _max_rows: usize,
    ) -> PgWireResult<Response>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        // Resolved before executing, so a refused request has no effects.
        let format = resolve_result_format(&portal.result_column_format)?;
        let parameters = decode_parameters(portal)?;
        self.execute_statement(client, &portal.statement.statement.sql, parameters, format)
            .await
    }
}

/// What every connection's handlers are built from.
pub struct PivotHandlers {
    query_executor: Arc<crate::execution::Executor>,
    cancel_handler: Arc<DefaultCancelHandler>,
    authenticator: Authenticator,
}

impl PivotHandlers {
    /// `connections` is where every connection that logs in is registered,
    /// for `system.connections` to report.
    pub fn new(
        query_executor: Arc<crate::execution::Executor>,
        metastore: Arc<dyn Metastore>,
        connections: Arc<ConnectionRegistry>,
    ) -> Self {
        let manager = Arc::new(ConnectionManager::new());
        Self {
            query_executor,
            cancel_handler: Arc::new(DefaultCancelHandler::new(manager.clone())),
            authenticator: Authenticator::new(metastore, manager, connections),
        }
    }

    /// The handlers for one connection, whose statements stop when
    /// `peer_hang_up` reports its client gone.
    pub fn for_connection(self: Arc<Self>, peer_hang_up: PeerHangUp) -> ConnectionHandlers {
        ConnectionHandlers {
            query_handler: Arc::new(PivotQueryHandler::new(
                self.query_executor.clone(),
                peer_hang_up,
            )),
            shared: self,
        }
    }
}

/// The startup, query, cancel, and unsupported-protocol handlers handed to
/// pgwire for one connection.
pub struct ConnectionHandlers {
    query_handler: Arc<PivotQueryHandler>,
    shared: Arc<PivotHandlers>,
}

impl PgWireServerHandlers for ConnectionHandlers {
    fn simple_query_handler(&self) -> Arc<impl SimpleQueryHandler> {
        self.query_handler.clone()
    }

    fn startup_handler(&self) -> Arc<impl StartupHandler> {
        self.shared.authenticator.startup_handler()
    }

    fn cancel_handler(&self) -> Arc<impl CancelHandler> {
        self.shared.cancel_handler.clone()
    }

    fn extended_query_handler(&self) -> Arc<impl pgwire::api::query::ExtendedQueryHandler> {
        self.query_handler.clone()
    }

    fn copy_handler(&self) -> Arc<impl pgwire::api::copy::CopyHandler> {
        self.query_handler.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::is_truthy;

    #[test]
    fn truthy_set_values_are_case_insensitive() {
        assert!(is_truthy("TRUE"));
        assert!(is_truthy("yes"));
        assert!(!is_truthy("off"));
    }
}
