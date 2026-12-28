---
title: Architecture
description: How Pivot separates metadata, storage, planning, and execution.
sidebar:
  order: 1
---

## System architecture

Pivot separates query execution, data access, and server metadata into distinct layers. This separation allows the same execution engine to operate across different data sources, including Iceberg and Delta Lake, and across deployment models ranging from a local shell to a distributed server cluster. It also allows multiple deployments to share the same data sources, metadata layer, or both.

These responsibilities are split across five core components:
- [Dispatch execution pool](#dispatch-execution-pool) - Executes physical plans across a pool of workers responsible for computation and I/O.
- [Planner](#planner) - Translates SQL queries into optimized physical execution plans.
- [Catalog](#catalog) - Connects the planner to named datastores and maintains the datastore snapshots used by each query.
- [Datastore](#datastore) - Manages schemas, tables, table versions, and the underlying data files.
- [Metastore](#metastore) - Manages server-level configuration, including users, authentication, and datastore connections.

### Dispatch execution pool

The Dispatch execution engine is responsible for receiving a query’s physical execution plan and reliably executing it across a set of Dispatch workers: a collection of workers, one per CPU core, that perform the computation, networking, and I/O required to execute a query.

<figure class="arch-figure">
<svg viewBox="0 0 920 352" role="img" aria-labelledby="dispatch-pool-title dispatch-pool-desc">
<title id="dispatch-pool-title">A physical execution plan runs across the Dispatch worker pool</title>
<desc id="dispatch-pool-desc">The query's physical execution plan is dispatched to a pool with one worker per CPU core. Workers 1, 2, and N each perform computation, networking, and other I/O.</desc>
<defs>
<marker id="dispatch-pool-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" class="arch-arrowhead" />
</marker>
</defs>
<rect x="320" y="16" width="280" height="64" rx="3" class="arch-panel" />
<text x="460" y="43" text-anchor="middle" class="arch-title">Physical execution plan</text>
<text x="460" y="65" text-anchor="middle" class="arch-muted">operators + data flow</text>
<rect x="40" y="116" width="840" height="220" rx="3" class="arch-panel" />
<text x="64" y="147" class="arch-title">Dispatch pool</text>
<text x="856" y="147" text-anchor="end" class="arch-muted">one worker per CPU core</text>
<path d="M460,80 V177 M187,177 H733" class="arch-line" />
<path d="M187,177 V199" class="arch-line" marker-end="url(#dispatch-pool-arrow)" />
<path d="M460,177 V199" class="arch-line" marker-end="url(#dispatch-pool-arrow)" />
<path d="M733,177 V199" class="arch-line" marker-end="url(#dispatch-pool-arrow)" />
<rect x="64" y="202" width="246" height="110" rx="2" class="arch-inner" />
<text x="80" y="227" class="arch-title">Worker 1</text>
<text x="294" y="227" text-anchor="end" class="arch-muted">CPU core 1</text>
<line x1="64" y1="240" x2="310" y2="240" class="arch-rule" />
<text x="80" y="266" class="arch-label">Computation</text>
<text x="80" y="291" class="arch-label">Networking + other I/O</text>
<rect x="337" y="202" width="246" height="110" rx="2" class="arch-inner" />
<text x="353" y="227" class="arch-title">Worker 2</text>
<text x="567" y="227" text-anchor="end" class="arch-muted">CPU core 2</text>
<line x1="337" y1="240" x2="583" y2="240" class="arch-rule" />
<text x="353" y="266" class="arch-label">Computation</text>
<text x="353" y="291" class="arch-label">Networking + other I/O</text>
<text x="596.5" y="264" text-anchor="middle" class="arch-label">…</text>
<rect x="610" y="202" width="246" height="110" rx="2" class="arch-inner" />
<text x="626" y="227" class="arch-title">Worker N</text>
<text x="840" y="227" text-anchor="end" class="arch-muted">CPU core N</text>
<line x1="610" y1="240" x2="856" y2="240" class="arch-rule" />
<text x="626" y="266" class="arch-label">Computation</text>
<text x="626" y="291" class="arch-label">Networking + other I/O</text>
</svg>
</figure>

Once a query has been dispatched to the pool, each CPU worker is responsible for executing its share of the physical plan and scheduling operations to make efficient use of the CPU caches. If a worker has just produced an output that is still hot in cache, for example, it will prefer to continue with the next operator in the pipeline rather than switch to unrelated work whose data is not cache-resident.

Workers try to preserve this locality whenever possible, but not at the expense of parallelism. Cross-worker work stealing allows idle workers to pick up work from busier ones, keeping execution balanced and preventing a single worker from becoming a bottleneck while other CPU cores sit idle.

When multiple queries run concurrently, workers try to balance how CPU resources are shared between them. Scheduling favors cache locality when possible, while ensuring that no single query monopolizes the available CPU time or causes other queries to starve.

Beyond CPU work, the Dispatch worker also handles IO requests and prioritizes between them. For example, a "Materialize" operator that enriches existing data with additional columns, takes precedence over the input operator feeding it, to prevent a scenario where the channel between the two fills up and takes all available memory.

<figure class="arch-figure" style="max-width: 620px;">
<svg viewBox="0 0 620 104" role="img" aria-labelledby="materialize-priority-title materialize-priority-desc">
<title id="materialize-priority-title">Prioritizing materialization drains buffered input</title>
<desc id="materialize-priority-desc">Input reads produce record batches that wait in a channel for materialization to fetch additional columns. Prioritizing materialization drains the channel and releases memory held by waiting batches.</desc>
<defs>
<marker id="materialize-priority-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" class="arch-arrowhead" />
</marker>
</defs>
<rect x="16" y="16" width="132" height="72" rx="3" class="arch-panel" />
<text x="82" y="44" text-anchor="middle" class="arch-title">Input</text>
<text x="82" y="69" text-anchor="middle" class="arch-muted">reads new data</text>
<path d="M151,52 H211" class="arch-line" marker-end="url(#materialize-priority-arrow)" />
<rect x="216" y="16" width="160" height="72" rx="3" class="arch-inner" />
<text x="296" y="41" text-anchor="middle" class="arch-label">Waiting batches</text>
<rect x="258" y="55" width="20" height="16" rx="1" class="arch-cell" />
<rect x="286" y="55" width="20" height="16" rx="1" class="arch-cell" />
<rect x="314" y="55" width="20" height="16" rx="1" class="arch-cell" />
<path d="M379,52 H439" class="arch-line" marker-end="url(#materialize-priority-arrow)" />
<rect x="444" y="16" width="160" height="72" rx="3" class="arch-panel" />
<text x="524" y="44" text-anchor="middle" class="arch-title">Materialize</text>
<text x="524" y="69" text-anchor="middle" class="arch-muted">fetch columns</text>
</svg>
</figure>

<span id="dispatch"></span>

### Planner

Pivot's planner uses a fork of DuckDB to parse SQL, resolve table and column references, and optimize the logical plan. Pivot then translates that plan into its own execution operators.

A query passes through four stages:

1. Parsing - DuckDB's PostgreSQL-derived parser checks the SQL syntax and builds an abstract syntax tree (AST) representing the statement's expressions and clauses, such as projections, filters, joins, and ordering.
2. Binding and logical planning - the binder resolves table and column references against the query's catalog snapshot, resolves aliases and function calls, and checks expression types. It produces a logical plan describing the operations needed to answer the query.
3. Logical optimization - the optimizer rewrites the plan to reduce unnecessary work. This includes evaluating constant expressions in advance, pushing filters closer to table scans, removing unused columns, choosing join order using available row-count estimates, and more.
4. Physical translation and compilation - Pivot converts the optimized logical plan into its own operators and expressions, then applies additional refinements, such as pushing eligible limits into grouped aggregations. It selects execution implementations for scans, joins, and aggregations and connects the operators into a parallel dataflow ready to run on the Dispatch worker pool.

<figure class="arch-figure">
<svg viewBox="0 0 920 290" role="img" aria-labelledby="planner-flow-title planner-flow-desc">
<title id="planner-flow-title">From SQL to a Pivot execution plan</title>
<desc id="planner-flow-desc">SQL passes through four stages in the query planner: parsing into an AST, binding and logical planning using the catalog snapshot, logical optimization, and physical translation and compilation into a dataflow for the Dispatch pool. The dashed arrow supplies catalog metadata to binding.</desc>
<defs>
<marker id="planner-flow-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" class="arch-arrowhead" />
</marker>
</defs>
<rect x="132" y="24" width="748" height="164" rx="3" class="arch-panel" />
<text x="154" y="53" class="arch-title">Query planner</text>
<rect x="40" y="96" width="72" height="52" rx="3" class="arch-panel" />
<text x="76" y="127" text-anchor="middle" class="arch-title">SQL</text>
<path d="M114,122 H150" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<rect x="154" y="76" width="160" height="88" rx="2" class="arch-inner" />
<text x="234" y="103" text-anchor="middle" class="arch-label">1. Parse</text>
<text x="234" y="137" text-anchor="middle" class="arch-muted">AST</text>
<path d="M316,122 H332" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<rect x="336" y="76" width="160" height="88" rx="2" class="arch-inner" />
<text x="416" y="103" text-anchor="middle" class="arch-label">2. Bind + plan</text>
<text x="416" y="137" text-anchor="middle" class="arch-muted">Logical plan</text>
<path d="M498,122 H514" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<rect x="518" y="76" width="160" height="88" rx="2" class="arch-inner" />
<text x="598" y="103" text-anchor="middle" class="arch-label">3. Optimize</text>
<text x="598" y="137" text-anchor="middle" class="arch-muted">Optimized plan</text>
<path d="M680,122 H696" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<rect x="700" y="76" width="160" height="88" rx="2" class="arch-inner" />
<text x="780" y="99" text-anchor="middle" class="arch-label">4. Translate</text>
<text x="780" y="119" text-anchor="middle" class="arch-label">and compile</text>
<text x="780" y="145" text-anchor="middle" class="arch-muted">Dataflow</text>
<rect x="336" y="220" width="160" height="52" rx="3" class="arch-panel" />
<text x="416" y="243" text-anchor="middle" class="arch-label">Catalog snapshot</text>
<text x="416" y="261" text-anchor="middle" class="arch-tiny">schemas + tables</text>
<path d="M416,220 V168" stroke-dasharray="4 5" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<path d="M780,164 V216" class="arch-line" marker-end="url(#planner-flow-arrow)" />
<rect x="700" y="220" width="160" height="52" rx="3" class="arch-panel" />
<text x="780" y="251" text-anchor="middle" class="arch-title">Dispatch pool</text>
</svg>
</figure>

<span id="planning"></span>

The planner resolves a statement against the query's catalog snapshot and
pushes projections and predicates into the scan. Partition values, file
statistics, row-group statistics, and dictionaries can eliminate work before
any column data is decoded.

### Catalog

The catalog is Pivot's bridge between the [planner](#planner) and the
[datastores](#datastore).
It keeps track of the datastores available on a server and routes table lookups
to the right one. Through this interface, the planner discovers schemas and
tables, resolves column names and types, and obtains metadata such as row-count
estimates without needing to understand how each datastore persists its data.

Each query opens a catalog transaction. The first time it accesses a datastore,
the transaction captures that datastore's snapshot and reuses it for the rest
of the query. Planning, scans, and late materialization therefore agree on the
same table versions and file sets, even if a background refresh discovers newer
data while the query is running. Snapshots are taken independently for each
datastore, not as one atomic snapshot across all datastores.

The catalog also exposes a read-only "virtual" [system tables datastore](/docs/reference/system-tables/), so users can query metadata about the current running pivot instance.

### Datastore

A datastore is a collection of schemas and tables exposed to Pivot through a common interface. Each configured datastore implementation handles table discovery, metadata, snapshots, and supported read and write operations for its underlying storage or table format.

Pivot supports/exposes three kinds of datastore.

- **pivotlake** stores Parquet files in a local directory or bucket.
  When you create a database, you can choose Iceberg v3 (the default)
  or Delta Lake as the underlying table format for all tables in that
  database. Existing databases retain their format.
- **Iceberg REST catalogs** (`iceberg`) supply namespaces, table locations,
  and metadata. Pivot can read, create, drop, and write eligible tables.
  The catalog owns maintenance.
- **System tables** (`system`) expose read-only information about the
  running instance.

See [datastore capabilities](/docs/reference/server/datastores/#datastores)
for supported writes and configuration.

A server can expose multiple datastores, with tables addressed as `datastore.schema.table`.

For example, a query can join orders in a pivotlake datastore named `analytics` with customer
details in an Iceberg datastore named `lake`:

```sql
SELECT
    orders.order_id,
    customers.customer_name,
    orders.total_amount
FROM analytics.sales.orders AS orders
JOIN lake.crm.customers AS customers
    ON orders.customer_id = customers.customer_id;
```

Here, `analytics` and `lake` are datastore names, while `sales` and `crm` are
schemas within those datastores. Pivot reads each table through its
datastore and executes the join in the same query engine.

### Metastore

The metastore is a collective of configurations and secrets that declare the metadata a pivot instance needs for it to run.

These include:
- Datastores - their names, implementations, locations, and settings, including which datastore is the default for unqualified table names.
- Secrets - credentials for accessing object storage, scoped to the locations they apply to. Multiple datastores can use the same secret.
- Users - which users are authored to access pivot, and how do they authenticate.

Instances with different metastores can share a database. In this example,
the shell and server both open `analytics`, a managed Delta Lake database.
The server also connects to an Iceberg REST catalog called `lake`.

<figure class="arch-figure">
<svg viewBox="0 0 920 496" role="img" aria-labelledby="deployments-title deployments-desc">
<title id="deployments-title">Two Pivot instances with different metastores share one datastore</title>
<desc id="deployments-desc">A shell and a server share a managed database called analytics. This example uses Delta Lake. The server also reads and writes tables through the lake Iceberg REST catalog and serves SQL clients over the PostgreSQL wire protocol.</desc>
<defs>
<marker id="deployments-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" class="arch-arrowhead" />
</marker>
</defs>
<rect x="40" y="16" width="840" height="156" rx="3" class="arch-panel" />
<text x="64" y="46" class="arch-title">Object storage</text>
<text x="856" y="46" text-anchor="end" class="arch-muted">S3 · GCS</text>
<text x="64" y="66" class="arch-muted">datastores</text>
<rect x="64" y="80" width="392" height="76" rx="3" class="arch-inner" />
<rect x="65" y="81" width="390" height="24" class="arch-strip" />
<line x1="65" y1="105" x2="455" y2="105" class="arch-rule" />
<text x="76" y="98" class="arch-label">analytics</text>
<text x="444" y="98" text-anchor="end" class="arch-tiny">Managed · Delta Lake example</text>
<text x="76" y="124" class="arch-tiny">s3://company-data/pivot/</text>
<text x="76" y="142" class="arch-tiny">Pivot manifest + Delta log + Parquet</text>
<rect x="480" y="80" width="376" height="76" rx="3" class="arch-inner" />
<rect x="481" y="81" width="374" height="24" class="arch-strip" />
<line x1="481" y1="105" x2="855" y2="105" class="arch-rule" />
<text x="492" y="98" class="arch-label">lake</text>
<text x="844" y="98" text-anchor="end" class="arch-tiny">Iceberg REST catalog</text>
<text x="492" y="124" class="arch-tiny">s3://lakehouse/warehouse/</text>
<text x="492" y="142" class="arch-tiny">metadata + manifests + parquet</text>
<line x1="182" y1="258" x2="182" y2="158" class="arch-line" marker-end="url(#deployments-arrow)" />
<text x="196" y="210" class="arch-muted">read + write</text>
<path d="M524,258 V222 M380,222 H668" class="arch-line" />
<path d="M380,222 V160" class="arch-line" marker-end="url(#deployments-arrow)" />
<text x="394" y="210" class="arch-muted">read + write</text>
<path d="M668,222 V160" class="arch-line" marker-end="url(#deployments-arrow)" />
<text x="682" y="210" class="arch-muted">read + write</text>
<rect x="40" y="260" width="310" height="92" rx="3" class="arch-panel" />
<text x="64" y="290" class="arch-title">Pivot shell</text>
<rect x="226" y="271" width="100" height="26" rx="2" class="arch-inner" />
<rect x="235" y="277" width="14" height="14" rx="1" class="arch-cell" />
<text x="255" y="289" class="arch-tiny">metastore</text>
<rect x="64" y="306" width="266" height="26" rx="2" class="arch-inner" />
<text x="76" y="323" class="arch-prompt">$</text>
<text x="88" y="323" class="arch-cmd">pivot open s3://company-data/pivot/</text>
<rect x="380" y="260" width="500" height="92" rx="3" class="arch-panel" />
<text x="404" y="290" class="arch-title">Pivot server</text>
<rect x="756" y="271" width="100" height="26" rx="2" class="arch-inner" />
<rect x="765" y="277" width="14" height="14" rx="1" class="arch-cell" />
<text x="785" y="289" class="arch-tiny">metastore</text>
<rect x="404" y="306" width="452" height="26" rx="2" class="arch-inner" />
<text x="416" y="323" class="arch-prompt">$</text>
<text x="428" y="323" class="arch-cmd">pivot server --config pivot.yaml</text>
<line x1="524" y1="408" x2="524" y2="354" class="arch-line" marker-end="url(#deployments-arrow)" />
<text x="538" y="384" class="arch-muted">Postgres wire</text>
<rect x="380" y="408" width="500" height="72" rx="3" class="arch-panel" />
<text x="404" y="432" class="arch-title">SQL clients</text>
<text x="856" y="432" text-anchor="end" class="arch-muted">backend · psql · BI tools</text>
<rect x="404" y="442" width="452" height="26" rx="2" class="arch-inner" />
<text x="416" y="459" class="arch-prompt">$</text>
<text x="428" y="459" class="arch-cmd">psql -h pivot.internal -U analyst</text>
</svg>
</figure>

#### Sharing a metastore across deployments

> **Upcoming:** PostgreSQL-backed metastores are under development and are not
> available in the current release. The configuration may change before the
> feature is merged.

A PostgreSQL-backed metastore allows running multiple Pivot instances that share a single source of truth for datastore definitions, users, and other configuration.

Keeping this metadata in a simple to setup PostgreSQL endpoint makes a Pivot cluster easy to deploy, manage, and coordinate compared to requiring a dedicated coordination service such as ZooKeeper.

<figure class="arch-figure">
<svg viewBox="0 0 920 552" role="img" aria-labelledby="cluster-title cluster-desc">
<title id="cluster-title">A Pivot cluster behind a load balancer, sharing one metastore and one datastore</title>
<desc id="cluster-desc">The datastore in object storage sits above the cluster and is what every instance reads and writes. A PostgreSQL metastore sits beside the cluster and supplies configuration and identity to every instance. The cluster holds N Pivot server instances. A load balancer routes each connection to one instance, and SQL clients connect to the load balancer over the Postgres wire.</desc>
<defs>
<marker id="cluster-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" class="arch-arrowhead" />
</marker>
</defs>
<rect x="392" y="16" width="488" height="64" rx="3" class="arch-panel" />
<text x="416" y="43" class="arch-title">Datastore</text>
<text x="416" y="65" class="arch-muted">s3://company-data/pivot/</text>
<text x="856" y="54" text-anchor="end" class="arch-muted">data plane</text>
<line x1="636" y1="80" x2="636" y2="148" class="arch-line" marker-start="url(#cluster-arrow)" marker-end="url(#cluster-arrow)" />
<text x="650" y="118" class="arch-muted">read / write</text>
<rect x="40" y="148" width="256" height="172" rx="3" class="arch-panel" />
<text x="64" y="178" class="arch-title">Metastore</text>
<text x="64" y="198" class="arch-muted">PostgreSQL · control plane</text>
<rect x="64" y="210" width="208" height="26" rx="2" class="arch-inner" />
<text x="76" y="227" class="arch-tiny">datastores</text>
<text x="260" y="227" text-anchor="end" class="arch-tiny">locations</text>
<rect x="64" y="242" width="208" height="26" rx="2" class="arch-inner" />
<text x="76" y="259" class="arch-tiny">users</text>
<text x="260" y="259" text-anchor="end" class="arch-tiny">scram-sha-256</text>
<rect x="64" y="274" width="208" height="26" rx="2" class="arch-inner" />
<text x="76" y="291" class="arch-tiny">credentials</text>
<text x="260" y="291" text-anchor="end" class="arch-tiny">storage keys</text>
<line x1="298" y1="224" x2="390" y2="224" stroke-dasharray="4 5" class="arch-line" marker-start="url(#cluster-arrow)" marker-end="url(#cluster-arrow)" />
<text x="343" y="194" text-anchor="middle" class="arch-muted">config +</text>
<text x="343" y="210" text-anchor="middle" class="arch-muted">identity</text>
<rect x="392" y="148" width="488" height="172" rx="3" class="arch-panel" />
<text x="416" y="178" class="arch-title">Pivot cluster</text>
<rect x="416" y="196" width="196" height="56" rx="2" class="arch-inner" />
<text x="432" y="230" class="arch-title">Instance 1</text>
<text x="596" y="230" text-anchor="end" class="arch-muted">server</text>
<text x="636" y="232" text-anchor="middle" class="arch-label">…</text>
<rect x="660" y="196" width="196" height="56" rx="2" class="arch-inner" />
<text x="676" y="230" class="arch-title">Instance N</text>
<text x="840" y="230" text-anchor="end" class="arch-muted">server</text>
<path d="M636,356 V288 M514,288 H758" class="arch-line" />
<path d="M514,288 V255" class="arch-line" marker-end="url(#cluster-arrow)" />
<path d="M758,288 V255" class="arch-line" marker-end="url(#cluster-arrow)" />
<text x="650" y="342" class="arch-muted">any instance</text>
<rect x="392" y="356" width="488" height="64" rx="3" class="arch-panel" />
<text x="416" y="383" class="arch-title">Load balancer</text>
<text x="416" y="405" class="arch-muted">one address for the whole cluster</text>
<text x="856" y="394" text-anchor="end" class="arch-muted">pivot.internal:5432</text>
<path d="M636,472 V422" class="arch-line" marker-end="url(#cluster-arrow)" />
<text x="650" y="452" class="arch-muted">Postgres wire</text>
<rect x="496" y="472" width="280" height="64" rx="3" class="arch-panel" />
<text x="636" y="499" text-anchor="middle" class="arch-title">SQL clients</text>
<text x="636" y="521" text-anchor="middle" class="arch-muted">backend · psql · BI tools</text>
</svg>
</figure>

Any user or datastore created on one instance is immediately visible to all other instances. Scaling rules and other cluster-wide configuration can be coordinated from a single central location.

## Deployment Architecture

Pivot can run as a standalone SQL shell on top of a [datastore](#datastore) or as a server accepting client connections. Both modes use the same Catalog, Planner, and Dispatch pool, running together in a single process. Cluster deployments with a shared 
PostgreSQL metastore are planned to be released soon.

### Standalone

`pivot open` starts an interactive SQL shell with its own query engine. It
opens one datastore, local or in object storage, and uses an ephemeral
metastore for the session. Queries execute on the machine running the shell,
even when the data is stored remotely, and tables remain in the datastore
after the shell exits.

```sh
pivot open s3://my-bucket/pivot-data
```

A local datastore can be opened by only one process at a time, so use a
remote datastore when several instances need the same data. See the
[CLI reference](/docs/reference/cli/) for options, credentials, and shell
commands.

### Server

`pivot server` runs a persistent SQL endpoint that accepts connections from
applications, BI tools, and PostgreSQL clients. Each connection submits its
queries to the server's query engine; concurrent connections share that
instance's compute resources. A server can expose multiple datastores and
execute queries across them.

```sh
pivot server --config pivot.yaml
```

The server runs in the foreground; connect from another terminal with any
PostgreSQL client. The [configuration file](/docs/reference/configuration/) sets the instance's
resources, its endpoint, the datastores it serves, and its users.

Separate servers can share the same remote datastores, each with its own
configuration, and see each other's commits through background refresh. Run
compaction and vacuum in only one of them per datastore, as described in
[datastore maintenance](/docs/reference/server/datastores/#maintenance).
