---
title: "Command-line interface"
description: The pivot executable's commands, flags, environment variables, and SQL shell.
---

The `pivot` executable runs an interactive SQL shell, executes scripts,
or serves databases over the PostgreSQL wire protocol.

## Usage

```sh
pivot open [--kind pivotlake] [--table-format <FORMAT>] [OPTIONS] <DIRECTORY | URI>
pivot open --kind iceberg [--warehouse <WAREHOUSE>] [OPTIONS] <CATALOG_URI>
pivot server --config <FILE>
pivot --help
pivot --version
```

| Command | Description |
| --- | --- |
| [`pivot open`](#pivot-open) | Open one datastore in an [interactive SQL shell](#sql-shell) or run a [script](#running-scripts). |
| [`pivot server`](#pivot-server) | Run the server in the foreground, serving every configured datastore to PostgreSQL clients. |

Every command accepts `--help`, which prints its flags.

## `pivot open`

Open a single datastore.

### Flags

| Flag | Description |
| --- | --- |
| `<DATASTORE_LOCATION>` | **Required.** Where the datastore is: a local directory or object-store URI for `--kind pivotlake`, or the REST catalog's `http(s)` base URI for `--kind iceberg`. See [Datastore locations](#datastore-locations). |
| `--kind <KIND>` | The datastore implementation, `pivotlake` (also accepted as `pivot`) or `iceberg`.<br />**Default:** `pivotlake` |
| `--table-format <FORMAT>` | Format for a new `pivotlake` database. Defaults to `iceberg`. Use `delta` or `deltalake` for Delta Lake. Invalid with `--kind iceberg`. |
| `-c, --command <COMMAND>` | Run SQL or a backslash command. Repeatable. |
| `-f, --file <FILE>` | Read SQL and backslash commands from a file, or use `-f -` for standard input. Repeatable. |
| `--network-bandwidth <RATE>` | Limit remote reads, for example `12.5gbit` or `750mbit`. Uses the detected instance baseline when available, otherwise 5 Gbit/s. |
| `--warehouse <WAREHOUSE>` | The warehouse to serve, for an Iceberg catalog that serves several. Only valid with `--kind iceberg`. |
| `--memory <SIZE>` | The buffer-pool budget, as a size such as `8g` or a share of memory such as `50%`. See [Memory budget](#memory-budget).<br />**Default:** `80%` |
| `--workers <COUNT>` | The number of worker threads that execute queries. Must be at least 1.<br />**Default:** the number of available cores |
| `--spill-directory <DIRECTORY>` | Directory where a `GROUP BY` that needs more memory than the buffer pool has writes rows out to disk. It behaves as the server's [`spill_directory`](/docs/reference/configuration/#instance-settings) key does: it has to be on a filesystem that supports direct I/O, and only one running shell or server can use a directory at a time.<br />**Default:** not set, so nothing is spilled and such a query fails |

### Datastore locations

| Location | Kind | Example |
| --- | --- | --- |
| Local directory | `pivotlake` | `./pivot-data`, `/var/lib/pivot` |
| Local file URI | `pivotlake` | `file:///var/lib/pivot` |
| Amazon S3 or S3-compatible storage | `pivotlake` | `s3://bucket/prefix` (also `s3a://`) |
| Google Cloud Storage | `pivotlake` | `gs://bucket/prefix` |
| Iceberg REST catalog | `iceberg` | `https://catalog.example.com/api` |

A local directory is created if it does not exist. Object-store credentials
come from the [environment](#object-store-credentials).

See [datastore capabilities](/docs/reference/server/datastores/#datastores).

:::caution[One process per local datastore]
A local datastore can be open in only one process at a time. The process
that opens it holds a lock file, `.pivot.lock`, in the directory. Opening it
from a second shell, or from a shell while a `pivot server` serves it, fails
with an error that names the owning process ID.
:::

### Refresh and maintenance

The shell reloads its tables every 30 seconds, so data that another process
commits to a shared datastore, or a table added to an Iceberg catalog,
becomes visible without restarting the shell.

The shell runs no background compaction or vacuum. Run
[`COMPACT`](/docs/reference/statements/compact/) or
[`VACUUM`](/docs/reference/statements/vacuum/) manually on a managed
database.

### Running scripts

`-c` and `-f` run in argument order in one session. Each input can contain
SQL and [shell commands](#shell-commands). Separate SQL statements with
semicolons. The last statement of each input can omit its final semicolon.

Read a SQL script from standard input with `-f -`.

```sh
pivot open ./example -f - < script.sql
```

Run a single command with `-c`.

```sh
pivot open ./example -c 'SELECT 1'
```

Pivot stops at the first error and returns a nonzero [exit status](#exit-status).
Earlier successful writes
[stay committed](/docs/reference/statements/transactions/).

### Examples

Open a local datastore, creating it if needed:

```sh
pivot open ./pivot-data
```

Open a datastore in S3, with access keys:

```sh
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_REGION=us-east-1
pivot open s3://example-bucket/pivot/
```

Open a datastore on an S3-compatible server such as MinIO:

```sh
export AWS_ENDPOINT_URL=http://localhost:9000
pivot open s3://example-bucket/pivot/
```

Open a datastore in Google Cloud Storage, with the credentials from
`gcloud auth application-default login`:

```sh
pivot open gs://example-bucket/pivot/
```

Open the tables of an Iceberg REST catalog, authenticating with a bearer
token:

```sh
export PIVOT_ICEBERG_TOKEN=...
pivot open --kind iceberg https://catalog.example.com/api \
  --warehouse s3://lake/warehouse
```

Open the tables of an Amazon S3 Tables table bucket, as the AWS identity of
the environment:

```sh
pivot open --kind iceberg https://s3tables.us-east-1.amazonaws.com/iceberg \
  --warehouse arn:aws:s3tables:us-east-1:111122223333:bucket/example-table-bucket
```

Limit the shell to 2 GiB of buffer pool and 4 worker threads:

```sh
pivot open --memory 2g --workers 4 ./pivot-data
```

## `pivot server`

Runs the Pivot server in the foreground until it receives `SIGINT`
(Ctrl-C) or `SIGTERM`, then shuts down.

### Flags

| Flag | Description |
| --- | --- |
| `--config <FILE>` | **Required.** The YAML file that configures the server. See [Configuration file](/docs/reference/configuration/). |

Everything else, including the memory and worker budgets, the listen
address, the datastores, and users, is set in the configuration file. The
server reads the file once, at startup.

The server writes its log to stdout, where `journald` and `docker logs`
collect it. The log's format and level are set in the configuration file.

### Examples

Run a server in the foreground:

```sh
pivot server --config pivot.yaml
```

Then connect with any PostgreSQL client:

```sh
psql -h 127.0.0.1 -p 5432 -U pivot
```

## SQL shell

`pivot open` starts an interactive shell. It requires a terminal.

```text
$ pivot open ./pivot-data
pivot shell (<version>)
Type "\help" for help.
pivot=> CREATE TABLE events (id BIGINT, name TEXT);
CREATE TABLE
pivot=> SELECT count(*)
pivot-> FROM events;
```

### Entering statements

Statements end with `;` and may span several lines. The prompt is
`pivot=>` at the start of a statement and `pivot->` while one is
incomplete. Several statements on one line run in order.

Query results are printed as a table. When a statement fails, the shell
prints `ERROR:` and the message, and skips any statements that followed it
in the same input.

### Shell commands

Shell commands start with a backslash and take no `;`.

| Command | Description |
| --- | --- |
| `\q` | Quit the shell. |
| `\h`, `\help` | Show the list of shell commands. |
| `\timing` | Toggle printing the elapsed time after each statement. |
| `\timing on \| off` | Turn statement timing on or off. `true`/`false` and `1`/`0` are also accepted. |
| `\copy table [(columns)] FROM 'file' [WITH (FORMAT text \| arrow, DELIMITER 'c', NULL 'string')]` | Load a local text (psql `COPY`) or Arrow IPC file into a table. See [Loading a file](#loading-a-file). |

### Loading a file

`\copy` loads a file from the machine running the shell into a table. It
takes the same table, column list, and options as
[`COPY ... FROM STDIN`](/docs/reference/statements/copy/), with a file name in
place of `STDIN`:

```text
pivot=> \copy events (id, region) FROM 'events.tsv'
COPY 1000
pivot=> \copy events (id, region) FROM 'events.csv' WITH (DELIMITER ',', NULL '')
COPY 1000
pivot=> \copy events (id, region) FROM 'events.arrow' WITH (FORMAT arrow)
COPY 1000
```

| Option | Default | Description |
| --- | --- | --- |
| `FORMAT text \| arrow` | `text` | The file's format: PostgreSQL text rows or an Arrow IPC stream. |
| `DELIMITER 'c'` | tab | Text only: the single one-byte character between fields. |
| `NULL 'string'` | `\N` | Text only: the spelling of a NULL field. |

The file name can be bare or
single-quoted; quote it if it contains spaces. The shell prints the number of
rows loaded. The load is all-or-nothing: if the file is incomplete or you
press Ctrl-C, no rows are added.

### Execution stats

To print each statement's execution stats, set `pivot_stats`. See
[`SET` and `RESET`](/docs/reference/statements/set-reset/).

```sql
SET pivot_stats = true;
```

### Keyboard shortcuts

| Key | Description |
| --- | --- |
| Ctrl-C | While typing, discard the current statement. While a statement runs, cancel it. |
| Ctrl-D | Quit the shell. |
| Up, Down | Recall statements entered earlier in the session. |

### Exiting the shell

Any of these quit the shell:

```text
\q
quit;
Ctrl-D
```

## Memory budget

Both commands allocate a fixed buffer pool at startup. `pivot open` takes
its budget from `--memory`, and `pivot server` from the `memory` key of its
configuration file. The value takes one of two forms:

| Form | Example | Meaning |
| --- | --- | --- |
| Size | `512m`, `32g`, `1t` | Exactly this many bytes. The suffixes `k`, `m`, `g`, and `t`, each optionally followed by `b`, are base-1024 and case-insensitive. A number without a suffix is bytes. Fractions such as `1.5g` are rejected. |
| Percentage | `50%` | This share of the machine's physical memory, minus 4 GiB reserved for memory used outside the pool. From `1%` to `100%`. |

The default is `80%`.

The pool is divided into 2 MiB slots, so the budget must be at least 2 MiB.
Every slot is allocated as the process starts, so Pivot refuses to start when
the budget exceeds the memory currently available, rather than being killed
by the operating system partway through startup.

:::note
On a machine with little memory, the 4 GiB reserve can leave nothing for the
pool, which is an error. Pass an absolute size instead, such as
`--memory 1g`.
:::

## Environment variables

### Object-store credentials

`pivot open` reads these variables when opening a datastore in a bucket.

| Variable | Description |
| --- | --- |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | S3 credentials. Set both, or neither to use the next source of AWS credentials. |
| `AWS_SESSION_TOKEN` | A session token for temporary S3 credentials. Only used together with the keys above. |
| `AWS_REGION`, `AWS_DEFAULT_REGION` | The bucket's region. When neither is set, the region is discovered from the bucket. |
| `AWS_ENDPOINT_URL` | An S3-compatible endpoint, such as MinIO. Requests use path-style addressing. |
| `GOOGLE_APPLICATION_CREDENTIALS` | A GCS service-account key file. |

S3 uses the first of these that is configured: the variables above, a web
identity token, a container's credentials endpoint, and the IAM role of the
EC2 instance.
Temporary credentials are refreshed before they expire. When no source
provides credentials, requests are sent unsigned, which is enough for a public
bucket. See
[AWS credentials of the server](/docs/reference/server/datastores/#aws-credentials-of-the-server)
for each source and the variables that configure it.

GCS follows Application Default Credentials: it tries
`GOOGLE_APPLICATION_CREDENTIALS`, then the `gcloud` login file, then the
instance metadata server.

### Iceberg catalog credentials

`pivot open --kind iceberg` authenticates to the catalog with these
variables, or without authentication when none is set.

| Variable | Description |
| --- | --- |
| `PIVOT_ICEBERG_TOKEN` | A bearer token. |
| `PIVOT_ICEBERG_CREDENTIAL` | An OAuth2 client credential, written `client_id:client_secret`. |
| `PIVOT_ICEBERG_OAUTH2_SERVER_URI` | The OAuth2 token endpoint. Only valid with `PIVOT_ICEBERG_CREDENTIAL`. |
| `PIVOT_ICEBERG_OAUTH2_SCOPE` | The OAuth2 scope to request. Only valid with `PIVOT_ICEBERG_CREDENTIAL`. |

Set at most one of `PIVOT_ICEBERG_TOKEN` and `PIVOT_ICEBERG_CREDENTIAL`. A
variable that is set but empty is an error.

A catalog served by Amazon S3 Tables (`s3tables.<region>.amazonaws.com`) or
AWS Glue (`glue.<region>.amazonaws.com`) needs neither: when none of these
variables is set, its requests are signed with the
[S3 credentials](#object-store-credentials) of the environment, and the shell
does not open when there are none, or when its URI is not `https://`.

## Exit status

| Status | Meaning |
| --- | --- |
| `0` | Scripts succeeded, the user quit, or the server shut down normally. Errors at an interactive prompt do not change a normal exit. |
| `1` | Input, I/O, configuration or server error. Examples include an unreadable script, a prompt without a terminal, or combining `--kind iceberg` with `--table-format`. |
| `2` | Argument parsing failed (for example, an unknown flag), or `pivot open` failed to open the datastore. |
| `3` | SQL or backslash command failed in scripted input. |

## Known limitations

- A plain `COPY ... FROM STDIN` is refused in the shell. Use
  [`\copy`](#loading-a-file) to load a local file instead.
- The shell serves exactly one datastore. To query several datastores
  together, configure them in a `pivot server`.

## See also

- [Configuration file](/docs/reference/configuration/)
- [Datastores](/docs/reference/server/datastores/)
- [Authentication](/docs/reference/server/authentication/)
- [`SET` and `RESET`](/docs/reference/statements/set-reset/)
