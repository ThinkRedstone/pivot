---
title: "Datastores & storage credentials"
description: Configure pivotlake datastores, Iceberg catalogs, storage credentials, and table maintenance.
---

A datastore is a named collection of schemas and tables that a server serves.
A server can serve several datastores at once, and a query can join tables
across them. Datastores are defined in the top-level `datastores` map of the
[configuration file](/docs/reference/configuration/), and the credentials they
are opened with in the `secrets` map.

## Example

```yaml
datastores:
  local:
    kind: pivotlake
    location: /var/lib/pivot/datastores/local
    default: true
  events:
    kind: pivotlake
    location: s3://example-bucket/pivot/events/
  lake:
    kind: iceberg
    uri: https://catalog.example.com/api
    warehouse: s3://example-bucket/warehouse/
    secret: lake-catalog

secrets:
  example-bucket:
    type: s3
    scope: s3://example-bucket/
    region: us-east-1
    access_key_id: replace-me
    secret_access_key: replace-me
  lake-catalog:
    type: iceberg
    credential: client-id:client-secret
```

This server serves three datastores. `local` is the default, so an
unqualified table name refers to it. `events` and the Iceberg tables in `lake`
are read with the `example-bucket` secret, and the Iceberg catalog itself is
authenticated to with `lake-catalog`.

## Datastores

Each key in the `datastores` map names a datastore in SQL. Choose
`kind: pivotlake` (also accepted as `pivot`) to let Pivot manage a local
directory or bucket. Choose `kind: iceberg` to connect to an external
Iceberg REST catalog.

| Datastore | Creation and writes | Maintenance |
| --- | --- | --- |
| Managed Iceberg (`kind: pivotlake`, `table_format: iceberg`) | Default for new databases. Pivot creates Iceberg v3 tables. Supports schema and table DDL, `INSERT`, `COPY`, and [whole-file `DELETE`](/docs/reference/statements/delete/). | Pivot runs compaction and vacuum. |
| Managed Delta Lake (`kind: pivotlake`, `table_format: delta`) | Supports schema and table DDL, `INSERT`, `COPY`, and plain partition columns. No `DELETE` or Iceberg partition transforms. | Pivot runs compaction and vacuum. |
| [Iceberg REST catalog](#iceberg-datastores) (`kind: iceberg`) | Create and drop tables in existing top-level namespaces, append with `INSERT` or `COPY`, and delete whole files from eligible tables. | The catalog owns maintenance. `DROP TABLE` unregisters a table and leaves its files in storage. |

### Default datastore

Exactly one datastore must set `default: true`. It is the current database:
unqualified table names, and statements such as `CREATE TABLE` that name no
datastore, resolve against it. Its name is free, and it need not be called
`default`. The server refuses to start when no datastore, or more than one, is
marked as the default.

### Naming tables

A table's full name is `datastore.schema.table`. An unqualified name refers
to the `main` schema of the default datastore:

```sql
SELECT count(*) FROM clicks;              -- local.main.clicks
SELECT count(*) FROM lake.sales.orders;   -- the orders table in the lake datastore
```

A two-part name such as `sales.orders` can name either a schema in the default
datastore or a datastore's `main` schema. Use the full three-part name when a
datastore and a schema share a name.

### pivotlake datastores

```yaml
datastores:
  events:
    kind: pivotlake
    location: s3://example-bucket/pivot/events/
    table_format: iceberg
    default: true
```

| Key | Default | Description |
| --- | --- | --- |
| `table_format` | `iceberg` for new databases | Choose `iceberg` or `delta` (also `deltalake`). Applies to the whole managed database. |
| `location` | Required | Where the datastore's tables are stored. See the table below. |
| `default` | `false` | Whether this is the [default datastore](#default-datastore). |
| `compact` | `true` | Run background compaction. See [Compaction](#compaction). |
| `compact_bytes` | `1g` | The target size of a compacted file. |
| `compact_merge_bytes` | 5 × `compact_bytes` | Maximum total input size for one small-file merge. |
| `compact_min_files` | `2` | Minimum number of small files in a merge. |
| `compact_parallelism` | `1` | How many groups of merges can run concurrently. Each group commits together. |
| `vacuum` | `true` | Run background vacuum. See [Vacuum](#vacuum). |

Pivot records the database's table format in `_pivot_manifest.json`.
Omit `table_format` to reuse the stored format. Older manifests without a
format field identify Delta Lake databases. Requesting a different format
fails on open and leaves the data unchanged. The shell equivalent is
[`--table-format`](/docs/reference/cli/#flags).

The location's scheme selects the storage backend.

| Location | Backend |
| --- | --- |
| `/var/lib/pivot/datastores/local`, `./data` | Local directory. A relative path is resolved against the server's working directory. |
| `file:///var/lib/pivot/datastores/local` | Local directory. |
| `s3://bucket/prefix/`, `s3a://bucket/prefix/` | Amazon S3 or an S3-compatible service. |
| `gs://bucket/prefix/` | Google Cloud Storage. |

A local directory is created if it does not exist, and only one process at a
time can open it. A location with any other scheme is a startup error.

### Iceberg datastores

```yaml
datastores:
  lake:
    kind: iceberg
    uri: https://catalog.example.com/api
    warehouse: s3://example-bucket/warehouse/
    secret: lake-catalog
```

| Key | Default | Description |
| --- | --- | --- |
| `uri` | Required | The Iceberg REST catalog's base URI. |
| `warehouse` | None | The warehouse to serve, for a catalog that serves several. |
| `secret` | None | The name of an [`iceberg` secret](#iceberg-catalog-secrets) to authenticate to the catalog with. Omit it for a catalog that requires no authentication. |
| `properties` | `{}` | Additional REST client properties, passed to the catalog client as written. |
| `default` | `false` | Whether this is the [default datastore](#default-datastore). |

Each top-level namespace in the Iceberg REST catalog appears as a schema
in the datastore. Create new namespaces directly in the catalog.

`CREATE TABLE` creates an Iceberg v3 table at a location the catalog
assigns. The statement takes no `WITH` options. See
[integer type mappings](/docs/reference/data-types/#integers-in-a-rest-catalog).

Pivot reads table files from the locations the catalog reports. It uses
credentials supplied by the catalog (S3 keys or a GCS access token) when
available, and renews them at every [refresh](#refresh). Otherwise, it
uses the [storage secret](#storage-credentials) whose scope covers the file.

`INSERT` and `COPY` append to a catalog table: the rows are written as Parquet
files under the table's data path, partitioned as the table's partition spec
says (a transform such as `day(ts)` or `bucket(16, id)` is computed per row),
and committed as one append snapshot through the catalog.
[`DELETE`](/docs/reference/statements/delete/) removes whole files and
commits one delete snapshot. `INSERT`, `COPY`, and `DELETE` require format
version 2 or 3. A `NULL` in a required column fails the write.
`DROP TABLE` removes the catalog registration and leaves the data and
metadata files in place.

A table is served whatever types its columns have. Columns of the types
Pivot does not read yet (`list`, `map`, `struct`, `binary`, `fixed`, `uuid`,
`time`, and the nanosecond timestamps) appear in the table's schema, and a
query that reads one fails when it is planned, naming the column; queries
over the table's other columns run as usual. An `INSERT` or `COPY` into a
table with such a column is refused.

Row-level deletes are applied when they are format version 3 deletion vectors
or Parquet position-delete files. A table carrying an equality-delete file, or
a position-delete file in another format, is refused rather than read with the
deleted rows present. A delete file that cannot be read fails the query.

To run [`DELETE`](/docs/reference/statements/delete/#limitations) in Pivot,
the current snapshot must be free of delete files, including deletion vectors
and position-delete files.

If the catalog becomes unreachable, the datastore keeps serving the tables it
last loaded and retries on the next [refresh](#refresh).

#### Amazon S3 Tables and AWS Glue

The Iceberg REST endpoints of Amazon S3 Tables and AWS Glue need no `secret`.
Pivot recognises them by the host of `uri` and signs every catalog request with
AWS Signature Version 4, using the keys of the [S3 secret](#s3-secrets) written
without a `scope`, else the server's own AWS identity:

```yaml
datastores:
  lake:
    kind: iceberg
    uri: https://s3tables.us-east-1.amazonaws.com/iceberg
    warehouse: arn:aws:s3tables:us-east-1:111122223333:bucket/example-table-bucket
```

| Catalog | `uri` | `warehouse` |
| --- | --- | --- |
| Amazon S3 Tables | `https://s3tables.<region>.amazonaws.com/iceberg` | The table bucket's ARN. |
| AWS Glue | `https://glue.<region>.amazonaws.com/iceberg` | `<account-id>:s3tablescatalog/<table-bucket>` for a table bucket, or the account ID. |

AWS Glue vends credentials for the tables Lake Formation grants access to; the
Amazon S3 Tables endpoint vends none, so its tables' files are read with
[storage credentials](#storage-credentials).

## Storage credentials

The `secrets` map holds two kinds of secret, told apart by `type`:

| Type | Authenticates to | Chosen by |
| --- | --- | --- |
| `s3`, `gcs` | A bucket: a pivotlake datastore's files, an Iceberg table's files, or a Parquet file read with `read_parquet`. | The secret's [`scope`](#scopes), matched against the location being read. |
| `iceberg` | An Iceberg REST catalog. | The Iceberg datastore's `secret` key. |

An Iceberg datastore can use both kinds: an `iceberg` secret to talk to the
catalog, and `s3` or `gcs` secrets to read its tables' files when the catalog
does not vend credentials.

### S3 secrets

```yaml
secrets:
  example-bucket:
    type: s3
    scope: s3://example-bucket/
    region: us-east-1
    access_key_id: replace-me
    secret_access_key: replace-me
```

| Key | Default | Description |
| --- | --- | --- |
| `type` | Required | `s3`. |
| `access_key_id` | None | The access key ID. Set it together with `secret_access_key`. |
| `secret_access_key` | None | The secret access key. |
| `anonymous` | `false` | Send requests unsigned, for a public bucket. Cannot be combined with keys. |
| `scope` | Every `s3://` location | The `s3://bucket/prefix` the secret covers. See [Scopes](#scopes). |
| `region` | Discovered from the bucket | The bucket's region. |
| `endpoint` | AWS S3 | An S3-compatible endpoint, such as `http://minio:9000`. Requests to it use path-style addressing. |

An S3 secret authenticates its locations in one of three ways:

- **With its own keys.** Set `access_key_id` and `secret_access_key`.
- **As the server's own AWS identity.** Leave the keys out. The server signs
  requests with the [AWS credentials it finds](#aws-credentials-of-the-server),
  such as the IAM role of the EC2 instance it runs on.
- **Anonymously.** Set `anonymous: true` to send requests unsigned. Use it for
  a public bucket that the server's own identity is not allowed to read.

```yaml
secrets:
  open-data:
    type: s3
    scope: s3://public-datasets/     # read without signing
    anonymous: true
```

### GCS secrets

```yaml
secrets:
  analytics-gcs:
    type: gcs
    scope: gs://example-bucket/
    credentials_file: /etc/pivot/gcs-key.json
```

| Key | Default | Description |
| --- | --- | --- |
| `type` | Required | `gcs`. |
| `credentials_file` | Required | A Google service-account or authorized-user JSON key file. |
| `scope` | Every `gs://` location | The `gs://bucket/prefix` the secret covers. See [Scopes](#scopes). |

### Scopes

A secret's `scope` is a URI prefix. A location is opened with the secret whose
scope is the longest prefix of it, so a more specific secret overrides a
broader one:

```yaml
secrets:
  analytics:
    type: s3
    scope: s3://analytics/            # everything in the bucket...
    access_key_id: replace-me
    secret_access_key: replace-me
  analytics-archive:
    type: s3
    scope: s3://analytics/archive/    # ...except under archive/
    access_key_id: replace-me
    secret_access_key: replace-me
```

Scopes match whole path segments: `s3://analytics/arch` does not cover
`s3://analytics/archive/`. Trailing and doubled slashes make no difference.
A secret without a `scope` covers every location of its type.

Two secrets may not have the same scope, and a scope must use its secret's
scheme: an `s3` secret scoped to `gs://example-bucket/` is a startup error.

### Locations without a secret

When no secret covers a location, the server opens it as its own identity:

- **S3** locations use the [AWS credentials of the server](#aws-credentials-of-the-server).
- **GCS** locations use Application Default Credentials: the key file named by
  `GOOGLE_APPLICATION_CREDENTIALS`, then the credentials written by
  `gcloud auth application-default login`, then the identity of the Google
  Cloud instance the server runs on.

### AWS credentials of the server

For an S3 location that no secret covers, or whose secret has no keys, the
server uses the first of these that its environment configures:

| Order | Source | Configured by |
| --- | --- | --- |
| 1 | Environment variables | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` for temporary keys. |
| 2 | Web identity token, such as an EKS service account's IAM role | `AWS_WEB_IDENTITY_TOKEN_FILE` and `AWS_ROLE_ARN`. |
| 3 | Container credentials: an ECS task role, or EKS Pod Identity | `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`, or `AWS_CONTAINER_CREDENTIALS_FULL_URI` with `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE`. |
| 4 | EC2 instance role | The instance metadata service (IMDSv2), when none of the above is configured. `AWS_EC2_METADATA_DISABLED=true` skips it. |

Temporary credentials are refreshed automatically in the background before
they expire, so a long-running server keeps working.

If no source is configured and the instance metadata service provides no
credentials, requests are sent unsigned. This is enough to read a public
bucket. A private bucket answers such a request with a 403 error, and the
error message says that no credentials were found.

Profiles in `~/.aws/credentials` and `~/.aws/config` are not read.

:::note[Instance roles inside a container]
A server in a container on EC2 can reach the instance metadata service only
if the instance's metadata hop limit is at least 2, or the container uses the
host's network.
:::

:::caution[Public buckets and the server's identity]
Once the server has an AWS identity, it signs every request to a location
that no secret covers, including requests to public buckets. AWS denies a
signed request when that identity has no permission to read the bucket, even
if the bucket is public. Add a secret with `anonymous: true` for such a
bucket.
:::

### Iceberg catalog secrets

An `iceberg` secret authenticates to an Iceberg REST catalog. It has no
scope: the Iceberg datastore names it with its `secret` key.

```yaml
secrets:
  lake-catalog:
    type: iceberg
    credential: client-id:client-secret
```

| Key | Default | Description |
| --- | --- | --- |
| `type` | Required | `iceberg`. |
| `token` | None | A bearer token sent with every catalog request. |
| `credential` | None | An OAuth2 client credential, written `client_id:client_secret`, exchanged for a token. |
| `oauth2_server_uri` | The catalog's token endpoint | The OAuth2 token endpoint, when it is not the catalog's own. |
| `oauth2_scope` | None | The OAuth2 scope to request with `credential`. |

Set exactly one of `token` and `credential`.

:::caution[Protect files that hold secrets]
S3 keys, Iceberg tokens, and Iceberg credentials are
written in the file itself. Make the configuration file and the metastore file readable only by
the user the server runs as.
:::

## Maintenance

A server keeps each pivotlake datastore up to date and tidy with three background
tasks. Iceberg datastores are only refreshed; their tables are maintained by
the catalog.

| Task | Runs | Setting |
| --- | --- | --- |
| [Refresh](#refresh) | Every 30 seconds | `datastore_refresh_interval` in the [configuration file](/docs/reference/configuration/#instance-settings) |
| [Compaction](#compaction) | 30 seconds after the previous round finishes | `compact` and the `compact_*` keys, per datastore |
| [Vacuum](#vacuum) | Every hour | `vacuum`, per datastore |

### Refresh

Every refresh interval, each datastore reloads the tables it holds and the
files each table has committed. Commits made by this server are visible
immediately. Commits made by another process to a shared datastore, or tables
added to an Iceberg catalog, become visible at the next refresh. A refresh of
an Iceberg catalog also renews the storage credentials the catalog vends, so
the interval must stay shorter than their lifetime.

### Compaction

Compaction merges small Parquet files into larger ones and re-sorts files
with overlapping sort-key ranges within each partition. This reduces the
number of files a query needs to open and helps it skip files that contain
no matching rows.

Pivot considers files smaller than half of `compact_bytes` to be small
(under 512 MiB by default). Routine compaction merges neighboring small
files of similar size within the same partition. Each merge requires at
least `compact_min_files` files and cannot exceed `compact_merge_bytes`
of input.

The next compaction round starts 30 seconds after the previous one
finishes. Changes made by other processes become visible after the next
[refresh](#refresh).

To compact a table manually, use [`COMPACT`](/docs/reference/statements/compact/).
In `pivot open` or when `compact: false`, manual compaction uses the
default settings.

### Vacuum

Vacuum removes files and metadata that are no longer needed once their
retention period has elapsed.

The server runs vacuum every hour by default. You can also run
[`VACUUM`](/docs/reference/statements/vacuum/) manually from the shell
or server, even when `vacuum: false`.

| Storage | What vacuum removes | Default retention |
| --- | --- | --- |
| Iceberg | Expired snapshots, their unreferenced data files, and old metadata | 4 hours |
| Delta Lake | Unreferenced and orphaned data files | 4 hours |
| Delta Lake | Log files superseded by a checkpoint | 24 hours |
| Dropped tables | Files in the table's directory | The table's retention period |

Adopted files outside a dropped table's directory are preserved.

#### Iceberg snapshot retention

Iceberg's `history.expire.max-snapshot-age-ms` property controls snapshot
retention. A snapshot becomes eligible for removal once the next snapshot
is older than the retention period. The current snapshot is always preserved.

- Set `gc.enabled=false` to disable snapshot expiration.
- Pivot reports an error and leaves the table untouched if its snapshot
  history is non-linear, including when it has additional branches or tags.
- Files that were never referenced by the table's metadata are left untouched.

Keep the retention period long enough for running queries to finish
reading older table versions.

For Iceberg REST catalogs (`kind: iceberg`), the catalog handles cleanup.

### Sharing a datastore between processes

Several servers, or a server and `pivot open` shells, can serve the same
datastore in a bucket. Each sees the others' commits at its next refresh.

:::caution[Run maintenance in one process per datastore]
Compaction and vacuum rewrite and delete files, so only one process should run
them for a given datastore. Set `compact: false` and `vacuum: false` on the
datastore in every other server. `pivot open` runs neither task in the
background. Coordinate manual `COMPACT` and `VACUUM` commands too.
:::

A local directory cannot be shared: only one process can open it at a time.

## Configuration file and metastore file

Datastores and secrets can be defined in the configuration file, in the
[metastore file](/docs/reference/configuration/#metastore), or in both. The
server serves the entries of both files together. The same name defined in
both files is a startup error, and so is a scope claimed by two secrets across
the files.

## Related

- [Configuration file](/docs/reference/configuration/)
- [System tables](/docs/reference/system-tables/): inspect datastores, tables, and files.
- [`COMPACT`](/docs/reference/statements/compact/)
- [Command-line interface](/docs/reference/cli/): open a single datastore in a shell.
- [`VACUUM`](/docs/reference/statements/vacuum/)
