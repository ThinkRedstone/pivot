---
title: "CREATE TABLE"
description: Create a table, configure its layout, or adopt existing Parquet files.
sidebar:
  order: 5
---

`CREATE TABLE` creates an empty table or registers existing Parquet files as a
new table's initial data.

## Example

```sql
CREATE TABLE events (
  id BIGINT,
  region VARCHAR,
  ts TIMESTAMP
);
```

## Syntax

```sql
CREATE TABLE [IF NOT EXISTS] [[datastore.]schema.]table (
  column_name data_type [, ...]
)
[PARTITIONED BY (term [, ...])]
[SORTED BY (column_name [, ...])]
[WITH (option = value [, ...])];
```

## Table name and columns

Use `schema.table` or `datastore.schema.table` to choose an existing schema.
Unqualified names use the default datastore and schema.

Each column has a name and a [data type](/docs/reference/data-types/).
`IF NOT EXISTS` leaves an existing table in place.

## Table options

A managed database accepts one `WITH` option, [`with_pre_existing_parquets`](#adopt-existing-parquet-files).
Iceberg REST catalogs reject `WITH` options.

## Partitioning

`PARTITIONED BY` keeps the rows of each partition in files of their own. A
term is a column, or in an Iceberg table a transform of one:

| Term | Partitions by |
| --- | --- |
| `column` | The column's value |
| `year(ts)`, `month(ts)`, `day(ts)` | The year, month, or day of a date or timestamp |
| `hour(ts)` | The hour of a `TIMESTAMP` or `TIMESTAMPTZ`. A `DATE` has no hour. |
| `bucket(n, column)` | A hash of the value, into `n` buckets |
| `truncate(w, column)` | The value cut to width `w` |

```sql
CREATE TABLE daily_events (id BIGINT, region VARCHAR, ts TIMESTAMP)
PARTITIONED BY (day(ts), region);
```

Use at most one time transform per source column. For whole-file deletes,
choose a partition period that matches your deletion schedule. See
[DELETE](/docs/reference/statements/delete/#conditions).

## Sorting

`SORTED BY` selects sort columns in the declared order. It can be combined with
partitioning:

```sql
CREATE TABLE sorted_events (id BIGINT, region VARCHAR, ts TIMESTAMP)
PARTITIONED BY (region) SORTED BY (ts);
```

Sorting controls the layout of newly written rows. Use `ORDER BY` in a query
when its returned rows need a particular order.

## Adopt existing Parquet files

The `with_pre_existing_parquets` option adopts Parquet files directly under a directory. The declared schema
must match the files. Only plain columns can partition an adopted table.
For managed Iceberg tables, file statistics must show a single value for
each partition column in each file.

```sql
CREATE TABLE imported_events (id BIGINT, region VARCHAR, ts TIMESTAMP)
WITH (with_pre_existing_parquets = 'incoming/events');
```

The option takes a plain storage path, not a URL. A relative path is resolved
within the datastore's storage. Files remain in their original directory;
Pivot records them in the new table without moving or rewriting them during
creation.

## Limitations

Temporary tables, constraints, `DEFAULT` values, generated columns,
`CREATE OR REPLACE TABLE`, and `CREATE TABLE ... AS SELECT` are not supported.
A statement that declares a constraint, such as `NOT NULL` or `PRIMARY KEY`, is
refused.

## Related

- [Data types](/docs/reference/data-types/)
- [INSERT](/docs/reference/statements/insert/)
- [COMPACT](/docs/reference/statements/compact/)
- [Datastore configuration](/docs/reference/server/datastores/)
