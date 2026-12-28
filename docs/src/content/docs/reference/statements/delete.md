---
title: "DELETE"
description: Delete some or all rows from a table.
sidebar:
  order: 4
---

`DELETE` removes rows from a table and reports how many it deleted.

## Example

Create a table partitioned by day. Run the `DELETE` on a schedule to
remove events from before midnight UTC 30 days ago.

```sql
CREATE TABLE events (id BIGINT, ts TIMESTAMP) PARTITIONED BY (day(ts));

DELETE FROM events WHERE ts < CURRENT_DATE - INTERVAL '30 days';
```

:::note[Current limitation]
`DELETE` is limited to whole data files in Iceberg tables. For each file,
Pivot must be able to tell from metadata alone that either every row matches
or no rows match. Otherwise, it rejects the entire statement and deletes
nothing. [Row-level deletes are planned](/docs/database/roadmap/).
:::

## Syntax

```sql
DELETE FROM table_name [WHERE condition];
```

Pivot deletes rows where `condition` is true. Rows where it is false or
`NULL` stay.

Omit `WHERE` to delete every row, even on an unpartitioned table.
`TRUNCATE table_name` does the same.

## Conditions

Conditions on partition columns can select whole files. Combine comparisons
with `AND`, `OR`, or `NOT`.

| `PARTITIONED BY` expression | Conditions |
| --- | --- |
| `column` | Comparisons with constants, short `IN` lists, `BETWEEN`, or null checks |
| `year(ts)`, `month(ts)`, `day(ts)`, `hour(ts)` | Ranges aligned with period boundaries, or null checks |
| `bucket(n, column)` | Null checks |
| `truncate(w, column)` | Null checks, ranges, or matching prefixes, such as `name LIKE 'a%'` with `truncate(1, name)` |

With `day(ts)`, either of these conditions selects all events on January 1, 2026.

- `ts >= '2026-01-01' AND ts < '2026-01-02'`
- `CAST(ts AS DATE) = '2026-01-01'`

The example above uses `CURRENT_DATE` (midnight UTC) to keep the cutoff
at the start of a day. `date_trunc('day', now())` works too. Pivot usually
rejects `ts < now() - INTERVAL '30 days'` because the cutoff falls partway
through a day. For monthly partitions, use `date_trunc('month', CURRENT_DATE)`.

## How Pivot checks files

Pivot checks each file's partition values and the minimum, maximum, and
`NULL` count of each column in that file. It never reads or rewrites data
files, so deleting a large partition takes about as long as deleting a
small one.

Whether you can filter on other columns or part of a partition depends
on which rows share a file. For example, Pivot rejects
`ts < '2026-01-01 12:00:00'` if a file contains rows from both before
and after noon.

A `DELETE` that works today can fail as new files arrive or
[compaction](/docs/reference/statements/compact/) merges files.
When you repartition a table, older files keep their original partitioning.
They can prevent a delete that covers whole partitions under the new
partitioning.

## Concurrency and storage

`DELETE` selects rows when it commits. It includes matching rows added by
other statements before the commit. Rows added later stay.

[Vacuum](/docs/reference/server/datastores/#vacuum) removes deleted files
from storage after the retention window. For tables in an Iceberg REST
catalog, the catalog controls when snapshots expire.

## Limitations

`DELETE` is not supported on Iceberg format version 1 tables, tables with
delete files or deletion vectors, or Delta Lake tables.

- `FLOAT` and `DOUBLE` columns support only `IS NULL` and `IS NOT NULL`.
- Pivot rejects conditions that compute a value from a column, such as
  `length(region) = 2`. Casts between `DATE`, `TIMESTAMP`, and
  `TIMESTAMPTZ` are allowed.
- Pivot rejects conditions it recognizes as never true, such as `false`
  or a range that ends before it starts.
- `USING`, `RETURNING`, and subqueries are not supported.

## Related

- [CREATE TABLE](/docs/reference/statements/create-table/)
- [DROP TABLE](/docs/reference/statements/drop-table/)
- [Transactions](/docs/reference/statements/transactions/)
