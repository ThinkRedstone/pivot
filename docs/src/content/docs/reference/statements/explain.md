---
title: "EXPLAIN"
description: Inspect a query's physical plan, without running the query or with what each step did when it ran.
sidebar:
  order: 10
---

`EXPLAIN` shows the physical plan for a query without running the query.
`EXPLAIN ANALYZE` runs the query and shows the plan with what each node of it
did.

## Example

```sql
EXPLAIN
SELECT name, total_rows
FROM system.tables
WHERE total_rows > 1000
ORDER BY total_rows DESC
LIMIT 10;
```

## Syntax

```sql
EXPLAIN query;
EXPLAIN ANALYZE query;
```

## Usage

Pass a query after `EXPLAIN` to inspect how Pivot plans to scan, filter, join,
or aggregate its inputs. The referenced tables must be available to the
planner.

## EXPLAIN ANALYZE

:::caution[EXPLAIN ANALYZE commits writes]
Successful writes and schema changes persist even after `ROLLBACK`.
Use plain `EXPLAIN` to inspect a write without applying it.
:::

`EXPLAIN ANALYZE` runs the query to its end, discards its rows, and returns
the same plan with measurements.

```sql
EXPLAIN ANALYZE
SELECT id, count(*) FROM events GROUP BY id;
```

```text
Projection(id:Int64, count_star():Int64) (rows=2 cpu=0.040 ms)
  Aggregate(groups: [id:Int64], exprs: [count_star()]) (rows=2 cpu=1.840 ms)
    Input([id:Int64]) (rows=3 cpu=0.916 ms)
        disk: 1 operations, 4.0 KB, 3.096 ms waiting for reads
        files in table: 1, files selected: 1, row group read: 1, row groups in selected files: 1
Planning Time: 0.563 ms
Execution Time: 5.480 ms
CPU Time Outside Plan Nodes: 2.709 ms
```

Each plan node is followed by:

- `rows`: the rows the node produced.
- `cpu`: the CPU time the node's operators spent working, summed over the
  workers that ran them. It can exceed the execution time, and it does not
  include time spent waiting for IO.

The lines under a node, indented further than the node's inputs, appear only
when they apply:

- `http` and `disk` report the node's I/O over HTTP and on the local
  filesystem. Each gives the number of operations, the bytes transferred,
  and the time the operations were in flight. Operations overlap, so that
  time can exceed the execution time.
- For a scan: how many data files the table holds and how many the scan
  selected, the rest being ruled out by the query's filters through the
  files' partitions and column bounds; how many row groups the selected files
  hold; and how many of those it read from storage, found in memory, or
  skipped, and why it skipped them.

After the plan:

- `Planning Time`: the time to plan the query.
- `Execution Time`: the time to run it.
- `CPU Time Outside Plan Nodes`: CPU time the workers spent on the query that
  belongs to no single node, such as looking for work.

## Related

- [SELECT](/docs/reference/statements/select/)
- [SET / RESET](/docs/reference/statements/set-reset/)
- [Architecture](/docs/database/architecture/#planner)
