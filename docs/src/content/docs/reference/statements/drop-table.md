---
title: "DROP TABLE"
description: Remove a table from the catalog.
sidebar:
  order: 8
---

`DROP TABLE` removes a table from the catalog immediately.

For a managed table, the next [vacuum sweep](/docs/reference/statements/vacuum/)
after the retention period deletes its files. For an Iceberg REST table,
Pivot unregisters the table and leaves its data and metadata files in storage.
The catalog administrator is responsible for arranging cleanup.

## Example

```sql
DROP TABLE IF EXISTS staging_events;
```

## Syntax

```sql
DROP TABLE [IF EXISTS] [[datastore.]schema.]table;
```

## Parameters

Qualify the table name with a schema and, optionally, a datastore. An
unqualified name uses the default datastore and schema.

`IF EXISTS` permits the statement to succeed when the table is absent.

## Additional example

For a table in the `analytics` schema:

```sql
DROP TABLE analytics.events;
```

## Limitations

`CASCADE` is not supported.

Parquet files adopted from outside the table's storage directory with
[`with_pre_existing_parquets`](/docs/reference/statements/create-table/#adopt-existing-parquet-files)
are not deleted.

## Related

- [CREATE TABLE](/docs/reference/statements/create-table/)
- [System tables](/docs/reference/system-tables/)
