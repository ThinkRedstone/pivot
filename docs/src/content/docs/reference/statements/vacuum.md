---
title: "VACUUM"
description: Run one retention-based cleanup sweep of the current managed datastore.
sidebar:
  order: 9.5
---

`VACUUM` waits for one cleanup sweep of the current managed datastore.
On a server this is the default datastore. In `pivot open` it is the
database you opened.

```sql
VACUUM;
```

The command takes no table name or options. You can run it manually even
when background vacuum is disabled. Files remain in storage until their
retention period expires. See [vacuum retention](/docs/reference/server/datastores/#vacuum).
