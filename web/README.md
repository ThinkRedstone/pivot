# web

Three pages about a running pivot server.

**Server** is a live picture of it, drawn with
[React Flow](https://reactflow.dev/): the server in the middle, every
connected client around it, and under the server's name the number of queries
running and how its buffer pool is used.

- A connected client is joined to the server by a dotted line.
- A client running `COPY` streams along its line towards the server, with the
  rate it is sending at.

**Tables** shows data files by partition. The [small-file pane](#small-files)
estimates potential merges. The [large-file pane](#large-files) shows
overlap between sort-key ranges.

**Query** runs a statement on the server and shows its result: an editor, a
list of the server's tables that each open with their first hundred rows, and
the result as a table. The editor colours SQL and completes keywords and the
names of the server's tables and columns, which the backend reads from
`system.columns`. The backend runs these on a session of its own, named
`pivot-web query`, so a slow statement does not hold up the other pages, and
the Server page shows that session as a client running the statement. A
result is cut at its first thousand rows. The Collect stats switch has the server
measure each statement (`SET pivot_stats = true` on that session) and shows
what it reports above the result: where the time went, and what was read
from disk and over HTTP. Measuring can slow statements down slightly, so it
is off until asked for. The Analyze switch draws the statement's operators
as a pipeline while it runs (see [Analyzing a statement](#analyzing-a-statement)).
A `COPY` from `STDIN` or to
`STDOUT` fails, since the page has no way to send or receive its data, and
the backend closes that session and opens a new one for the next statement.
Whoever can open the page can run
any statement the backend's user may, so the backend listens on localhost
unless told otherwise.

## Analyzing a statement

**Analyze runs the statement.** Successful writes and schema changes
persist, even after `ROLLBACK`. Use plain
[`EXPLAIN`](../docs/src/content/docs/reference/statements/explain.md)
to inspect a write without applying it.

With the Analyze switch on, the backend runs the statement with the server's
live stats (`SET live_stats_interval_ms = 100` on the query session): the
server describes the statement's plan and the operators of each dataflow the
statement runs, each with the plan node it was created for, and while it runs every worker reports, ten times a second, the CPU time, the IO and
the rows sent of every operator so far. The backend passes each report on to
the page as it arrives, and the page keeps them all with the time they
arrived.

**While the statement runs** the page shows the run so far: what every
operator has done since the start, and what it is doing right now. "So far"
is by the backend's clock, which it sends along with the reports every
100 ms, and not by the page's. Over a slow connection the reports arrive
late, and the page then shows the same run later, at the pace they arrive:
a statement that ran for two seconds is never shown as running for more.

**Once it has finished** the page shows a section of the run, first all of
it: what every operator did during that section, and how busy it was on
average over it. The timeline picks the section.

**The pipeline** is the dataflow's operators, drawn with React Flow. A
dataflow is mostly chains, each operator reading the one before it, so each
chain is a column of rows, the operator that reads files at the top. A row
shows the operator's name and index, its share of the CPU time the workers
spent in the dataflow (the "cpu" figure above the pipeline), that CPU time,
and how many cores it is using: right now while the statement runs, and on
average over the section afterwards. The shares add up to a little under
100%, the rest being the time that belongs to no operator. An
operator that reads files has a second line: the directory of the files (for
a table scan, the table's), how many of the table's files the scan reads, how
much it read over HTTP and from local disk, and
how many row groups it fetched, found in memory or pruned, out of how many the
files it reads hold. The row groups pruned are those the statement's planning
ruled out by their statistics and those a dynamic filter or a dictionary
ruled out as the scan ran; the details give each apart. What the planning
reported is of the whole run, whatever section is shown. Along a row's bottom edge is one segment per worker, lit
by how much of a core that worker spends in the operator. A row is outlined
and tinted by how busy its operator is. Clicking a row opens the operator's
details: the same figures in full, and every worker's own.

A solid edge joins an operator to one that reads its output, and beside it
is how many rows went along it. A join's build side is a chain of its own,
and its probe uses the finished build without reading it as input: a dotted
edge joins the build side's last operator to the probe, so a statement's
joins hold its chains together as one graph. An edge is drawn in the accent
where the operator it leaves worked, and while the statement runs it moves
towards the reader, with the rows a second beside the count.

**Graph.** The server creates several operators for most nodes of a
statement's plan: a table scan is the operators that pick row groups, fetch
them and decode them. The Graph buttons above the pipeline pick what a row
stands for. With "plan nodes", which is how a pipeline is first drawn, every
node of the plan is a row: its name is the node's line of
the plan as `EXPLAIN` prints it, its index is the node's place in that plan
counting from 0, and its figures are those of the operators created for it,
together. Its rows are the ones that leave the node: what an operator sends
to another operator of the same node is not counted. An edge joins two nodes
where an operator of one reads an operator of the other. An operator that no
plan node stands for, such as the one that takes the statement's result,
stays a row of its own. A node's details list its operators with the CPU
time of each. With "operators" every operator of the dataflow is a row, and
an operator's details name its plan node. The page remembers which of the
two was picked.

**Workers.** The buttons above the pipeline pick the workers whose figures
are added up: all of them, or the ones pressed. Pressing a worker while all
are shown picks that one alone, further presses add or remove workers, and
removing the last shows all again. A button fills with how much of a core
its worker is using, and is dashed once the worker has finished the dataflow.

**The timeline** below the pipeline is the statement's run from its start to
its end, or to now while it runs. The filled area is the CPU the picked
workers used. Once the statement has finished, the timeline carries the
section the pipeline shows, with a handle at either end. Dragging a handle
moves that end, dragging inside the section moves it whole, dragging
anywhere else draws a new section, and a double-click goes back to the whole
run. With a handle focused the arrow keys, Home and End move it.

A statement that runs several dataflows, one after another, gets a button for
each. Unless one is picked, the pipeline shows the dataflow that was running
at the end of the section shown, and a dashed line on the timeline marks
where each started.

A worker's report says how much CPU time an operator had used and how many
rows it had sent by then, not when. The page spreads what one report adds to
the one before evenly over the stretch before it, up to 200 ms: a worker that
keeps working reports every 100 ms, so a longer gap is a pause. And a report
reaches the page a little after the work it reports, so "right now" is the
300 ms that end 150 ms before the latest report: a stretch that reached up to
now would miss the work not yet reported and show about half the cores that
were busy.

## Small files

The dashboard estimates **merges ready** from file sizes. It uses the same
settings for every datastore, and its selection rules differ from the
[server's compaction rules](../docs/src/content/docs/reference/server/datastores.md#compaction).
The server can merge files even when the dashboard shows zero.

| Dashboard flag | Environment variable | Default |
| --- | --- | --- |
| `--compact-bytes` | `PIVOT_COMPACT_BYTES` | 1 GiB |
| `--compact-min-files` | `PIVOT_COMPACT_MIN_FILES` | 100 |

Ignore merge estimates for Iceberg REST catalogs, which manage their own
maintenance.

## Large files

For files at least half the target size, Pivot can reduce overlap by
rewriting groups of sorted files in key order. Ranges may still overlap
after compaction.

The pane draws the files in the table's sort order: each file a bar from
where its first row falls to where its last does. Two bars one above the
other are two files holding keys from the same stretch of the sort order,
which a layout merge rewrites into files side by side; large files that are
fully sorted make a single row.

A value of a sort column that files hold alone is a section of the line: a
deployment, for a table sorted by deployment, service and time. Its files
are drawn inside it, placed by the next sort column, whose values are
sections in turn. A section is as wide as its files are many, so the
deployment with the most files has the most room. Sort columns but the last
have sections.

A section is marked by a ruled line across it with its value in small grey
text, in the row where the separation happens: below the files that span
the section and above the files inside it. So a column whose one value every
file holds is marked once across the top, the column that divides those
files is marked beneath, within it, and the last column is written on the
files. A file's bar is labelled with its keys below the sections it lies
under. Double-click a section's mark to zoom to the section.

A file holding several values of a column is drawn between the middles of
its two end values' stretches, since its bounds do not say how much of
either it holds; two files that share only an end value then meet without
overlapping, which is how the compacter treats them. Where no file holds one
value of a column alone, as with a timestamp, the files are ranges along it
and are placed by its values, so widths there are spans of time.

Files and marks are placed in rows from the files that span sections down
to those inside the innermost ones, each in the highest row where it
overlaps nothing, and never above a file that spans its section.

The page does not predict layout merges. The server decides them from the
bounds of each file's row groups, read from the files' footers, which
`system.table_files` does not carry; guessing from the files' own bounds
gives merges the server never runs.

## Zooming

Both drawings zoom into a part of their width: turn the wheel over one to zoom
about the pointer, drag it or scroll sideways to pan, and double-click beside
the files (or Reset) to see the whole again. Double-click a file to zoom to
it, and once more to zoom back out. The pile's tracks zoom together. In the large
files' drawing the files keep their rows, and the two ends of the axis name
the keys at the edges of what is shown, down to the first sort column the
edges differ on.

A partition whose large files stack into more rows than the drawing has height
for is drawn with all of its rows squeezed into that height. Zooming in then
opens the rows up as it widens the drawing, until they are as tall as usual,
and dragging moves up and down the rows as well as along the sort order. A
mark down the drawing's right edge shows which of the rows are in view.

A file's block that is wide enough has the file's keys written on it: its
bounds on every sort column. With less room the column names go, then the
sort columns from the last, down to the ones that place the file: its one
value of each column down to the first it holds several values of, and its
range there. With still less room long values are shortened to their start
(`8ba5dcf7… → f3ed8e3c…`), a range of times within one day loses the day,
and last the label is cut to what fits, with an ellipsis.

## What is live and what is not

- **Connections are live.** The backend in `server/` logs in to the pivot
  server, reads its
  [`system.connections`](../docs/src/content/docs/reference/system-tables.md)
  table once a second on the page's behalf, and the page draws one client per
  row: its name, user, address, whether it is idle, running a query or
  copying, and the statement it is running. The count of running queries is
  counted from the same rows. The backend's own connection is drawn apart
  from the clients, as a greyed-out fixture, and is not counted: it would
  otherwise show as one more client that is always mid-query.
- **Memory is live.** The backend reads
  [`system.memory_blocks`](../docs/src/content/docs/reference/system-tables.md),
  grouped by NUMA node and state, in the same cycle. The server card draws
  one bar per NUMA node, split into pinned memory, the two caches and what is
  free, each named inside its part where the name fits. Above the bar is the
  amount pinned on that node, and pointing at a part raises a tooltip with
  its amount and share.
- **Tables and their files are live**, read from `system.tables` and
  `system.table_files` every few seconds while the tables page is open.
- **The server card's name and machine** come from the backend. A pivot
  server does not report the machine it runs on, so the backend knows it only
  when the server is on its own machine (a loopback address): the card then
  shows that machine's hostname, cores and memory. For a server anywhere else
  the card is named by the host it is reached at, and shows no machine.
- **The version** on the card is the workspace's, read from the root
  `Cargo.toml` when the page is built.

When the backend or the pivot server cannot be reached, the page says why and
shows no clients, rather than the last ones it read.

## Develop

Requires Node 22.12 or newer and the Rust toolchain the repository pins.
Start the backend and page in separate terminals, each from `web/`.

```sh
# The backend, on 127.0.0.1:5175, reading the pivot server on 127.0.0.1:5432.
cd server
cargo run -- --pivot-port 5432

# The page, on http://localhost:5174. Vite proxies /api to the backend.
npm install
npm run dev
npm run build      # type-check and write a static bundle to dist/
```

`cargo run -- --help` lists the backend's flags: the pivot server's host and
port, the user to log in as (`pivot` by default), its password
(`--password` or `PIVOT_PASSWORD`), and the address to listen on. Every flag
can also be set in the environment.

## As one process, and as an image

Given `--static-dir`, the backend serves the built page as well as the
requests, so it is the whole of the web page and Vite is not needed:

```sh
npm run build
cd server
cargo run --release -- --static-dir ../dist --listen 127.0.0.1:8080
```

`Dockerfile` builds an image that runs exactly that, listening on port 8080.
Its context is the repository root:

```sh
docker buildx build -f web/Dockerfile -t pivot-web .
docker run -p 8080:8080 -e PIVOT_HOST=pivot.internal pivot-web
```

Loopback inside a container reaches nothing, so the image has to be told
where the pivot server is with `PIVOT_HOST` (and `PIVOT_PORT`, `PIVOT_USER`,
`PIVOT_PASSWORD` as needed), unless the container shares the host's network.
The Deploy Web Dashboard workflow (`.github/workflows/deploy-dashboard.yml`)
builds it for amd64 and arm64 and pushes it as `pivotlake/pivot-web`. It
versions the image like the server's: a candidate is `<version>-rc<sha>`, a
real release is the workspace version and also moves `latest`, and each
published version gets a `web-v<version>` git tag.

## Layout of the source

- `server/`: the backend, a Rust workspace of its own. `GET /api/connections`
  answers with the rows of `system.connections` as JSON,
  `GET /api/memory` with `system.memory_blocks` grouped by node and state,
  `GET /api/tables` with `system.tables`, `GET /api/tables/{id}/files`
  with one table's rows of `system.table_files`, `GET /api/columns` with
  `system.columns`, and `POST /api/query` with the result of the statement it
  is sent. `POST /api/query/analyze` runs the statement with live stats and
  answers as it runs, one JSON event per line: each of the server's
  live-stats messages with when it arrived, then the result. The answer is
  gzipped as it is sent (`server/src/event_lines.rs`): a statement's events
  run to megabytes, which a slow connection would still be receiving long
  after the statement finished.
- `src/serverConnections.ts`, `src/serverMemory.ts`, `src/tables.ts`: the
  page's side of those requests.
- `src/compaction.ts` estimates small-file merges for the Tables page.
- `src/keyScale.ts`: placing a column's bounds along a line.
- `src/sortOrderLine.ts`: the table's sort order as one line, its sections,
  and where a file lies on it.
- `src/fileKeys.ts`: a file's keys in words, and what of them fits on its
  block.
- `src/zoom.tsx`: zooming into a part of a drawing's width.
- `src/graphLayout.ts`: where clients sit around the server, for a wide
  window and for a tall one.
- `src/App.tsx`: the header and which page is open.
- `src/ServerPage.tsx`: turns the connections into React Flow nodes and edges.
- `src/TablesPage.tsx`: the table list and one table's files.
- `src/QueryPage.tsx`: the statement editor and its result.
- `src/analysis/`: an analyzed statement. `analysisStream.ts` reads the
  backend's events, `recording.ts` keeps them and answers what the statement
  looked like at a moment, `pipelineLayout.ts` places the operators, and
  `AnalysisView.tsx` draws the pipeline (`OperatorNode.tsx`,
  `OperatorEdge.tsx`, `OperatorDetails.tsx`) with its worker buttons
  (`WorkerPicker.tsx`) and timeline (`Timeline.tsx`).
- `src/components/`: the server card, the client card, the connection, the
  small-file pile, the key-range map and the SQL editor.
