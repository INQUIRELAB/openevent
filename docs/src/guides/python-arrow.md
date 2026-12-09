# Arrow, Polars and DuckDB

`Events` and `EventStream` implement the Arrow PyCapsule interface
(`__arrow_c_schema__`, `__arrow_c_array__`, `__arrow_c_stream__`). Any
library that reads Arrow takes them directly, with no glue code:

```python
import event_vision_sdk as evs, pyarrow as pa, polars as pl, duckdb
ev = evs.read("rec.raw", layout="soa")
table = pa.table(ev)
df = pl.DataFrame(ev)
duckdb.sql("SELECT p, count(*), max(epoch_us(t)) FROM ev GROUP BY p")
reader = pa.RecordBatchReader.from_stream(evs.open("rec.raw").stream(n_events=1_000_000, layout="soa"))
```

The export is a struct of `x` (`uint16`), `y` (`uint16`), `p` (`uint8`)
and `t`, an Arrow timestamp without time zone in the events' unit:
`timestamp[us]`, or `timestamp[ns]` for events read with
`timestamp_unit="ns"`. Event time counts from the recording's start, so
tools print it as a date in early 1970. pyarrow, polars (`Datetime`) and
DuckDB (`TIMESTAMP`, `TIMESTAMP_NS`) keep the unit and every digit; read
the integer back with `epoch_us(t)` or `epoch_ns(t)` in DuckDB and
`.cast(pl.Int64)` in polars. The field `t` also carries
`event_vision_sdk.time_unit` (`us` or `ns`) and the schema carries
`event_vision_sdk.geometry` (`WIDTHxHEIGHT`).

Column events (`layout="soa"`) export the event storage itself: the Arrow
buffers are the same memory as `ev.x`, `ev.y`, `ev.p` and `ev.t`, kept alive
by the consumer until it releases them. Arrow tools treat them as
immutable, but some hand them on writable: pyarrow's DLPack export, for
one, lets `torch.from_dlpack` write into a column. By default the export
carries a copy of the columns, and a write changes only that copy. With
`EVENT_VISION_SDK_SEAL=1` on Linux, every column buffer is sealed
read-only at the page level before it is exported and shared without a
copy, so such a write stops the process with a segmentation fault instead
of changing the events. Arrow has no strided layout, so structured events
(`layout="aos"`, the default) export their columns, converted once and
kept. Read with `layout="soa"` when the events go to Arrow.

A stream exports its remaining slices as record batches and consumes the
stream: after the export, iterating it in Python raises `RuntimeError`,
so every batch goes to Arrow. Exporting it again is allowed (DuckDB
exports twice, once for the schema); every export reads from the same
remaining slices. Column slices are the decoder's buffers; a slice that spans two
decode chunks is stitched once, as in Python iteration.
