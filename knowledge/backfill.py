"""Historical backfill (e.g. 2018 -> today). Resumable, scope-limited, network-polite.

Two routes:
  * ``backfill_pubmed``  - month-by-month E-utilities windows for a topic query (splits a window
    in half when it holds more records than one search can return, so nothing is silently cut off).
  * ``ingest_pubmed_files`` - NCBI baseline/update ``pubmed*.xml.gz`` files downloaded separately
    (fastest way to load a large range). A scope filter keeps only on-topic abstracts.

Both go through the same trust gate as every other record and checkpoint their progress, so an
interrupted run continues where it stopped.
"""
from __future__ import annotations

import gzip
import json
import re
from calendar import monthrange
from datetime import date
from pathlib import Path

from .connectors.pubmed import PubMedConnector, parse_pubmed_stream

DEFAULT_SCOPE = Path(__file__).with_name("scope.json")


def month_windows(start, end):
    """Yield (first_day, last_day) ISO strings covering [start, end] by calendar month."""
    y, m = int(start[:4]), int(start[5:7])
    ey, em = int(end[:4]), int(end[5:7])
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{monthrange(y, m)[1]:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _split(start, end):
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a >= b:
        return None
    mid = date.fromordinal((a.toordinal() + b.toordinal()) // 2)
    return (start, mid.isoformat()), (date.fromordinal(mid.toordinal() + 1).isoformat(), end)


def _window(conn, query, start, end, retmax):
    """Yield every id in the window; halve the window when the count exceeds one page."""
    total, ids = conn.window_ids(query, start, end, retmax)
    if total <= retmax or _split(start, end) is None:
        yield from ids
        return
    for s, e in _split(start, end):
        yield from _window(conn, query, s, e, retmax)


def backfill_pubmed(engine, query, start="2018-01-01", end=None, conn=None, retmax=9000, batch=500):
    """Month-by-month backfill. Returns {'windows','new_docs','skipped_windows'}."""
    end = end or date.today().isoformat()
    conn = conn or PubMedConnector()
    key = f"backfill:{start}"
    done_until = engine.store.get_watermark("pubmed", key + "|" + query)
    out = {"windows": 0, "skipped_windows": 0, "added": 0, "approved": 0, "quarantined": 0, "rejected": 0}
    for s, e in month_windows(start, end):
        if done_until and e <= done_until:
            out["skipped_windows"] += 1
            continue
        ids = list(_window(conn, query, s, e, retmax))
        for i in range(0, len(ids), batch):
            docs = list(conn.fetch_ids(ids[i:i + batch]))
            c = engine.ingest([d for d in docs if d["text"].strip()])
            for k in ("added", "approved", "quarantined", "rejected"):
                out[k] += c[k]
        engine.store.set_watermark("pubmed", key + "|" + query, e)     # checkpoint after each month
        out["windows"] += 1
    return out


def load_scope(path=None):
    d = json.loads(Path(path or DEFAULT_SCOPE).read_text(encoding="utf-8"))
    return [t.lower() for t in d["include_any"]], int(d.get("min_year", 2018))


def in_scope(doc, terms, min_year):
    if not doc.get("text") or (doc.get("year") or 0) < min_year:
        return False
    hay = (doc.get("title", "") + " " + doc["text"]).lower()
    return any(re.search(r"\b" + re.escape(t), hay) for t in terms)


def ingest_pubmed_files(engine, paths, scope_path=None, batch=500):
    """Stream local pubmed*.xml(.gz) files into the store. Resumable per file."""
    terms, min_year = load_scope(scope_path)
    out = {"files": 0, "skipped_files": 0, "seen": 0, "in_scope": 0, "approved": 0, "quarantined": 0, "rejected": 0}
    for path in map(Path, paths):
        if engine.store.get_watermark("pubmed-file", path.name):
            out["skipped_files"] += 1
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        buf = []
        with opener(path, "rb") as f:
            for d in parse_pubmed_stream(f):
                out["seen"] += 1
                if in_scope(d, terms, min_year):
                    buf.append(d); out["in_scope"] += 1
                if len(buf) >= batch:
                    _flush(engine, buf, out); buf = []
        _flush(engine, buf, out)
        engine.store.set_watermark("pubmed-file", path.name, "done")
        out["files"] += 1
    return out


def _flush(engine, docs, out):
    if docs:
        c = engine.ingest(docs)
        for k in ("approved", "quarantined", "rejected"):
            out[k] += c[k]
