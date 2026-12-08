"""SQLite knowledge store: documents, chunks, FTS5, vectors, watermarks, audit."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT NOT NULL, external_id TEXT NOT NULL,
  version_hash TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
  url TEXT NOT NULL DEFAULT '', year INTEGER, domain TEXT NOT NULL DEFAULT 'general',
  tier TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('approved','quarantined','rejected')),
  status_reason TEXT NOT NULL DEFAULT '', reviewer TEXT, reviewed_at TEXT,
  fetched_at TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}',
  UNIQUE (source, external_id));
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, text TEXT NOT NULL, embedder TEXT NOT NULL, vec BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS watermarks (
  source TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (source, key));
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, doc_id INTEGER,
  action TEXT NOT NULL, actor TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def content_hash(doc):
    h = hashlib.sha256()
    h.update((doc.get("title", "") + "\n" + doc.get("text", "") + "\n" +
              json.dumps(doc.get("meta", {}), sort_keys=True)).encode("utf-8"))
    return h.hexdigest()


class KnowledgeStore:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
                              "USING fts5(text, tokenize='porter unicode61')")
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False
        self._cache = None

    def close(self):
        with self._lock:
            self.conn.close()

    # -- documents ---------------------------------------------------
    def get_doc(self, source, external_id):
        with self._lock:
            return self.conn.execute("SELECT * FROM documents WHERE source=? AND external_id=?",
                                     (source, external_id)).fetchone()

    def upsert(self, doc, status, reason, tier, chunk_texts, vectors, embedder_name):
        """Insert/replace one document. Returns 'added' | 'updated' | 'unchanged'."""
        vh = content_hash(doc)
        with self._lock, self.conn:
            old = self.get_doc(doc["source"], doc["external_id"])
            if old and old["version_hash"] == vh:
                return "unchanged"
            if old:
                self._drop_chunks(old["id"])
            meta = json.dumps(doc.get("meta", {}), sort_keys=True)
            vals = (doc["source"], doc["external_id"], vh, doc.get("title", ""), doc.get("url", ""),
                    doc.get("year"), doc.get("domain", "general"), tier, status, reason, now(), meta)
            if old:
                self.conn.execute(
                    "UPDATE documents SET version_hash=?,title=?,url=?,year=?,domain=?,tier=?,status=?,"
                    "status_reason=?,reviewer=NULL,reviewed_at=NULL,fetched_at=?,meta=? WHERE id=?",
                    (vh, doc.get("title", ""), doc.get("url", ""), doc.get("year"),
                     doc.get("domain", "general"), tier, status, reason, now(), meta, old["id"]))
                doc_id = old["id"]
            else:
                cur = self.conn.execute(
                    "INSERT INTO documents(source,external_id,version_hash,title,url,year,domain,tier,"
                    "status,status_reason,fetched_at,meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (vals[0], vals[1], vh, *vals[3:]))
                doc_id = cur.lastrowid
            for i, (t, v) in enumerate(zip(chunk_texts, vectors)):
                cur = self.conn.execute(
                    "INSERT INTO chunks(doc_id,idx,text,embedder,vec) VALUES (?,?,?,?,?)",
                    (doc_id, i, t, embedder_name, np.asarray(v, dtype=np.float32).tobytes()))
                if self.fts:
                    self.conn.execute("INSERT INTO chunks_fts(rowid,text) VALUES (?,?)", (cur.lastrowid, t))
            self._audit(doc_id, "updated" if old else "added", "updater", f"{status}: {reason}")
            self._cache = None
            return "updated" if old else "added"

    def _drop_chunks(self, doc_id):
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
        if self.fts:
            self.conn.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))

    def _audit(self, doc_id, action, actor, detail=""):
        self.conn.execute("INSERT INTO audit(ts,doc_id,action,actor,detail) VALUES (?,?,?,?,?)",
                          (now(), doc_id, action, actor, detail))

    # -- review queue -----------------------------------------------
    def list_status(self, status, limit=100):
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT id,source,external_id,title,tier,status_reason,url FROM documents "
                "WHERE status=? ORDER BY id LIMIT ?", (status, limit))]

    def review(self, doc_id, approve, reviewer, note=""):
        """Human decision on a QUARANTINED document. Rejected (e.g. retracted) can't be approved."""
        if not reviewer or not reviewer.strip():
            raise ValueError("a named reviewer is required")
        with self._lock, self.conn:
            d = self.conn.execute("SELECT status FROM documents WHERE id=?", (doc_id,)).fetchone()
            if d is None:
                raise KeyError(doc_id)
            if d["status"] == "rejected":
                raise PermissionError("rejected documents (e.g. retracted) cannot be approved")
            new = "approved" if approve else "rejected"
            self.conn.execute("UPDATE documents SET status=?, reviewer=?, reviewed_at=?, status_reason=? "
                              "WHERE id=?", (new, reviewer.strip(), now(), f"human review: {note}".strip(), doc_id))
            self._audit(doc_id, new, reviewer.strip(), note)
            self._cache = None

    # -- watermarks --------------------------------------------------
    def get_watermark(self, source, key):
        with self._lock:
            r = self.conn.execute("SELECT value FROM watermarks WHERE source=? AND key=?",
                                  (source, key)).fetchone()
            return r["value"] if r else None

    def set_watermark(self, source, key, value):
        with self._lock, self.conn:
            self.conn.execute("INSERT INTO watermarks(source,key,value,updated_at) VALUES (?,?,?,?) "
                              "ON CONFLICT(source,key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                              (source, key, str(value), now()))

    # -- retrieval support ------------------------------------------
    def matrix(self, embedder_name):
        """(chunk_ids, matrix) of APPROVED chunks embedded with ``embedder_name``."""
        with self._lock:
            key = (embedder_name,)
            if self._cache and self._cache[0] == key:
                return self._cache[1], self._cache[2]
            rows = self.conn.execute(
                "SELECT c.id, c.vec FROM chunks c JOIN documents d ON d.id=c.doc_id "
                "WHERE d.status='approved' AND c.embedder=? ORDER BY c.id", (embedder_name,)).fetchall()
            ids = [r["id"] for r in rows]
            mat = (np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
                   if rows else np.zeros((0, 1), dtype=np.float32))
            self._cache = (key, ids, mat)
            return ids, mat

    def fts_search(self, query_terms, limit=20):
        """Chunk ids ranked by BM25, approved docs only."""
        if not self.fts or not query_terms:
            return []
        q = " OR ".join(f'"{t}"' for t in query_terms)
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT f.rowid FROM chunks_fts f JOIN chunks c ON c.id=f.rowid "
                    "JOIN documents d ON d.id=c.doc_id WHERE chunks_fts MATCH ? AND d.status='approved' "
                    "ORDER BY bm25(chunks_fts) LIMIT ?", (q, limit)).fetchall()
            except sqlite3.OperationalError:
                return []
        return [r[0] for r in rows]

    def chunks_with_docs(self, chunk_ids):
        if not chunk_ids:
            return {}
        with self._lock:
            marks = ",".join("?" * len(chunk_ids))
            rows = self.conn.execute(
                f"SELECT c.id cid, c.text, d.* FROM chunks c JOIN documents d ON d.id=c.doc_id "
                f"WHERE c.id IN ({marks})", list(chunk_ids)).fetchall()
        return {r["cid"]: dict(r) for r in rows}

    def stats(self):
        with self._lock:
            q = lambda s: self.conn.execute(s).fetchone()[0]  # noqa: E731
            by = {r[0]: r[1] for r in self.conn.execute("SELECT status, COUNT(*) FROM documents GROUP BY status")}
            return {"documents": q("SELECT COUNT(*) FROM documents"), "chunks": q("SELECT COUNT(*) FROM chunks"),
                    "by_status": by, "fts5": self.fts}
