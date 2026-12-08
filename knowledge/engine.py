"""KnowledgeEngine: ingestion (through the trust gate) + retrieval facade."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import trust
from .chunking import chunk_text
from .embeddings import default_embedder
from .retrieval import format_context, format_sources, retrieve
from .store import KnowledgeStore

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "knowledge.sqlite"


class KnowledgeEngine:
    def __init__(self, db_path=None, embedder=None, policy=None, privacy_check=None):
        self.store = KnowledgeStore(db_path or os.environ.get("SOMA_KNOWLEDGE_DB", DEFAULT_DB))
        self._embedder = embedder
        self.policy = policy or trust.Policy.load(os.environ.get("SOMA_KNOWLEDGE_POLICY"))
        # privacy_check(question) -> True if the question must never reach retrieval.
        self.privacy_check = privacy_check or (lambda q: False)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = default_embedder()
        return self._embedder

    # -- ingestion ---------------------------------------------------
    def ingest(self, docs):
        """Run documents through the trust gate, chunk, embed, store. Returns counters."""
        counts = {"added": 0, "updated": 0, "unchanged": 0,
                  trust.APPROVED: 0, trust.QUARANTINED: 0, trust.REJECTED: 0}
        for doc in docs:
            if self._is_cross_source_duplicate(doc):
                counts["duplicate"] = counts.get("duplicate", 0) + 1
                continue
            status, reason = trust.evaluate(doc, self.policy)
            tier = trust.tier_for(doc.get("source", ""))
            counts[status] += 1
            if status == trust.REJECTED:
                texts, vecs = [], []          # keep a tombstone, no retrievable text
            else:
                texts = chunk_text(f"{doc.get('title', '')}. {doc['text']}" if doc.get("title") else doc["text"])
                vecs = self.embedder.embed(texts) if texts else []
            res = self.store.upsert(doc, status, reason, tier, texts, vecs, self.embedder.name)
            counts[res] += 1
        return counts

    def _is_cross_source_duplicate(self, doc):
        """Same DOI already stored from a DIFFERENT source (e.g. Europe PMC copy of a PubMed paper)."""
        doi = (doc.get("meta") or {}).get("doi")
        if not doi:
            return False
        with self.store._lock:
            r = self.store.conn.execute(
                "SELECT 1 FROM documents WHERE source != ? AND meta LIKE ? LIMIT 1",
                (doc["source"], '%"doi": ' + json.dumps(doi.lower()) .replace("%", "") + '%')).fetchone()
            r = r or self.store.conn.execute(
                "SELECT 1 FROM documents WHERE source != ? AND meta LIKE ? LIMIT 1",
                (doc["source"], '%"doi": ' + json.dumps(doi) + '%')).fetchone()
        return r is not None

    # -- retrieval ---------------------------------------------------
    def search(self, question, top_k=5):
        """Never raises; returns {'context','citations','sources_text','skipped'}."""
        empty = {"context": "", "citations": [], "sources_text": "", "skipped": None}
        if self.privacy_check(question):
            empty["skipped"] = "privacy"
            return empty
        try:
            hits = retrieve(self.store, self.embedder, question, top_k=top_k)
        except Exception as e:  # retrieval must never break ask_soma
            empty["skipped"] = f"error: {type(e).__name__}"
            return empty
        context, cites = format_context(hits)
        return {"context": context, "citations": cites,
                "sources_text": format_sources(cites), "skipped": None}

    def reindex(self):
        """Re-embed every chunk with the current embedder (after changing models)."""
        n = 0
        with self.store._lock, self.store.conn:
            rows = self.store.conn.execute("SELECT id, text FROM chunks").fetchall()
            for i in range(0, len(rows), 64):
                batch = rows[i:i + 64]
                vecs = self.embedder.embed([r["text"] for r in batch])
                for r, v in zip(batch, vecs):
                    self.store.conn.execute("UPDATE chunks SET vec=?, embedder=? WHERE id=?",
                                            (v.tobytes(), self.embedder.name, r["id"]))
                    n += 1
            self.store._cache = None
        return n
