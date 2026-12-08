"""Incremental updater: the ONLY component that uses the network.

For each (source, query) topic it fetches records newer than the stored watermark, passes
them through the trust gate via ``KnowledgeEngine.ingest`` and advances the watermark only
after the topic succeeded. A failure in one topic never blocks the others or loses data.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from .connectors.arxiv import ArxivConnector
from .connectors.clinvar_local import ClinVarLocalConnector
from .connectors.ensembl import EnsemblConnector
from .connectors.europepmc import EuropePMCConnector
from .connectors.gnomad import GnomadConnector
from .connectors.pubmed import PubMedConnector

log = logging.getLogger("soma.knowledge")

CONNECTORS = {"pubmed": PubMedConnector, "europepmc": EuropePMCConnector, "arxiv": ArxivConnector,
              "ensembl": EnsemblConnector, "gnomad": GnomadConnector, "clinvar": ClinVarLocalConnector}

DEFAULT_TOPICS = Path(__file__).with_name("topics.json")


def load_topics(path=None):
    return json.loads(Path(path or DEFAULT_TOPICS).read_text(encoding="utf-8"))["topics"]


def run_update(engine, topics, connectors=None, limit=50, today=None):
    """Returns a report list. ``connectors`` maps source name -> connector instance (tests)."""
    report = []
    connectors = dict(connectors or {})
    for t in topics:
        src, query = t["source"], t["query"]
        row = {"source": src, "query": query, "ok": False}
        try:
            if src not in engine.policy.allowed_sources:
                raise PermissionError(f"source '{src}' not allowed by policy")
            conn = connectors.get(src) or connectors.setdefault(src, CONNECTORS[src]())
            since = engine.store.get_watermark(src, query)
            docs = list(conn.fetch(query, since=since, limit=t.get("limit", limit)))
            for d in docs:
                d.setdefault("domain", t.get("domain", "general"))
                # A topic label may not downgrade a clinical-looking preprint to "ai" (gate bypass).
                if t.get("domain") and not (d["source"] == "arxiv" and d["domain"] == "clinical"):
                    d["domain"] = t["domain"]
            req = [w.lower() for w in t.get("require_any", [])]
            if req:        # topic-level relevance filter: drop papers that never mention the topic terms
                keep = [d for d in docs if any(re.search(r"\b" + re.escape(w), (d.get("title", "") + " " + d["text"]).lower())
                                               for w in req)]
                row["off_topic_skipped"] = len(docs) - len(keep)
                docs = keep
            row.update(engine.ingest(docs))
            engine.store.set_watermark(src, query, today or conn.next_watermark(docs, since))
            row["ok"] = True
        except Exception as e:           # isolate failures per topic
            row["error"] = f"{type(e).__name__}: {e}"
            log.warning("update failed for %s/%s: %s", src, query, row["error"])
        report.append(row)
    return report


def run_forever(engine, topics, interval_hours=24, **kw):  # pragma: no cover (scheduler loop)
    while True:
        run_update(engine, topics, **kw)
        time.sleep(interval_hours * 3600)
