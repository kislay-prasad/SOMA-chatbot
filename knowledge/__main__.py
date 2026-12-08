"""CLI:  python -m knowledge <command>

  update [--topics FILE] [--limit N]   fetch new records (network) through the trust gate
  backfill --query Q [--start 2018-01-01]   month-by-month PubMed history (resumable)
  bulk FILE...  [--scope FILE]            load downloaded pubmed*.xml.gz baseline/update files
  stats                                counts by status
  queue                                list QUARANTINED documents awaiting human review
  approve ID --by NAME [--note TEXT]   human approval of a quarantined document
  reject  ID --by NAME [--note TEXT]
  search "question"                    local retrieval test (no network)
  reindex                              re-embed after changing SOMA_EMBED_MODEL
"""
import argparse
import json
import sys

from .engine import KnowledgeEngine
from .updater import load_topics, run_update


def main(argv=None):
    ap = argparse.ArgumentParser(prog="knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update"); u.add_argument("--topics"); u.add_argument("--limit", type=int, default=50)
    b = sub.add_parser("backfill"); b.add_argument("--query", required=True); b.add_argument("--start", default="2018-01-01")
    k = sub.add_parser("bulk"); k.add_argument("files", nargs="+"); k.add_argument("--scope")
    sub.add_parser("stats"); sub.add_parser("queue"); sub.add_parser("reindex")
    for n in ("approve", "reject"):
        p = sub.add_parser(n); p.add_argument("id", type=int); p.add_argument("--by", required=True)
        p.add_argument("--note", default="")
    s = sub.add_parser("search"); s.add_argument("question")
    a = ap.parse_args(argv)
    eng = KnowledgeEngine()
    if a.cmd == "update":
        print(json.dumps(run_update(eng, load_topics(a.topics), limit=a.limit), indent=2))
    elif a.cmd == "backfill":
        from .backfill import backfill_pubmed
        print(json.dumps(backfill_pubmed(eng, a.query, a.start), indent=2))
    elif a.cmd == "bulk":
        from .backfill import ingest_pubmed_files
        print(json.dumps(ingest_pubmed_files(eng, a.files, a.scope), indent=2))
    elif a.cmd == "stats":
        print(json.dumps(eng.store.stats(), indent=2))
    elif a.cmd == "queue":
        for d in eng.store.list_status("quarantined"):
            print(f"{d['id']:>5}  {d['source']}:{d['external_id']}  {d['title'][:70]}  <- {d['status_reason']}")
    elif a.cmd in ("approve", "reject"):
        eng.store.review(a.id, a.cmd == "approve", a.by, a.note); print("ok")
    elif a.cmd == "search":
        r = eng.search(a.question); print(r["context"] or "(nothing relevant)"); print(r["sources_text"])
    elif a.cmd == "reindex":
        print(eng.reindex(), "chunks re-embedded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
