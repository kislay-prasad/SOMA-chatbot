"""Hybrid retrieval (vectors + BM25, reciprocal-rank fusion) with citations."""
from __future__ import annotations

import json
import re

import numpy as np

from .trust import TIER_LABEL

_STOP = set("a an the of and or to in on for with is are was were be what which who how why when does do "
            "did can could should would about tell me explain this that these those it its as at by from "
            "has have had not no".split())
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_.]*")


def query_terms(q):
    return [w.lower() for w in _WORD.findall(q or "") if w.lower() not in _STOP and len(w) > 1][:12]


_GENE = re.compile(r"\b[A-Z][A-Z0-9]{1,6}\d?[A-Z]?\d*\b")
_NOT_GENE = {"DNA", "RNA", "ACMG", "AMP", "PCR", "NGS", "WGS", "WES", "GWAS", "SNP", "USA", "AI", "LLM", "MRI", "CT", "ECG", "HIV", "HPV"}


def anchors(question):
    """Gene-like tokens in the question (BRCA1, TP53, CYP2D6...). A passage that never mentions
    them cannot answer a question about them."""
    return [g.lower() for g in _GENE.findall(question or "") if g not in _NOT_GENE and any(c.isdigit() for c in g)]


def relevant(text, question, terms, anchor_terms):
    low = text.lower()
    if anchor_terms:
        return any(re.search(r"\b" + re.escape(a), low) for a in anchor_terms)
    hit = sum(1 for t in set(terms) if re.search(r"\b" + re.escape(t), low))
    return hit >= min(2, len(set(terms)))


def rrf(rank_lists, k=60):
    score = {}
    for lst in rank_lists:
        for r, cid in enumerate(lst):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


def retrieve(store, embedder, question, top_k=5, min_vec_score=0.15, source_filter=None):
    terms = query_terms(question)
    ids, mat = store.matrix(embedder.name)
    vec_rank, vec_score = [], {}
    if len(ids) and mat.shape[1] == embedder.embed(["x"]).shape[1]:
        qv = embedder.embed([question])[0]
        sims = mat @ qv
        order = np.argsort(-sims)[: top_k * 4]
        for i in order:
            if sims[i] >= min_vec_score:
                vec_rank.append(ids[i]); vec_score[ids[i]] = float(sims[i])
    fts_rank = store.fts_search(terms, limit=top_k * 4)
    fused = rrf([vec_rank, fts_rank])
    # Relevance floor: a chunk must be supported by vectors or by >=1 keyword hit.
    rows = store.chunks_with_docs(fused)
    out, seen_docs = [], set()
    anc = anchors(question)
    for cid in fused:
        r = rows.get(cid)
        if not r or (source_filter and r["source"] not in source_filter):
            continue
        if not relevant(r["text"] + " " + r["title"], question, terms, anc):
            continue                      # off-topic passage: better no context than wrong context
        key = r["id"]                       # one chunk per document: diverse sources
        if key in seen_docs:
            continue
        seen_docs.add(key)
        r["score"] = vec_score.get(cid, 0.0)
        out.append(r)
        if len(out) >= top_k:
            break
    return out


def build_citations(hits):
    cites = []
    for n, h in enumerate(hits, 1):
        meta = json.loads(h.get("meta") or "{}")
        cites.append({
            "n": n, "source": h["source"], "id": h["external_id"], "title": h["title"],
            "url": h["url"], "year": h["year"], "tier": h["tier"], "tier_label": TIER_LABEL[h["tier"]],
            "fetched_at": h["fetched_at"], "release": meta.get("release"),
            "reviewed_by": h.get("reviewer"),
            "design": [t for t in meta.get("pub_types", []) if isinstance(t, str)],
        })
    return cites


def format_context(hits, max_chars=6000):
    """Prompt block + the authoritative citation list (built from metadata only)."""
    if not hits:
        return "", []
    cites = build_citations(hits)
    parts, used = [], 0
    for c, h in zip(cites, hits):
        label = f"[{c['n']}] ({c['source']}:{c['id']}, {c['tier_label']}"
        design = ", ".join(c.get("design", [])[:2])
        label += (f", {design}" if design else "") + (f", {c['year']})" if c["year"] else ")")
        piece = f"{label}\n{h['text']}"
        if used + len(piece) > max_chars and parts:
            break
        parts.append(piece); used += len(piece)
    return "\n\n".join(parts), cites[: len(parts)]


def format_sources(cites):
    lines = []
    for c in cites:
        extra = f", release {c['release']}" if c["release"] else ""
        lines.append(f"[{c['n']}] {c['title'] or c['id']} — {c['source']}:{c['id']} "
                     f"({c['tier_label']}{extra}) {c['url']}")
    return "\n".join(lines)
