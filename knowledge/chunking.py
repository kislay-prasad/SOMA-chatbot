"""Sentence-aware chunking with overlap."""
import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def chunk_text(text, max_chars=900, overlap=1):
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    sents = _SENT.split(text)
    chunks, cur = [], []
    size = 0
    for s in sents:
        while len(s) > max_chars:                    # pathological long sentence
            if cur:
                chunks.append(" ".join(cur)); cur, size = [], 0
            chunks.append(s[:max_chars]); s = s[max_chars:]
        if size + len(s) + 1 > max_chars and cur:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
            size = sum(len(x) + 1 for x in cur)
        cur.append(s); size += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks
