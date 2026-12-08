"""Embedding backends. Ollama (local) is the real one; HashEmbedder is the
deterministic offline fallback and test double."""
from __future__ import annotations

import hashlib
import math
import os
import re

import numpy as np

_TOK = re.compile(r"[a-z0-9][a-z0-9\-_.]*")


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n else v


class HashEmbedder:
    """Feature-hashing bag of unigrams+bigrams. No model needed; lexical only."""
    name = "hash-v1"

    def __init__(self, dim=384):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = _TOK.findall((t or "").lower())
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            out[i] = _norm(out[i])
        return out


class OllamaEmbedder:
    """Calls a local Ollama embedding model (default nomic-embed-text)."""

    def __init__(self, model=None, url=None, session=None, timeout=120):
        self.model = model or os.environ.get("SOMA_EMBED_MODEL", "nomic-embed-text")
        base = url or os.environ.get("SOMA_OLLAMA_EMBED_URL", "http://localhost:11434/api/embed")
        self.url, self.timeout = base, timeout
        self.name = f"ollama:{self.model}"
        if session is None:
            import requests as session
        self._http = session

    def embed(self, texts, batch=32):
        vecs = []
        for i in range(0, len(texts), batch):
            r = self._http.post(self.url, json={"model": self.model, "input": texts[i:i + batch]},
                                timeout=self.timeout)
            r.raise_for_status()
            vecs.extend(r.json()["embeddings"])
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.shape[0] != len(texts):
            raise RuntimeError("embedding count mismatch")
        return np.vstack([_norm(v) for v in arr]) if len(arr) else arr


def default_embedder():
    """Ollama if it answers, else the hash fallback (flagged by .name)."""
    if os.environ.get("SOMA_EMBED_BACKEND", "").lower() == "hash":
        return HashEmbedder()
    try:
        e = OllamaEmbedder(timeout=10)
        e.embed(["ping"])
        e.timeout = 120
        return e
    except Exception:
        return HashEmbedder()
