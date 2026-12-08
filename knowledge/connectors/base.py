"""Connector interface. A connector yields normalised document dicts:

    source, external_id, title, text, url, year, domain ('clinical'|'genomic'|'ai'|'general'),
    meta {...}

Connectors do network I/O through an injected ``http`` object (``requests``-like), which is
how they are tested offline against recorded fixtures.
"""
import time


class Connector:
    name = "base"
    min_interval = 0.4        # seconds between requests (NCBI allows ~3/s without a key)

    def __init__(self, http=None, sleep=time.sleep, user_agent="SOMA-1-knowledge/1.0"):
        if http is None:
            import requests as http
        self.http, self._sleep = http, sleep
        self.headers = {"User-Agent": user_agent}
        self._last = 0.0

    def _get(self, url, retries=3, **kw):
        for attempt in range(retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.time()
            r = self.http.get(url, headers=self.headers, timeout=60, **kw)
            if r.status_code in (429, 500, 502, 503) and attempt < retries - 1:
                self._sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")

    def fetch(self, query, since=None, limit=50):
        """Yield normalised documents for ``query`` newer than ``since`` (ISO date or None)."""
        raise NotImplementedError

    def next_watermark(self, docs, previous):
        """Value to persist after a successful run (default: today's date)."""
        from datetime import date
        return date.today().isoformat()
