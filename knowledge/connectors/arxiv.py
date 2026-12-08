"""arXiv Atom API. Everything from here is a PREPRINT (tier C)."""
import re
import xml.etree.ElementTree as ET

from .base import Connector

NS = {"a": "http://www.w3.org/2005/Atom"}
BASE = "http://export.arxiv.org/api/query"
CLINICAL_HINT = re.compile(r"\b(patient|clinical|diagnos|therap|disease|cancer|variant|pathogenic|"
                           r"genom|mutation|treatment)", re.I)


def parse_arxiv(xml_text, domain=None):
    root = ET.fromstring(xml_text)
    for e in root.findall("a:entry", NS):
        url = (e.findtext("a:id", "", NS) or "").strip()
        aid = re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])
        title = re.sub(r"\s+", " ", e.findtext("a:title", "", NS)).strip()
        summary = re.sub(r"\s+", " ", e.findtext("a:summary", "", NS)).strip()
        pub = e.findtext("a:published", "", NS)
        dom = domain or ("clinical" if CLINICAL_HINT.search(title + " " + summary) else "ai")
        yield {"source": "arxiv", "external_id": aid, "title": title, "text": summary,
               "url": f"https://arxiv.org/abs/{aid}", "year": int(pub[:4]) if pub[:4].isdigit() else None,
               "domain": dom, "meta": {"published": pub, "preprint": True}}


class ArxivConnector(Connector):
    name = "arxiv"
    min_interval = 3.0        # arXiv API guidance: one request per 3 seconds

    def fetch(self, query, since=None, limit=50):
        r = self._get(BASE, params={"search_query": query, "max_results": limit,
                                    "sortBy": "submittedDate", "sortOrder": "descending"})
        for d in parse_arxiv(r.text):
            if since and (d["meta"]["published"] or "")[:10] < since:
                continue
            yield d
