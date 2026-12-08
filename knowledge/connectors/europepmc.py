"""Europe PMC REST search (JSON, core result type includes abstracts)."""
from .base import Connector

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def parse_europepmc(payload):
    for r in payload.get("resultList", {}).get("result", []):
        ext = r.get("pmid") or r.get("id")
        src = r.get("source", "MED")
        abstract = r.get("abstractText") or ""
        year = int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else None
        types = (r.get("pubTypeList") or {}).get("pubType", [])
        yield {
            "source": "europepmc", "external_id": f"{src}:{ext}", "title": (r.get("title") or "").rstrip("."),
            "text": abstract, "year": year, "domain": "clinical",
            "url": f"https://europepmc.org/article/{src}/{ext}",
            "meta": {"journal": (r.get("journalTitle") or ""), "pub_types": types,
                     "source_flag": src, "doi": r.get("doi", ""),
                     "retracted": any("retract" in t.lower() for t in types)},
        }


class EuropePMCConnector(Connector):
    name = "europepmc"

    def fetch(self, query, since=None, limit=50):
        q = query + (f" AND FIRST_PDATE:[{since} TO 3000-12-31]" if since else "")
        r = self._get(BASE, params={"query": q, "format": "json", "resultType": "core",
                                    "pageSize": limit, "sort": "P_PDATE_D desc"})
        yield from parse_europepmc(r.json())
