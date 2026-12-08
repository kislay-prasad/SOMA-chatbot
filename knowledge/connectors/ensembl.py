"""Ensembl REST: gene summary (lookup/symbol). Release recorded for provenance."""
from .base import Connector

BASE = "https://rest.ensembl.org"


def gene_doc(d, release):
    sym = d.get("display_name", "")
    text = (f"{sym} ({d.get('id')}) is a {d.get('biotype', 'gene').replace('_', ' ')} on chromosome "
            f"{d.get('seq_region_name')}:{d.get('start')}-{d.get('end')} (strand {d.get('strand')}, "
            f"assembly {d.get('assembly_name')}). {d.get('description') or ''}").strip()
    return {"source": "ensembl", "external_id": d["id"], "title": f"Ensembl gene {sym}", "text": text,
            "url": f"https://www.ensembl.org/Homo_sapiens/Gene/Summary?g={d['id']}", "year": None,
            "domain": "genomic", "meta": {"release": release, "symbol": sym}}


class EnsemblConnector(Connector):
    name = "ensembl"

    def fetch(self, query, since=None, limit=50):
        rel = self._get(BASE + "/info/data", params={"content-type": "application/json"}).json()["releases"][0]
        symbol = query.strip()
        d = self._get(f"{BASE}/lookup/symbol/homo_sapiens/{symbol}",
                      params={"content-type": "application/json"}).json()
        yield gene_doc(d, str(rel))
