"""gnomAD GraphQL: gene-level constraint metrics (pLI, LOEUF, missense Z)."""
import json

from .base import Connector

URL = "https://gnomad.broadinstitute.org/api"
QUERY = """query($s:String!){gene(gene_symbol:$s,reference_genome:GRCh38){
 gene_id symbol name gnomad_constraint{pLI oe_lof_upper mis_z lof_z exp_lof obs_lof}}}"""
RELEASE = "gnomAD v4 (GRCh38)"


def gene_doc(g):
    c = g.get("gnomad_constraint") or {}
    if not c:
        return None
    text = (f"gnomAD constraint for {g['symbol']} ({g.get('name', '')}): pLI={c.get('pLI')}, "
            f"LOEUF (oe_lof_upper)={c.get('oe_lof_upper')}, missense Z={c.get('mis_z')}, "
            f"observed/expected LoF={c.get('obs_lof')}/{c.get('exp_lof')}.")
    return {"source": "gnomad", "external_id": g["gene_id"], "title": f"gnomAD constraint {g['symbol']}",
            "text": text, "url": f"https://gnomad.broadinstitute.org/gene/{g['gene_id']}",
            "year": None, "domain": "genomic", "meta": {"release": RELEASE, "symbol": g["symbol"]}}


class GnomadConnector(Connector):
    name = "gnomad"

    def fetch(self, query, since=None, limit=50):
        for attempt in range(1):
            self._sleep(0)
            r = self.http.post(URL, json={"query": QUERY, "variables": {"s": query.strip().upper()}},
                               headers=self.headers, timeout=30)
            r.raise_for_status()
            g = (r.json().get("data") or {}).get("gene")
            d = gene_doc(g) if g else None
            if d:
                yield d
