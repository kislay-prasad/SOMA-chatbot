"""ClinVar from SOMA's existing local SQLite snapshot (read-only, no network)."""
import os
import sqlite3
from pathlib import Path

from .base import Connector


class ClinVarLocalConnector(Connector):
    name = "clinvar"

    def __init__(self, db_path=None, **kw):
        kw.setdefault("http", object())
        super().__init__(**kw)
        self.db_path = Path(db_path or os.environ.get("SOMA_CLINVAR_DB", "") or
                            Path(__file__).resolve().parents[2] / "data" / "clinvar_snapshot.sqlite")

    def fetch(self, query, since=None, limit=50):
        if not self.db_path.is_file():
            raise FileNotFoundError(f"ClinVar snapshot not found: {self.db_path}")
        conn = sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            vars_ = conn.execute(
                "SELECT DISTINCT v.variation_id, v.accession, v.variation_name FROM gene g "
                "JOIN variation v ON v.variation_id=g.variation_id WHERE UPPER(g.symbol)=UPPER(?) "
                "ORDER BY v.accession LIMIT ?", (query.strip(), limit)).fetchall()
            for v in vars_:
                cl = conn.execute(
                    "SELECT description, review_status, date_last_evaluated FROM classification "
                    "WHERE variation_id=? ORDER BY date_last_evaluated DESC LIMIT 1",
                    (v["variation_id"],)).fetchone()
                if not cl:
                    continue
                if since and (cl["date_last_evaluated"] or "") < since:
                    continue
                text = (f"ClinVar {v['accession']} ({v['variation_name']}) in {query.upper()}: classified "
                        f"'{cl['description']}' (review status: {cl['review_status']}; last evaluated "
                        f"{cl['date_last_evaluated']}).")
                rs = (cl["review_status"] or "").lower()
                yield {"source": "clinvar", "external_id": v["accession"], "title": v["variation_name"] or v["accession"],
                       "text": text, "url": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{v['variation_id']}/",
                       "year": None, "domain": "genomic",
                       "meta": {"review_status": rs, "classification": cl["description"],
                                "release": "local snapshot", "assertion_criteria": "no assertion" not in rs}}
        finally:
            conn.close()
