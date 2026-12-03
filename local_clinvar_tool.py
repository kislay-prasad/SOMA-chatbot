"""Read-only search against a locally downloaded ClinVar SQLite snapshot.

Configure the database location with SOMA_CLINVAR_DB. If unset, the tool
looks for data/clinvar_snapshot.sqlite beside this file.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "clinvar_snapshot.sqlite"


def get_db_path():
    configured = os.environ.get("SOMA_CLINVAR_DB", "").strip()
    return Path(configured).expanduser() if configured else DEFAULT_DB_PATH


def get_connection():
    db_path = get_db_path()
    if not db_path.is_file():
        raise FileNotFoundError(
            "Local ClinVar SQLite snapshot not found. Set SOMA_CLINVAR_DB "
            "to the full path of clinvar_snapshot.sqlite, or place the file at "
            f"'{DEFAULT_DB_PATH}'. The database is not included in this repository."
        )
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def format_variation(conn, variation):
    vid = variation["variation_id"]
    genes = conn.execute(
        "SELECT DISTINCT symbol, full_name FROM gene WHERE variation_id = ? LIMIT 10",
        (vid,),
    ).fetchall()
    classifications = conn.execute(
        "SELECT description, review_status, date_last_evaluated "
        "FROM classification WHERE variation_id = ? LIMIT 3",
        (vid,),
    ).fetchall()
    hgvs = conn.execute(
        "SELECT type, assembly, nuc_expression, prot_expression "
        "FROM hgvs WHERE variation_id = ? LIMIT 20",
        (vid,),
    ).fetchall()
    return {
        "accession": variation["accession"],
        "variation_name": variation["variation_name"],
        "genes": [dict(row) for row in genes],
        "classifications": [dict(row) for row in classifications],
        "hgvs": [dict(row) for row in hgvs],
    }


def search_local_clinvar(query, limit=10):
    conn = get_connection()
    try:
        query = query.strip()
        if query.upper().startswith("VCV"):
            variations = conn.execute(
                "SELECT variation_id, accession, variation_name FROM variation "
                "WHERE accession = ? LIMIT ?",
                (query.upper(), limit),
            ).fetchall()
        else:
            variations = conn.execute(
                "SELECT DISTINCT v.variation_id, v.accession, v.variation_name "
                "FROM gene g JOIN variation v ON v.variation_id = g.variation_id "
                "WHERE UPPER(g.symbol) = UPPER(?) ORDER BY v.accession LIMIT ?",
                (query, limit),
            ).fetchall()
        results = [format_variation(conn, variation) for variation in variations]
        return {
            "source": "Local ClinVar SQLite snapshot",
            "query": query,
            "result_count": len(results),
            "results": results,
        }
    finally:
        conn.close()


def search_local_clinvar_variant(gene, hgvs, protein_change=None, limit=10):
    """Find variants matching gene and coding HGVS, optionally protein HGVS."""
    gene = (gene or "").strip().upper()
    hgvs = (hgvs or "").strip()
    if not gene or not hgvs:
        return {"error": "Gene and coding HGVS are required.", "result_count": 0, "results": []}

    conn = get_connection()
    try:
        sql = """
            SELECT DISTINCT v.variation_id, v.accession, v.variation_name
            FROM variation v
            JOIN gene g ON g.variation_id = v.variation_id
            WHERE UPPER(g.symbol) = ?
              AND EXISTS (
                  SELECT 1 FROM hgvs h
                  WHERE h.variation_id = v.variation_id
                    AND h.type = 'coding' AND h.nuc_expression LIKE ?
              )
        """
        params = [gene, f"%{hgvs}%"]
        if protein_change:
            sql += """
              AND EXISTS (
                  SELECT 1 FROM hgvs h
                  WHERE h.variation_id = v.variation_id
                    AND h.type = 'coding' AND h.prot_expression LIKE ?
              )
            """
            params.append(f"%{protein_change.strip()}%")
        sql += " ORDER BY v.accession LIMIT ?"
        params.append(limit)
        variations = conn.execute(sql, params).fetchall()
        results = [format_variation(conn, variation) for variation in variations]
        return {
            "source": "Local ClinVar SQLite snapshot",
            "search_type": "exact_variant",
            "query": {"gene": gene, "hgvs": hgvs, "protein_change": protein_change},
            "result_count": len(results),
            "results": results,
        }
    finally:
        conn.close()


def main():
    if len(sys.argv) < 2:
        print(
            "Usage:\\n"
            "  python local_clinvar_tool.py <VCV accession or gene>\\n"
            "  python local_clinvar_tool.py variant <gene> <HGVS> [protein]"
        )
        return 1
    try:
        if sys.argv[1].lower() == "variant":
            if len(sys.argv) < 4:
                print("Provide gene and coding HGVS.")
                return 1
            protein = sys.argv[4] if len(sys.argv) > 4 else None
            result = search_local_clinvar_variant(sys.argv[2], sys.argv[3], protein)
        else:
            result = search_local_clinvar(" ".join(sys.argv[1:]))
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, sqlite3.Error) as error:
        print(json.dumps({"source": "Local ClinVar SQLite snapshot", "error": str(error)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
