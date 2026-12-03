import sqlite3
import sys
import json

DB_PATH = (
    r"C:\Users\kisla\GEPER_data\clinvar_snapshots"
    r"\clinvar_vcv_2026-11__c6a93c0adca23d1c"
    r"\clinvar_snapshot.sqlite"
)


def get_connection():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def format_variation(conn, variation):
    vid = variation["variation_id"]
    genes = conn.execute("""
        SELECT DISTINCT symbol, full_name FROM gene
        WHERE variation_id = ? LIMIT 10
    """, (vid,)).fetchall()
    classifications = conn.execute("""
        SELECT description, review_status, date_last_evaluated
        FROM classification WHERE variation_id = ? LIMIT 3
    """, (vid,)).fetchall()
    hgvs = conn.execute("""
        SELECT type, assembly, nuc_expression, prot_expression
        FROM hgvs WHERE variation_id = ? LIMIT 20
    """, (vid,)).fetchall()
    return {
        "accession": variation["accession"],
        "variation_name": variation["variation_name"],
        "genes": [dict(row) for row in genes],
        "classifications": [dict(row) for row in classifications],
        "hgvs": [dict(row) for row in hgvs]
    }


def search_local_clinvar(query, limit=10):
    conn = get_connection()
    try:
        query = query.strip()
        if query.upper().startswith("VCV"):
            variations = conn.execute("""
                SELECT variation_id, accession, variation_name FROM variation
                WHERE accession = ? LIMIT ?
            """, (query.upper(), limit)).fetchall()
        else:
            variations = conn.execute("""
                SELECT DISTINCT v.variation_id, v.accession, v.variation_name
                FROM gene g JOIN variation v ON v.variation_id = g.variation_id
                WHERE UPPER(g.symbol) = UPPER(?)
                ORDER BY v.accession LIMIT ?
            """, (query, limit)).fetchall()
        results = [format_variation(conn, variation) for variation in variations]
        return {"source": "Local ClinVar SQLite snapshot", "query": query,
                "result_count": len(results), "results": results}
    finally:
        conn.close()


def search_local_clinvar_variant(gene, hgvs, protein_change=None, limit=10):
    """Search for a specific variant using gene and coding HGVS.
    Optionally require a matching protein change. Does not return unrelated variants from the same gene.
    """
    conn = get_connection()
    try:
        gene = gene.strip().upper()
        hgvs = hgvs.strip()
        if not gene or not hgvs:
            return {"error": "Gene and coding HGVS are required.", "result_count": 0, "results": []}
        sql = """
            SELECT DISTINCT v.variation_id, v.accession, v.variation_name
            FROM variation v JOIN gene g ON g.variation_id = v.variation_id
            WHERE UPPER(g.symbol) = ?
              AND EXISTS (
                  SELECT 1 FROM hgvs h WHERE h.variation_id = v.variation_id
                    AND h.type = 'coding' AND h.nuc_expression LIKE ?
              )
        """
        params = [gene, f"%{hgvs}%"]
        if protein_change:
            sql += """
              AND EXISTS (
                  SELECT 1 FROM hgvs h WHERE h.variation_id = v.variation_id
                    AND h.type = 'coding' AND h.prot_expression LIKE ?
              )
            """
            params.append(f"%{protein_change.strip()}%")
        sql += " ORDER BY v.accession LIMIT ?"
        params.append(limit)
        variations = conn.execute(sql, params).fetchall()
        results = [format_variation(conn, variation) for variation in variations]
        return {
            "source": "Local ClinVar SQLite snapshot", "search_type": "exact_variant",
            "query": {"gene": gene, "hgvs": hgvs, "protein_change": protein_change},
            "result_count": len(results), "results": results
        }
    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:\npython local_clinvar_tool.py <VCV accession or gene>\npython local_clinvar_tool.py variant <gene> <HGVS> [protein]")
        sys.exit(1)
    if sys.argv[1].lower() == "variant":
        if len(sys.argv) < 4:
            print("Provide gene and coding HGVS.")
            sys.exit(1)
        gene, hgvs = sys.argv[2], sys.argv[3]
        protein = sys.argv[4] if len(sys.argv) > 4 else None
        result = search_local_clinvar_variant(gene, hgvs, protein)
    else:
        result = search_local_clinvar(" ".join(sys.argv[1:]))
    print(json.dumps(result, indent=2))
