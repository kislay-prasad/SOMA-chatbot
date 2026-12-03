def validate_variant(record, expected):
    """Compare a ClinVar record with expected details; missing information is NOT VERIFIED."""
    checks = {}
    accession = record.get("accession", "")
    title = record.get("title", "")
    genes = record.get("gene", [])
    protein = record.get("protein_change", "")
    if isinstance(genes, str):
        genes = [genes]
    checks["ClinVar accession"] = accession.upper() == expected["accession"].upper()
    checks["Gene"] = expected["gene"].upper() in [g.upper() for g in genes] if expected.get("gene") else None
    checks["Transcript"] = expected["transcript"] in title if expected.get("transcript") else None
    checks["HGVS DNA change"] = expected["hgvs"] in title if expected.get("hgvs") else None
    checks["Protein change"] = expected["protein_change"] in protein if expected.get("protein_change") else None
    verified = [v for v in checks.values() if v is True]
    mismatches = [k for k, v in checks.items() if v is False]
    unverified = [k for k, v in checks.items() if v is None]
    if mismatches:
        status = "MISMATCH — DO NOT PROCEED"
    elif unverified:
        status = "PARTIALLY VERIFIED — MORE INFORMATION NEEDED"
    else:
        status = "IDENTITY CHECK PASSED"
    return {"status": status, "checks": checks, "verified_count": len(verified),
            "mismatches": mismatches, "unverified": unverified}
