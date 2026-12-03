"""Conservative identity checks for records returned by the ClinVar tools.

A missing field is reported as unverified; it is never treated as a match.
"""


def _normalise(value):
    if value is None:
        return ""
    return str(value).strip().casefold()


def _contains_check(actual, expected):
    """Return True/False when both values exist, otherwise None."""
    actual_text = _normalise(actual)
    expected_text = _normalise(expected)
    if not actual_text or not expected_text:
        return None
    return expected_text in actual_text


def validate_variant(record, expected):
    """Compare available ClinVar identity fields with expected values.

    Returns True/False/None per check: None means NOT VERIFIED because one
    or both sides did not provide the required information.
    """
    record = record or {}
    expected = expected or {}
    checks = {}

    actual_accession = _normalise(record.get("accession"))
    expected_accession = _normalise(expected.get("accession"))
    checks["ClinVar accession"] = (
        actual_accession == expected_accession
        if actual_accession and expected_accession else None
    )

    actual_genes = record.get("gene") or []
    if isinstance(actual_genes, str):
        actual_genes = [actual_genes]
    actual_gene_names = {_normalise(g) for g in actual_genes if _normalise(g)}
    expected_gene = _normalise(expected.get("gene"))
    checks["Gene"] = (
        expected_gene in actual_gene_names
        if expected_gene and actual_gene_names else None
    )

    title = record.get("title")
    checks["Transcript"] = _contains_check(title, expected.get("transcript"))
    checks["HGVS DNA change"] = _contains_check(title, expected.get("hgvs"))
    checks["Protein change"] = _contains_check(
        record.get("protein_change"), expected.get("protein_change")
    )

    verified = [name for name, value in checks.items() if value is True]
    mismatches = [name for name, value in checks.items() if value is False]
    unverified = [name for name, value in checks.items() if value is None]

    if mismatches:
        status = "MISMATCH — DO NOT PROCEED"
    elif unverified:
        status = "PARTIALLY VERIFIED — MORE INFORMATION NEEDED"
    else:
        status = "IDENTITY CHECK PASSED"

    return {
        "status": status,
        "checks": checks,
        "verified_count": len(verified),
        "mismatches": mismatches,
        "unverified": unverified,
    }
