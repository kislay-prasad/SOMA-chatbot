"""Verification gate: decides whether a record may enter the retrievable store.

Honest scope: no code can certify that a statement is "accepted in every
hospital". This gate enforces *conservative, auditable admission rules*:

* only allow-listed sources are fetched at all;
* retracted / withdrawn items are rejected;
* preprints are never auto-approved for clinical topics;
* ClinVar assertions need criteria + no conflict + adequate review status;
* anything uncertain is QUARANTINED for a named human reviewer (approval queue),
  and only ``approved`` records are ever retrievable.

A hospital can tighten the rules with a policy file (see ``Policy.load``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

APPROVED, QUARANTINED, REJECTED = "approved", "quarantined", "rejected"

# source -> (trust tier, description). A = curated database / guideline,
# B = peer-reviewed literature, C = preprint (not peer reviewed).
SOURCE_TIERS = {
    "clinvar": "A", "ensembl": "A", "gnomad": "A",
    "pubmed": "B", "europepmc": "B", "arxiv": "C",
}
TIER_LABEL = {"A": "curated database", "B": "peer-reviewed literature",
              "C": "preprint, not peer reviewed"}

CLINVAR_OK_STATUS = (
    "reviewed by expert panel", "practice guideline",
    "criteria provided, multiple submitters, no conflicts",
)
RETRACTION_TYPES = ("retracted publication", "retraction of publication",
                    "withdrawn", "retracted")
STRONG_PUBTYPES = ("practice guideline", "guideline", "systematic review",
                   "meta-analysis", "review", "randomized controlled trial",
                   "consensus development conference")


@dataclass
class Policy:
    allowed_sources: set = field(default_factory=lambda: set(SOURCE_TIERS))
    min_year: int = 2018
    auto_approve_preprints_nonclinical: bool = True
    # Optional hospital-specific extras.
    blocked_ids: set = field(default_factory=set)
    require_review_for_tiers: set = field(default_factory=set)

    @classmethod
    def load(cls, path=None):
        p = Path(path) if path else None
        if not p or not p.is_file():
            return cls()
        d = json.loads(p.read_text(encoding="utf-8"))
        base = cls()
        return cls(
            allowed_sources=set(d.get("allowed_sources", base.allowed_sources)),
            min_year=int(d.get("min_year", base.min_year)),
            auto_approve_preprints_nonclinical=bool(
                d.get("auto_approve_preprints_nonclinical", True)),
            blocked_ids=set(d.get("blocked_ids", [])),
            require_review_for_tiers=set(d.get("require_review_for_tiers", [])),
        )


def tier_for(source):
    return SOURCE_TIERS.get(source, "C")


def evaluate(doc, policy=None):
    """Return (status, reason) for a normalised document dict."""
    policy = policy or Policy()
    src = doc.get("source", "")
    if src not in policy.allowed_sources or src not in SOURCE_TIERS:
        return REJECTED, f"source '{src}' is not on the allow-list"
    if doc.get("external_id") in policy.blocked_ids:
        return REJECTED, "blocked by policy"
    if not doc.get("external_id") or not doc.get("url"):
        return REJECTED, "no stable identifier/URL to cite"
    if not (doc.get("text") or "").strip():
        return REJECTED, "empty text"
    meta = doc.get("meta") or {}
    pubtypes = [str(t).lower() for t in meta.get("pub_types", [])]
    if meta.get("retracted") or any(t in RETRACTION_TYPES for t in pubtypes):
        return REJECTED, "retracted or withdrawn"
    year = doc.get("year")
    if src in ("pubmed", "europepmc", "arxiv") and year and year < policy.min_year:
        return REJECTED, f"older than policy minimum year {policy.min_year}"

    tier = tier_for(src)
    if tier in policy.require_review_for_tiers:
        return QUARANTINED, f"tier {tier} requires human review by policy"

    if src == "clinvar":
        status = str(meta.get("review_status", "")).lower().strip()
        if not meta.get("assertion_criteria", True) or "no assertion" in status:
            return REJECTED, "ClinVar record without assertion criteria"
        if "conflict" in status and "no conflicts" not in status:
            return QUARANTINED, "ClinVar conflicting interpretations"
        if status in CLINVAR_OK_STATUS:
            return APPROVED, f"ClinVar review status: {status}"
        return QUARANTINED, f"ClinVar review status too weak: '{status or 'unknown'}'"

    if src in ("pubmed", "europepmc"):
        if meta.get("has_correction"):
            return QUARANTINED, "paper has a published erratum/correction or expression of concern"
        if not (doc.get("title") and (meta.get("journal") or src == "europepmc")):
            return QUARANTINED, "incomplete bibliographic record"
        if meta.get("source_flag") in ("PPR",):  # Europe PMC preprint flag
            return QUARANTINED, "preprint indexed by Europe PMC"
        if any(t in STRONG_PUBTYPES for t in pubtypes):
            return APPROVED, "peer-reviewed; strong publication type"
        if any("case report" in t for t in pubtypes):
            return QUARANTINED, "case report: needs reviewer sign-off"
        return APPROVED, "peer-reviewed journal article"

    if src == "arxiv":
        if doc.get("domain") == "clinical":
            return QUARANTINED, "preprint on a clinical topic: never auto-approved"
        if policy.auto_approve_preprints_nonclinical:
            return APPROVED, "non-clinical preprint (labelled as not peer reviewed)"
        return QUARANTINED, "preprints require review by policy"

    # ensembl / gnomad: curated, versioned databases
    if not meta.get("release"):
        return QUARANTINED, "database record without release/version"
    return APPROVED, f"curated database release {meta['release']}"
