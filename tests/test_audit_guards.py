import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knowledge.embeddings import HashEmbedder  # noqa: E402
from knowledge.engine import KnowledgeEngine  # noqa: E402
from knowledge.updater import run_update  # noqa: E402


def doc(src, eid, text, doi="10.1/abc", pt=("Journal Article",), year=2024):
    return {"source": src, "external_id": eid, "title": "BRCA1 study", "text": text, "url": "https://x/" + eid,
            "year": year, "domain": "clinical", "meta": {"journal": "J", "doi": doi, "pub_types": list(pt)}}


class Conn:
    def __init__(self, docs): self.docs = docs
    def fetch(self, q, since=None, limit=50): return iter(self.docs)
    def next_watermark(self, d, p): return "2026-01-01"


class TestGuards(unittest.TestCase):
    def eng(self): return KnowledgeEngine(":memory:", embedder=HashEmbedder())

    def test_same_paper_from_two_sources_stored_once(self):
        e = self.eng()
        r = e.ingest([doc("pubmed", "1", "BRCA1 variant cohort."), doc("europepmc", "MED:1", "BRCA1 variant cohort.")])
        self.assertEqual(r.get("duplicate"), 1); self.assertEqual(e.store.stats()["documents"], 1)

    def test_off_topic_dropped_by_topic_filter(self):
        e = self.eng()
        on, off = doc("pubmed", "1", "A BRCA1 variant study.", doi="a"), doc("pubmed", "2", "Hepatitis C testing gaps.", doi="b")
        off["title"] = "Hepatitis"
        rep = run_update(e, [{"source": "pubmed", "query": "q", "require_any": ["variant", "brca"]}],
                         connectors={"pubmed": Conn([on, off])})
        self.assertEqual(rep[0]["off_topic_skipped"], 1); self.assertEqual(e.store.stats()["documents"], 1)

    def test_design_and_year_shown_so_conflicts_are_visible(self):
        e = self.eng()
        e.ingest([doc("pubmed", "1", "BRCA1 variant raises risk in a small cohort.", doi="a", year=2019),
                  doc("pubmed", "2", "BRCA1 variant showed no association in a meta-analysis.", doi="b",
                      pt=("Meta-Analysis",), year=2025)])
        ctx = e.search("BRCA1 variant risk association")["context"]
        self.assertIn("Meta-Analysis", ctx); self.assertIn("2019", ctx); self.assertIn("2025", ctx)

    def test_paper_with_erratum_is_held(self):
        from knowledge import trust
        d = doc("pubmed", "9", "BRCA1 study."); d["meta"]["has_correction"] = True
        self.assertEqual(trust.evaluate(d)[0], "quarantined")
        from knowledge.connectors.pubmed import parse_pubmed_xml
        x = ("<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>5</PMID><CommentsCorrectionsList>"
             "<CommentsCorrections RefType=\"ErratumIn\"/></CommentsCorrectionsList><Article><Journal><Title>J</Title>"
             "<JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal><ArticleTitle>T</ArticleTitle>"
             "<Abstract><AbstractText>a</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>")
        self.assertTrue(list(parse_pubmed_xml(x))[0]["meta"]["has_correction"])

    def test_prompt_has_conflict_rule(self):
        import os; os.environ.setdefault("SOMA_MEMORY_DB", "/tmp/x_mem.sqlite")
        import soma_agent
        self.assertIn("evidence is mixed", soma_agent.SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
