import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knowledge.backfill import _split, backfill_pubmed, ingest_pubmed_files, in_scope, load_scope, month_windows  # noqa: E402
from knowledge.embeddings import HashEmbedder  # noqa: E402
from knowledge.engine import KnowledgeEngine  # noqa: E402


def art(pmid, year, abstract, title="T", types="Journal Article"):
    return (f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><Journal><Title>J</Title><JournalIssue>"
            f"<PubDate><Year>{year}</Year></PubDate></JournalIssue></Journal><ArticleTitle>{title}</ArticleTitle>"
            f"<Abstract><AbstractText>{abstract}</AbstractText></Abstract><PublicationTypeList><PublicationType>{types}"
            f"</PublicationType></PublicationTypeList></Article></MedlineCitation></PubmedArticle>")


def eng():
    return KnowledgeEngine(":memory:", embedder=HashEmbedder())


class FakeConn:
    """Pretends PubMed holds `per_day` records on each calendar day; one search returns <= retmax."""
    def __init__(self, per_day=1, fail_on=None):
        self.per_day, self.fail_on, self.searches = per_day, fail_on, []

    def _days(self, s, e):
        from datetime import date
        a, b = date.fromisoformat(s), date.fromisoformat(e)
        return range(a.toordinal(), b.toordinal() + 1)

    def window_ids(self, q, s, e, retmax):
        if self.fail_on and s.startswith(self.fail_on):
            raise RuntimeError("network down")
        self.searches.append((s, e))
        ids = [f"{d}-{k}" for d in self._days(s, e) for k in range(self.per_day)]
        return len(ids), ids[:retmax]

    def fetch_ids(self, ids):
        for i in ids:
            yield {"source": "pubmed", "external_id": i, "title": "BRCA1", "text": f"BRCA1 variant study {i}.",
                   "url": f"https://pubmed.ncbi.nlm.nih.gov/{i}/", "year": 2020, "domain": "clinical",
                   "meta": {"journal": "J", "pub_types": ["Journal Article"]}}


class TestWindows(unittest.TestCase):
    def test_month_windows(self):
        w = list(month_windows("2023-11-15", "2024-02-10"))
        self.assertEqual(w[0], ("2023-11-01", "2023-11-30")); self.assertEqual(w[-1], ("2024-02-01", "2024-02-29"))
        self.assertEqual(len(w), 4)
        self.assertEqual(len(list(month_windows("2018-01-01", "2026-12-08"))), 108)

    def test_split_covers_range_without_overlap(self):
        a, b = _split("2020-01-01", "2020-01-31")
        self.assertEqual(a[0], "2020-01-01"); self.assertEqual(b[1], "2020-01-31")
        self.assertEqual(a[1] < b[0], True)
        self.assertIsNone(_split("2020-01-01", "2020-01-01"))


class TestBackfill(unittest.TestCase):
    def test_complete_when_window_exceeds_page_limit(self):
        e, c = eng(), FakeConn(per_day=1)
        r = backfill_pubmed(e, "q", "2020-01-01", "2020-02-29", conn=c, retmax=10)
        self.assertEqual(r["windows"], 2); self.assertEqual(e.store.stats()["documents"], 31 + 29)  # nothing cut off
        self.assertGreater(len(c.searches), 2)                                                      # windows were split

    def test_resume_after_failure_skips_finished_months(self):
        e = eng()
        with self.assertRaises(RuntimeError):
            backfill_pubmed(e, "q", "2020-01-01", "2020-03-31", conn=FakeConn(fail_on="2020-03"), retmax=100)
        self.assertEqual(e.store.get_watermark("pubmed", "backfill:2020-01-01|q"), "2020-02-29")
        c = FakeConn()
        r = backfill_pubmed(e, "q", "2020-01-01", "2020-03-31", conn=c, retmax=100)
        self.assertEqual((r["skipped_windows"], r["windows"]), (2, 1))
        self.assertTrue(all(s.startswith("2020-03") for s, _ in c.searches))

    def test_rerun_is_idempotent(self):
        e = eng(); backfill_pubmed(e, "q", "2020-01-01", "2020-01-31", conn=FakeConn(), retmax=100)
        n = e.store.stats()["documents"]
        e.store.set_watermark("pubmed", "backfill:2020-01-01|q", "")      # force re-fetch
        r = backfill_pubmed(e, "q", "2020-01-01", "2020-01-31", conn=FakeConn(), retmax=100)
        self.assertEqual(e.store.stats()["documents"], n); self.assertEqual(r["added"], 0)


class TestBulkFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        xml = ("<PubmedArticleSet>" + art(1, 2021, "BRCA1 pathogenic variant study.") +
               art(2, 2016, "BRCA1 old paper.") + art(3, 2022, "Unrelated knitting patterns.") +
               art(4, 2023, "Genome sequencing of rare disease.", types="Retracted Publication") +
               art(5, 2024, "Deep learning for variant effect prediction.", types="Review") + "</PubmedArticleSet>")
        self.f = self.dir / "pubmed26n0001.xml.gz"
        with gzip.open(self.f, "wb") as g:
            g.write(xml.encode())

    def tearDown(self):
        self.tmp.cleanup()

    def test_scope_year_and_trust_gate(self):
        e = eng(); r = ingest_pubmed_files(e, [self.f])
        self.assertEqual((r["seen"], r["in_scope"]), (5, 3))     # old + off-topic dropped before embedding
        self.assertEqual((r["approved"], r["rejected"]), (2, 1))  # retracted rejected by the gate
        self.assertEqual(sorted(d["external_id"] for d in e.store.list_status("rejected")), ["4"])
        self.assertTrue(e.search("BRCA1 pathogenic variant")["citations"])

    def test_resumable_per_file(self):
        e = eng(); ingest_pubmed_files(e, [self.f])
        r = ingest_pubmed_files(e, [self.f]); self.assertEqual((r["files"], r["skipped_files"]), (0, 1))

    def test_in_scope_word_start(self):
        t, y = load_scope()
        self.assertTrue(in_scope({"title": "x", "text": "Whole genomic study", "year": 2020}, t, y))
        self.assertFalse(in_scope({"title": "x", "text": "Nothing here", "year": 2020}, t, y))
        self.assertFalse(in_scope({"title": "x", "text": "BRCA1", "year": 2017}, t, y))


if __name__ == "__main__":
    unittest.main()
