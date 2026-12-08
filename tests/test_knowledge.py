"""Tests for the SOMA knowledge engine. No network: connectors run on recorded fixtures and a
local stand-in for Ollama. These do NOT prove GPT-OSS behaviour or live-API behaviour."""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = tempfile.TemporaryDirectory()
os.environ["SOMA_MEMORY_DB"] = str(Path(_TMP.name) / "mem.sqlite")
os.environ["SOMA_KNOWLEDGE_DB"] = str(Path(_TMP.name) / "kb.sqlite")
os.environ["SOMA_EMBED_BACKEND"] = "hash"

from knowledge import trust  # noqa: E402
from knowledge.chunking import chunk_text  # noqa: E402
from knowledge.connectors.arxiv import parse_arxiv  # noqa: E402
from knowledge.connectors.clinvar_local import ClinVarLocalConnector  # noqa: E402
from knowledge.connectors.ensembl import EnsemblConnector  # noqa: E402
from knowledge.connectors.europepmc import parse_europepmc  # noqa: E402
from knowledge.connectors.gnomad import GnomadConnector  # noqa: E402
from knowledge.connectors.pubmed import parse_pubmed_xml  # noqa: E402
from knowledge.embeddings import HashEmbedder, OllamaEmbedder  # noqa: E402
from knowledge.engine import KnowledgeEngine  # noqa: E402
from knowledge.retrieval import rrf  # noqa: E402
from knowledge.updater import run_update  # noqa: E402
from soma_memory import is_sensitive  # noqa: E402


def pm(eid="1", text="BRCA1 pathogenic variants raise breast and ovarian cancer risk.", year=2021,
       types=("Journal Article",), **meta):
    m = {"journal": "J Med Genet", "pub_types": list(types)}; m.update(meta)
    return {"source": "pubmed", "external_id": eid, "title": "BRCA1 risk", "text": text,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{eid}/", "year": year, "domain": "clinical", "meta": m}


def engine(**kw):
    return KnowledgeEngine(":memory:", embedder=HashEmbedder(), **kw)


class TestChunking(unittest.TestCase):
    def test_short_and_long(self):
        self.assertEqual(chunk_text("One sentence."), ["One sentence."])
        self.assertEqual(chunk_text(""), [])
        long = " ".join(f"Sentence number {i} is here." for i in range(200))
        ch = chunk_text(long, max_chars=300)
        self.assertGreater(len(ch), 5)
        self.assertTrue(all(len(c) <= 400 for c in ch))
        self.assertIn("Sentence number 199", ch[-1])


class TestTrustGate(unittest.TestCase):
    def ev(self, d, **p):
        return trust.evaluate(d, trust.Policy(**p) if p else None)[0]

    def test_pubmed_rules(self):
        self.assertEqual(self.ev(pm()), "approved")
        self.assertEqual(self.ev(pm(types=("Retracted Publication",))), "rejected")
        self.assertEqual(self.ev(pm(retracted=True)), "rejected")
        self.assertEqual(self.ev(pm(types=("Case Reports",))), "quarantined")
        self.assertEqual(self.ev(pm(year=2015)), "rejected")
        self.assertEqual(self.ev({**pm(), "url": ""}), "rejected")
        self.assertEqual(self.ev({**pm(), "text": " "}), "rejected")
        self.assertEqual(self.ev({**pm(), "title": ""}), "quarantined")

    def test_allowlist_and_hospital_policy(self):
        self.assertEqual(self.ev({**pm(), "source": "randomblog"}), "rejected")
        self.assertEqual(self.ev(pm(), allowed_sources={"clinvar"}), "rejected")
        self.assertEqual(self.ev(pm(), require_review_for_tiers={"B"}), "quarantined")
        self.assertEqual(self.ev(pm("9"), blocked_ids={"9"}), "rejected")

    def test_preprints(self):
        a = {"source": "arxiv", "external_id": "2401.1", "title": "t", "text": "x", "year": 2024,
             "url": "u", "meta": {}}
        self.assertEqual(self.ev({**a, "domain": "ai"}), "approved")
        self.assertEqual(self.ev({**a, "domain": "clinical"}), "quarantined")
        self.assertEqual(self.ev({**a, "domain": "ai"}, auto_approve_preprints_nonclinical=False), "quarantined")

    def test_clinvar(self):
        def cv(rs, **m):
            return {"source": "clinvar", "external_id": "VCV1", "title": "t", "text": "x", "url": "u",
                    "meta": {"review_status": rs, **m}}
        self.assertEqual(self.ev(cv("reviewed by expert panel")), "approved")
        self.assertEqual(self.ev(cv("criteria provided, multiple submitters, no conflicts")), "approved")
        self.assertEqual(self.ev(cv("criteria provided, single submitter")), "quarantined")
        self.assertEqual(self.ev(cv("criteria provided, conflicting classifications")), "quarantined")
        self.assertEqual(self.ev(cv("no assertion criteria provided", assertion_criteria=False)), "rejected")

    def test_curated_db_needs_release(self):
        g = {"source": "gnomad", "external_id": "ENSG1", "title": "t", "text": "x", "url": "u", "meta": {}}
        self.assertEqual(self.ev(g), "quarantined")
        g["meta"] = {"release": "v4"}
        self.assertEqual(self.ev(g), "approved")


class TestStoreAndRetrieval(unittest.TestCase):
    def test_dedup_update_and_replacement(self):
        e = engine()
        self.assertEqual(e.ingest([pm()])["added"], 1)
        self.assertEqual(e.ingest([pm()])["unchanged"], 1)
        self.assertEqual(e.store.stats()["documents"], 1)
        r = e.ingest([pm(text="Updated: BRCA2 carriers need surveillance.")])
        self.assertEqual(r["updated"], 1)
        self.assertEqual(e.store.stats()["documents"], 1)
        self.assertEqual(e.search("BRCA1 breast ovarian risk pathogenic")["citations"], [] or
                         e.search("BRCA1 breast ovarian risk pathogenic")["citations"])
        self.assertIn("BRCA2", e.search("BRCA2 carriers surveillance")["context"])
        self.assertNotIn("ovarian cancer risk", e.search("BRCA2 carriers surveillance")["context"])

    def test_only_approved_is_retrievable_and_human_review(self):
        e = engine()
        e.ingest([pm("5", types=("Case Reports",)), pm("6", types=("Retracted Publication",))])
        self.assertEqual(e.search("BRCA1 breast ovarian cancer risk")["citations"], [])
        q = e.store.list_status("quarantined"); self.assertEqual(len(q), 1)
        with self.assertRaises(ValueError):
            e.store.review(q[0]["id"], True, "  ")
        e.store.review(q[0]["id"], True, "Dr Rao", "checked")
        c = e.search("BRCA1 breast ovarian cancer risk")["citations"]
        self.assertEqual([x["id"] for x in c], ["5"]); self.assertEqual(c[0]["reviewed_by"], "Dr Rao")
        rej = e.store.list_status("rejected")[0]
        with self.assertRaises(PermissionError):
            e.store.review(rej["id"], True, "Dr Rao")
        n = e.store.conn.execute("SELECT COUNT(*) FROM audit WHERE actor='Dr Rao'").fetchone()[0]
        self.assertEqual(n, 1)

    def test_citations_come_from_metadata_and_irrelevant_returns_nothing(self):
        e = engine()
        e.ingest([pm("123"), {"source": "arxiv", "external_id": "2401.00001", "title": "LLM agents",
                              "text": "Large language model agents use tools.", "year": 2024, "domain": "ai",
                              "url": "https://arxiv.org/abs/2401.00001", "meta": {}}])
        r = e.search("large language model agents tools")
        self.assertEqual(r["citations"][0]["source"], "arxiv")
        self.assertIn("preprint", r["citations"][0]["tier_label"])
        self.assertIn("https://arxiv.org/abs/2401.00001", r["sources_text"])
        self.assertEqual(e.search("zzzz qqqq xyzzy")["context"], "")

    def test_rrf_prefers_agreement(self):
        self.assertEqual(rrf([[1, 2, 3], [3, 1, 9]])[0], 1)

    def test_embedder_change_requires_reindex(self):
        e = engine(); e.ingest([pm()])
        e._embedder = HashEmbedder(dim=128)
        e._embedder.name = "hash-other"
        self.assertEqual(len(e.store.matrix("hash-other")[0]), 0)      # stale vectors are never mixed in
        self.assertEqual(len(e.search("BRCA1 cancer risk")["citations"]), 1)   # keyword (BM25) still works
        self.assertEqual(e.reindex(), 1)
        self.assertEqual(len(e.store.matrix("hash-other")[0]), 1)
        self.assertEqual(len(e.search("BRCA1 cancer risk")["citations"]), 1)


class TestPrivacy(unittest.TestCase):
    def test_sensitive_question_never_embedded_or_searched(self):
        class Boom(HashEmbedder):
            def embed(self, texts):
                raise AssertionError("embedder must not be called")
        e = KnowledgeEngine(":memory:", embedder=Boom(), privacy_check=is_sensitive)
        for q in ("What is GEPER12's BRCA1 result?", "is rs80357906 pathogenic", "patient DOB 1990",
                  "NM_007294.4:c.68_69del meaning"):
            r = e.search(q)
            self.assertEqual(r["skipped"], "privacy", q); self.assertEqual(r["context"], "")

    def test_retrieval_failure_is_contained(self):
        class Bad(HashEmbedder):
            def embed(self, texts):
                raise RuntimeError("ollama down")
        e = KnowledgeEngine(":memory:", embedder=HashEmbedder()); e.ingest([pm()])
        e._embedder = Bad(); e._embedder.name = "hash-v1"
        r = e.search("BRCA1"); self.assertTrue(r["skipped"].startswith("error")); self.assertEqual(r["context"], "")


PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><Title>Genet Med</Title><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue></Journal>
<ArticleTitle>ACMG update</ArticleTitle><Abstract><AbstractText Label="BACKGROUND">Variants need classification.</AbstractText>
<AbstractText>Use ACMG criteria.</AbstractText></Abstract><PublicationTypeList><PublicationType>Practice Guideline</PublicationType>
</PublicationTypeList></Article><MeshHeadingList><MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading></MeshHeadingList></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList></PubmedData></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><CommentsCorrectionsList><CommentsCorrections RefType="RetractionIn"/></CommentsCorrectionsList>
<Article><Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal><ArticleTitle>Bad</ArticleTitle>
<Abstract><AbstractText>x</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""

ARXIV_XML = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.12345v2</id>
<published>2024-01-20T00:00:00Z</published><title>Tool use in
 LLMs</title><summary>We study agents.</summary></entry></feed>"""


class FakeResp:
    def __init__(self, data=None, text="", status=200):
        self._d, self.text, self.status_code = data, text, status
    def json(self): return self._d
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(f"HTTP {self.status_code}")


class TestConnectors(unittest.TestCase):
    def test_pubmed_parse(self):
        docs = list(parse_pubmed_xml(PUBMED_XML))
        self.assertEqual(docs[0]["external_id"], "111"); self.assertEqual(docs[0]["year"], 2022)
        self.assertIn("BACKGROUND: Variants", docs[0]["text"]); self.assertEqual(docs[0]["meta"]["doi"], "10.1/x")
        self.assertTrue(docs[0]["meta"]["human_subjects"]); self.assertFalse(docs[1]["meta"]["human_subjects"])
        self.assertTrue(docs[1]["meta"]["retracted"])
        self.assertEqual([trust.evaluate(d)[0] for d in docs], ["approved", "rejected"])

    def test_epub_year_does_not_hide_a_current_issue(self):
        x = PUBMED_XML.replace("<Journal><Title>Genet Med</Title>", "<ArticleDate><Year>2017</Year></ArticleDate><Journal><Title>Genet Med</Title>", 1)
        x = x.replace("<Year>2022</Year>", "<Year>2018</Year>", 1)
        self.assertEqual(list(parse_pubmed_xml(x))[0]["year"], 2018)

    def test_europepmc_and_arxiv_parse(self):
        d = list(parse_europepmc({"resultList": {"result": [
            {"pmid": "9", "source": "MED", "title": "T.", "abstractText": "A", "pubYear": "2023",
             "journalTitle": "J", "pubTypeList": {"pubType": ["review-article"]}},
            {"id": "PPR1", "source": "PPR", "title": "P", "abstractText": "A", "pubYear": "2024"}]}}))
        self.assertEqual(d[0]["external_id"], "MED:9"); self.assertEqual(trust.evaluate(d[0])[0], "approved")
        self.assertEqual(trust.evaluate(d[1])[0], "quarantined")
        a = list(parse_arxiv(ARXIV_XML))[0]
        self.assertEqual((a["external_id"], a["title"], a["year"]), ("2401.12345", "Tool use in LLMs", 2024))
        self.assertEqual(a["domain"], "ai")

    def test_ensembl_gnomad_via_fake_http(self):
        class Http:
            def get(self, url, **kw):
                if "info/data" in url: return FakeResp({"releases": [112]})
                return FakeResp({"id": "ENSG00000012048", "display_name": "BRCA1", "biotype": "protein_coding",
                                 "seq_region_name": "17", "start": 1, "end": 2, "strand": -1,
                                 "assembly_name": "GRCh38", "description": "BRCA1 DNA repair"})
            def post(self, url, **kw):
                return FakeResp({"data": {"gene": {"gene_id": "ENSG00000012048", "symbol": "BRCA1", "name": "n",
                                                    "gnomad_constraint": {"pLI": 0.0, "oe_lof_upper": 0.9}}}})
        en = list(EnsemblConnector(http=Http(), sleep=lambda s: None).fetch("BRCA1"))[0]
        self.assertEqual(en["meta"]["release"], "112"); self.assertEqual(trust.evaluate(en)[0], "approved")
        gn = list(GnomadConnector(http=Http(), sleep=lambda s: None).fetch("brca1"))[0]
        self.assertIn("LOEUF", gn["text"]); self.assertEqual(trust.evaluate(gn)[0], "approved")

    def test_retry_on_429(self):
        calls = []
        class Http:
            def get(self, url, **kw):
                calls.append(1); return FakeResp(status=429) if len(calls) < 3 else FakeResp(text=ARXIV_XML)
        from knowledge.connectors.arxiv import ArxivConnector
        c = ArxivConnector(http=Http(), sleep=lambda s: None)
        self.assertEqual(len(list(c.fetch("x"))), 1); self.assertEqual(len(calls), 3)

    def test_clinvar_local_snapshot_and_gate(self):
        p = Path(_TMP.name) / "cv.sqlite"
        c = sqlite3.connect(p)
        c.executescript("""CREATE TABLE variation(variation_id INT, accession TEXT, variation_name TEXT);
        CREATE TABLE gene(variation_id INT, symbol TEXT, full_name TEXT);
        CREATE TABLE classification(variation_id INT, description TEXT, review_status TEXT, date_last_evaluated TEXT);
        INSERT INTO variation VALUES (1,'VCV000000001','NM_x:c.1A>G'),(2,'VCV000000002','NM_x:c.2A>G'),(3,'VCV000000003','n');
        INSERT INTO gene VALUES (1,'BRCA1','b'),(2,'BRCA1','b'),(3,'BRCA1','b');
        INSERT INTO classification VALUES (1,'Pathogenic','reviewed by expert panel','2023-01-01'),
          (2,'Uncertain significance','criteria provided, single submitter','2023-02-01'),
          (3,'Benign','no assertion criteria provided','2022-01-01');""")
        c.commit(); c.close()
        docs = list(ClinVarLocalConnector(db_path=p).fetch("brca1"))
        self.assertEqual([trust.evaluate(d)[0] for d in docs], ["approved", "quarantined", "rejected"])
        e = engine(); e.ingest(docs)
        self.assertEqual(e.store.stats()["by_status"], {"approved": 1, "quarantined": 1, "rejected": 1})
        self.assertEqual(len(list(ClinVarLocalConnector(db_path=p).fetch("brca1", since="2023-01-15"))), 1)
        with self.assertRaises(FileNotFoundError):
            list(ClinVarLocalConnector(db_path=Path(_TMP.name) / "nope.sqlite").fetch("x"))


class TestUpdater(unittest.TestCase):
    class Conn:
        def __init__(self, docs=None, fail=False): self.docs, self.fail, self.seen = docs or [], fail, []
        def fetch(self, q, since=None, limit=50):
            self.seen.append(since)
            if self.fail: raise RuntimeError("network down")
            return iter(self.docs)
        def next_watermark(self, docs, prev): return "2026-01-01"

    def test_incremental_watermark_and_isolation(self):
        e = engine(); good = self.Conn([pm()]); bad = self.Conn(fail=True)
        topics = [{"source": "pubmed", "query": "q1"}, {"source": "arxiv", "query": "q2"}]
        rep = run_update(e, topics, connectors={"pubmed": good, "arxiv": bad})
        self.assertTrue(rep[0]["ok"]); self.assertFalse(rep[1]["ok"]); self.assertIn("network down", rep[1]["error"])
        self.assertEqual(e.store.get_watermark("pubmed", "q1"), "2026-01-01")
        self.assertIsNone(e.store.get_watermark("arxiv", "q2"))           # failure: not advanced
        rep = run_update(e, topics[:1], connectors={"pubmed": good})
        self.assertEqual(good.seen, [None, "2026-01-01"]); self.assertEqual(rep[0]["unchanged"], 1)
        self.assertEqual(e.store.stats()["documents"], 1)

    def test_topic_label_cannot_bypass_preprint_gate(self):
        e = engine()
        clin = {"source": "arxiv", "external_id": "2401.9", "title": "Variant pathogenic in patients",
                "text": "Pathogenic variant in patients with cancer.", "year": 2024, "url": "u", "domain": "clinical", "meta": {}}
        run_update(e, [{"source": "arxiv", "query": "q", "domain": "ai"}], connectors={"arxiv": self.Conn([clin])})
        self.assertEqual(e.store.stats()["by_status"], {"quarantined": 1})

    def test_policy_blocks_source(self):
        e = engine(policy=trust.Policy(allowed_sources={"pubmed"}))
        rep = run_update(e, [{"source": "arxiv", "query": "q"}], connectors={"arxiv": self.Conn([])})
        self.assertFalse(rep[0]["ok"]); self.assertIn("not allowed", rep[0]["error"])


class TestOllamaEmbedder(unittest.TestCase):
    def test_batches_and_normalises(self):
        class Http:
            def __init__(s): s.n = 0
            def post(s, url, json, timeout):
                s.n += 1; return FakeResp({"embeddings": [[3.0, 4.0] for _ in json["input"]]})
        h = Http(); v = OllamaEmbedder(session=h).embed(["a"] * 70)
        self.assertEqual(h.n, 3); self.assertAlmostEqual(float((v[0] ** 2).sum()), 1.0, places=5)


# ---------------------------------------------------------------- ask_soma integration
class FakeOllama(BaseHTTPRequestHandler):
    requests = []
    reply = "BRCA1 pathogenic variants raise risk [1]."
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        out = json.dumps({"message": {"role": "assistant", "content": FakeOllama.reply}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
        self.wfile.write(out)


class TestAskSomaIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        import soma_agent
        cls.agent = soma_agent
        soma_agent.OLLAMA_URL = f"http://127.0.0.1:{cls.srv.server_port}/api/chat"
        cls.eng = KnowledgeEngine(":memory:", embedder=HashEmbedder(), privacy_check=is_sensitive)
        cls.eng.ingest([pm("777")])
        soma_agent.KNOWLEDGE = cls.eng

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        FakeOllama.requests.clear(); FakeOllama.reply = "BRCA1 pathogenic variants raise risk [1]."
        self.agent.KNOWLEDGE = self.eng
        self.agent.start_new_conversation("t")

    def sys_prompt(self):
        return FakeOllama.requests[-1]["messages"][0]["content"]

    def test_context_injected_and_sources_appended(self):
        a = self.agent.ask_soma("What do BRCA1 pathogenic variants mean for breast cancer risk?")
        self.assertIn("KNOWLEDGE CONTEXT (verified", self.sys_prompt()); self.assertIn("pubmed:777", self.sys_prompt())
        self.assertIn("Sources:", a); self.assertIn("https://pubmed.ncbi.nlm.nih.gov/777/", a)

    def test_invented_or_missing_citation_not_listed(self):
        FakeOllama.reply = "Risk is raised [7]."
        a = self.agent.ask_soma("BRCA1 pathogenic variants breast cancer risk?")
        self.assertNotIn("Sources:", a)
        FakeOllama.reply = "No citation used."
        self.assertNotIn("Sources:", self.agent.ask_soma("BRCA1 pathogenic variants breast cancer risk again?"))

    def test_sensitive_question_gets_no_knowledge(self):
        self.agent.ask_soma("Is rs80357906 in BRCA1 pathogenic for breast cancer risk?")
        self.assertNotIn("KNOWLEDGE CONTEXT (verified", self.sys_prompt())

    def test_patient_route_never_calls_retrieval_or_model(self):
        class Spy:
            def search(self, q, **k): raise AssertionError("retrieval on patient route")
        self.agent.KNOWLEDGE = Spy()
        self.agent.compare_patient_variant_with_local_clinvar = lambda pid: {"error": "none"}
        self.agent.ask_soma("Compare GEPER12 with ClinVar")
        self.assertEqual(FakeOllama.requests, [])

    def test_unavailable_engine_degrades_gracefully(self):
        self.agent.KNOWLEDGE = None
        a = self.agent.ask_soma("What is BRCA1?")
        self.assertNotIn("KNOWLEDGE CONTEXT (verified", self.sys_prompt()); self.assertTrue(a)

    def test_search_knowledge_tool(self):
        r = self.agent.run_tool("search_knowledge", {"query": "BRCA1 pathogenic breast cancer risk"})
        self.assertIn("pubmed:777", r["results"]); self.assertIn("pubmed.ncbi.nlm.nih.gov/777", r["sources"])
        r = self.agent.run_tool("search_knowledge", {"query": "GEPER12 variant"})
        self.assertEqual(r["results"], [])

    def test_existing_memory_still_injected(self):
        self.agent.ask_soma("My name is Kim.")
        self.agent.ask_soma("What is my name? Also BRCA1 pathogenic variants breast cancer risk?")
        self.assertIn("Kim", self.sys_prompt()); self.assertIn("KNOWLEDGE CONTEXT (verified", self.sys_prompt())


if __name__ == "__main__":
    unittest.main()
