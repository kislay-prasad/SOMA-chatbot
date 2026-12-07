"""
Tests for SOMA persistent memory.

* TestStore*       - the real SQLite store (no mocks): extraction, persistence,
                     isolation, correction, context management, failure handling.
* TestEndToEnd     - launches the real soma_agent.py as separate OS processes
                     (so "close and restart" is genuine) against a local HTTP
                     stand-in for Ollama. The stand-in can only answer a
                     question if the fact is present in the messages SOMA sent
                     it, so these tests prove SOMA's context assembly. They do
                     NOT prove GPT-OSS 20B behaviour; run the manual checklist
                     in README for that.

Run:  python -m unittest discover -s tests -v
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soma_memory as sm  # noqa: E402


# ---------------------------------------------------------------- store
class TestStoreExtraction(unittest.TestCase):
    def test_extracts_explicit_facts_only(self):
        self.assertEqual(sm.extract_facts("My name is Kim.")[0]["value"], "Kim")
        self.assertEqual(sm.extract_facts("Our project is called GEPER.")[0]["value"], "GEPER")
        self.assertEqual(sm.extract_facts("my name is kim")[0]["value"], "Kim")
        self.assertEqual(sm.extract_facts("Hi, call me Dr Sam and nothing else")[0]["value"], "Dr Sam")
        facts = sm.extract_facts("Remember that the demo is on Friday")
        self.assertEqual(facts[0]["category"], "fact")
        self.assertEqual(sm.extract_facts("We selected gpt-oss:20b for SOMA.")[0]["category"], "decision")
        self.assertEqual(sm.extract_facts("I prefer short answers.")[0]["category"], "preference")

    def test_random_chat_questions_and_patients_not_saved(self):
        for text in ["What is the capital of France?", "Tell me a joke", "What is my name?",
                     "ok thanks", "My name is Kim?", "Remember that GEPER123 has a BRCA1 variant"]:
            self.assertEqual(sm.extract_facts(text), [], text)


class TestStorePersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "m.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_survives_reopen_and_migration_is_idempotent(self):
        m1 = sm.SomaMemory(self.db)
        self.assertEqual(m1.schema_version(), len(sm.MIGRATIONS))
        c = m1.new_conversation()
        m1.add_message(c, "user", "My name is Kim.")
        m1.add_message(c, "assistant", "Nice to meet you, Kim.")
        m1.close()
        m2 = sm.SomaMemory(self.db)           # simulated restart
        self.assertFalse(m2.degraded)
        self.assertEqual(m2.latest_conversation(), c)
        self.assertEqual([x["content"] for x in m2.conversation_messages(c)],
                         ["My name is Kim.", "Nice to meet you, Kim."])
        self.assertEqual(m2.list_memories()[0]["value"], "Kim")
        self.assertEqual(m2.schema_version(), len(sm.MIGRATIONS))

    def test_conversations_are_isolated(self):
        m = sm.SomaMemory(self.db)
        a, b = m.new_conversation(), m.new_conversation()
        m.add_message(a, "user", "My favourite fruit is pineapple.")
        m.add_message(a, "assistant", "Noted.")
        _, hist_b = m.prepare_context(b, "What is my favourite fruit?")
        self.assertEqual(hist_b, [])
        _, hist_a = m.prepare_context(a, "What is my favourite fruit?")
        self.assertEqual(len(hist_a), 2)

    def test_correction_supersedes_old_value(self):
        m = sm.SomaMemory(self.db)
        c = m.new_conversation()
        m.add_message(c, "user", "My name is Kim.")
        m.add_message(c, "user", "Actually my name is Alex.")
        active = [x for x in m.list_memories() if x["key"] == "user_name"]
        self.assertEqual([x["value"] for x in active], ["Alex"])
        old = [x for x in m.list_memories(include_inactive=True) if x["status"] == "superseded"]
        self.assertEqual(old[0]["value"], "Kim")

    def test_assistant_output_never_becomes_long_term_memory(self):
        m = sm.SomaMemory(self.db)
        c = m.new_conversation()
        m.add_message(c, "assistant", "My name is SOMA and our project is called Hallucination.")
        self.assertEqual(m.list_memories(), [])

    def test_forget(self):
        m = sm.SomaMemory(self.db)
        c = m.new_conversation()
        m.add_message(c, "user", "My name is Kim.")
        mid = m.list_memories()[0]["id"]
        self.assertTrue(m.forget_memory(mid))
        self.assertEqual(m.list_memories(), [])

    def test_database_failure_degrades_safely(self):
        blocker = Path(self.tmp.name) / "file"
        blocker.write_text("x")
        m = sm.SomaMemory(blocker / "sub" / "m.sqlite")   # parent is a file -> cannot open
        self.assertTrue(m.degraded)
        c = m.new_conversation()
        m.add_message(c, "user", "My name is Kim.")        # still works, in memory
        self.assertEqual(m.list_memories()[0]["value"], "Kim")

    def test_runtime_sql_error_is_swallowed(self):
        m = sm.SomaMemory(self.db)
        c = m.new_conversation()
        m._conn.execute("DROP TABLE messages")
        self.assertIsNone(m.add_message(c, "user", "hello"))  # no exception
        self.assertEqual(m.conversation_messages(c), [])


class TestContextManagement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = sm.SomaMemory(Path(self.tmp.name) / "m.sqlite")

    def tearDown(self):
        self.tmp.cleanup()

    def test_long_history_is_summarised_and_bounded_and_facts_survive(self):
        m = self.m
        c = m.new_conversation()
        m.add_message(c, "user", "My name is Kim.")
        m.add_message(c, "user", "We selected gpt-oss:20b via Ollama for SOMA.")
        for i in range(60):
            m.add_message(c, "user", f"filler question {i} " + "x" * 900)
            m.add_message(c, "assistant", f"filler answer {i} " + "y" * 900)
        folded = []

        def summarizer(prev, msgs):
            folded.append(len(msgs))
            return (prev + " | " if prev else "") + "; ".join(x["content"][:40] for x in msgs[:3])

        block, history = m.prepare_context(c, "What model did we select?", summarizer=summarizer)
        self.assertTrue(folded, "older messages should have been folded into a summary")
        self.assertLessEqual(sum(len(h["content"]) for h in history), sm.MAX_HISTORY_CHARS)
        self.assertIn("SUMMARY OF EARLIER PART", block)
        # the decision survives because it is in long-term memory, not only in old messages
        self.assertIn("gpt-oss:20b", block)
        self.assertIn("Kim", block)
        # nothing is lost from storage
        self.assertEqual(len(m.conversation_messages(c)), 122)
        # summary persisted; next call does not re-fold the same messages
        n = len(folded)
        m.prepare_context(c, "hello", summarizer=summarizer)
        self.assertEqual(len(folded), n)

    def test_summariser_failure_falls_back_to_extractive(self):
        m = self.m
        c = m.new_conversation()
        for i in range(40):
            m.add_message(c, "user", f"q{i} " + "x" * 1500)
            m.add_message(c, "assistant", "a" * 1500)

        def broken(prev, msgs):
            raise RuntimeError("ollama down")

        block, history = m.prepare_context(c, "hi", summarizer=broken)
        self.assertIn("SUMMARY OF EARLIER PART", block)
        self.assertLess(len(history), 80)

    def test_oversized_single_message_is_capped_in_prompt_but_stored_whole(self):
        m = self.m
        c = m.new_conversation()
        m.add_message(c, "assistant", "z" * 50000)
        _, history = m.prepare_context(c, "hi")
        self.assertLess(len(history[0]["content"]), sm.MAX_PROMPT_MESSAGE_CHARS + 100)
        self.assertEqual(len(m.conversation_messages(c)[0]["content"]), 50000)


class TestRecall(unittest.TestCase):
    def test_recall_question_detection_and_cross_conversation_retrieval(self):
        with tempfile.TemporaryDirectory() as d:
            m = sm.SomaMemory(Path(d) / "m.sqlite")
            a = m.new_conversation()
            m.add_message(a, "user", "We changed the retry timeout to 45 seconds in the uploader.")
            m.add_message(a, "assistant", "Noted the retry timeout change.")
            b = m.new_conversation()
            self.assertTrue(sm.is_recall_question("Do you remember the changes we made?"))
            self.assertFalse(sm.is_recall_question("What is the capital of France?"))
            block, hist = m.prepare_context(b, "Do you remember the retry timeout changes we made?")
            self.assertEqual(hist, [])
            self.assertIn("45 seconds", block)
            self.assertIn("RECALL RECORDS", block)
            # non-recall question gets no recall block
            block2, _ = m.prepare_context(b, "Explain retry timeouts")
            self.assertNotIn("RECALL RECORDS", block2)

    def test_yesterday_window(self):
        with tempfile.TemporaryDirectory() as d:
            m = sm.SomaMemory(Path(d) / "m.sqlite")
            c = m.new_conversation("Uploader work")
            m.add_message(c, "user", "Let us discuss the uploader.")
            # move the conversation into 'yesterday'
            from datetime import datetime, timedelta, timezone
            y = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
            m._conn.execute("UPDATE conversations SET updated_at=?", (y,))
            m._conn.execute("UPDATE messages SET created_at=?", (y,))
            m._conn.commit()
            new = m.new_conversation()
            block, _ = m.prepare_context(new, "What were we discussing yesterday?")
            self.assertIn("uploader", block.lower())


# ------------------------------------------------------- end to end
class _FakeOllama(BaseHTTPRequestHandler):
    """Answers ONLY from the messages it receives, like a model with no hidden memory."""
    log = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        type(self).log.append(body)
        last = msgs[-1]["content"]
        context = "\n".join(m["content"] for m in msgs[:-1])
        q = last.lower()

        if last.startswith("Update the running summary"):
            reply = "SUMMARY: " + last[:200]
        elif "what is my name" in q:
            f = re.search(r"user_name: (\w+)", context) or re.search(r"name is (\w+)", context)
            reply = f"Your name is {f.group(1)}." if f else "I do not know your name."
        elif "project called" in q:
            f = re.search(r"project_name: ([^\n]+)", context) or re.search(r"called ([\w ]+?)[.\n]", context)
            reply = f"Our project is called {f.group(1)}." if f else "I do not know the project name."
        elif "earlier" in q:
            f = re.search(r"RECALL RECORDS[^\n]*\n(.+)", context, re.DOTALL)
            reply = ("From records: " + f.group(1)[:300]) if f else "I have no record of that."
        elif "favourite fruit" in q and "?" in q:
            f = re.search(r"favourite fruit is (\w+)", context)
            reply = f"Your favourite fruit is {f.group(1)}." if f else "I have no record of a fruit."
        else:
            reply = "Paris is the capital of France." if "capital" in q else "Noted."
        out = json.dumps({"message": {"role": "assistant", "content": reply}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/api/chat"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls.tmp.name) / "soma.sqlite")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.tmp.cleanup()

    def run_soma(self, lines):
        env = dict(os.environ, SOMA_OLLAMA_URL=self.url, SOMA_MEMORY_DB=self.db, PYTHONIOENCODING="utf-8")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "soma_agent.py")],
            input="\n".join(lines + ["exit"]) + "\n", capture_output=True, text=True,
            env=env, cwd=str(ROOT), timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_full_scenario(self):
        # Run 1 -------------------------------------------------------
        out1 = self.run_soma([
            "My name is Kim.",
            "What is my name?",
            "Our project is called GEPER.",
            "What is the capital of France?",
            "What is our project called?",
            "My favourite fruit is pineapple.",
        ])
        self.assertIn("Your name is Kim.", out1)
        self.assertIn("Our project is called GEPER.", out1)

        # Every request to the model carried the earlier turns (same conversation)
        multi = [b for b in _FakeOllama.log if len(b["messages"]) > 2]
        self.assertTrue(multi, "history was not sent to Ollama")
        self.assertTrue(all(b["options"]["num_ctx"] >= 8192 for b in _FakeOllama.log))

        # Run 2: brand new OS process, same database ------------------
        out2 = self.run_soma([
            "What is my name?",
            "What is our project called?",
            "What is my favourite fruit?",      # resumed conversation -> short-term history persisted
        ])
        self.assertIn("Resumed" if "Resumed" in out2 else "Conversation", out2)
        self.assertIn("Your name is Kim.", out2)
        self.assertIn("Our project is called GEPER.", out2)
        self.assertIn("Your favourite fruit is pineapple.", out2)

        # Run 3: new conversation -> history isolated, long-term memory kept
        out3 = self.run_soma([
            "/new",
            "What is my name?",             # long-term memory
            "What is my favourite fruit?",       # was only in the old conversation's history
            "What did I tell you earlier about my favourite fruit?",  # explicit recall
            "/list",
            "/memory",
        ])
        self.assertIn("Your name is Kim.", out3)
        self.assertIn("I have no record of a fruit.", out3)
        self.assertIn("From records:", out3)
        self.assertIn("pineapple", out3.split("From records:")[1])
        self.assertGreaterEqual(len(re.findall(r"msgs", out3)), 2)   # both conversations listed
        self.assertIn("Kim", out3)
        self.assertIn("GEPER", out3)

        # random chat was not promoted to permanent memory
        mem = sm.SomaMemory(self.db)
        values = [x["value"] for x in mem.list_memories()]
        self.assertEqual(sorted(values), ["GEPER", "Kim"])


if __name__ == "__main__":
    unittest.main()
