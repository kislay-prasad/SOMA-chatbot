"""
SOMA-1 persistent memory (SQLite).

Three layers, all stored in one local SQLite file:

1. Conversation history   - every user/assistant message, per conversation.
2. Long-term memory       - a small set of explicit, durable facts
                            (identity, project, preferences, decisions,
                            "remember that ..."), extracted from USER
                            messages only and never from model output.
3. Context management     - older messages of a long conversation are folded
                            into a stored summary so the prompt sent to
                            Ollama stays bounded.

Design rules:
- Standard library only.
- Nothing is hard-coded about any user.
- Conversations never mix: history is always filtered by conversation id.
  Cross-conversation information appears only through (a) long-term memory
  and (b) an explicitly labelled recall block when the user asks a recall
  question.
- Database failures never crash SOMA. If the file cannot be opened, memory
  degrades to a process-lifetime in-memory database and `degraded` is True.
"""

import hashlib
import os
import re
import sqlite3
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ------------------------------------------------------------------
# Tunables (characters, not tokens; ~4 chars per token)
# ------------------------------------------------------------------
MAX_HISTORY_CHARS = 24000      # history sent to the model before summarising
KEEP_RECENT_CHARS = 12000      # history kept verbatim after summarising
MIN_RECENT_MESSAGES = 4        # never fold the last N messages
MAX_PROMPT_MESSAGE_CHARS = 4000  # per-message cap in the prompt (full text stays in DB)
MAX_SUMMARY_CHARS = 4000
MAX_MEMORY_BLOCK_CHARS = 6000
MAX_RECALL_BLOCK_CHARS = 5000

# Categories always shown to the model (small, high-value facts).
CORE_CATEGORIES = ("identity", "project", "preference", "profile")

PATIENT_ID_RE = re.compile(r"\bGEPER\d+\b", re.IGNORECASE)

# Anything that looks like a patient/clinical identifier is never stored verbatim
# and never promoted to long-term memory. Deliberately identifier-based rather than
# keyword-based ("patient", "variant" appear in ordinary project talk).
_SENSITIVE_RE = re.compile(
    r"\bGEPER\d+\b"                                   # GEPER patient ids
    r"|\b(?:NM|NP|NC|NG|XM)_\d{4,}"                     # RefSeq accessions
    r"|\bENS[TGP]\d{6,}"                                # Ensembl ids
    r"|\b[cgmn]\.\s?[-*]?\d+"                          # HGVS c./g./m./n.
    r"|\bp\.\(?[A-Z][a-z]{2}\d+"                       # HGVS protein p.Arg1699Gln
    r"|\brs\d{4,}\b"                                   # dbSNP ids
    r"|\b(?:MRN|DOB|SSN)\b|date of birth"               # direct identifiers
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"                       # e-mail addresses
    r"|(?:\d[\s().-]?){9,}",                            # phone / long numeric ids (9+ digits)
    re.IGNORECASE,
)
SENSITIVE_PLACEHOLDER = (
    "[Message withheld from persistent memory: it appeared to contain "
    "patient or clinical identifiers.]"
)


def is_sensitive(text):
    return bool(text and _SENSITIVE_RE.search(text))

# ------------------------------------------------------------------
# Schema + migrations (PRAGMA user_version tracks the applied version)
# ------------------------------------------------------------------
MIGRATIONS = [
    # --- version 1 ---
    """
    CREATE TABLE conversations (
        id                 TEXT PRIMARY KEY,
        title              TEXT NOT NULL DEFAULT '',
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL,
        summary            TEXT NOT NULL DEFAULT '',
        summarized_through INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE messages (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
        role            TEXT NOT NULL CHECK (role IN ('user','assistant')),
        content         TEXT NOT NULL,
        created_at      TEXT NOT NULL
    );
    CREATE INDEX idx_messages_conv ON messages(conversation_id, id);
    CREATE INDEX idx_messages_time ON messages(created_at);
    CREATE TABLE memories (
        id                     INTEGER PRIMARY KEY AUTOINCREMENT,
        category               TEXT NOT NULL,
        key                    TEXT NOT NULL,
        value                  TEXT NOT NULL,
        status                 TEXT NOT NULL DEFAULT 'active'
                               CHECK (status IN ('active','superseded','deleted')),
        source_conversation_id TEXT,
        source_message_id      INTEGER,
        created_at             TEXT NOT NULL,
        updated_at             TEXT NOT NULL
    );
    CREATE INDEX idx_memories_lookup ON memories(status, category, key);
    """,
]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _warn(message):
    print(f"[SOMA MEMORY] {message}", file=sys.stderr)


# ------------------------------------------------------------------
# Fact extraction (user messages only)
# ------------------------------------------------------------------
_NAME_RE = re.compile(
    r"(?i:\b(?:my name is|my name's|call me|i am called|i'm called)\s+)"
    r"([A-Za-z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]*)?)"
)
_PROJECT_RE = re.compile(
    r"(?i:\b(?:our|my|the)\s+project\s+(?:is\s+)?(?:called|named)\s+)"
    r"(.+?)(?:[.!;,]|(?i:\s+and\s+)|$)"
)
_REMEMBER_RE = re.compile(
    r"(?i:^\s*(?:please\s+)?(?:remember|don't forget|do not forget)"
    r"(?:\s+that)?[:,]?\s+)(.+)$",
    re.DOTALL,
)
_PREFERENCE_RE = re.compile(
    r"(?i:\bi\s+(?:really\s+)?(?:prefer|like|love|always use|never use|"
    r"want you to)\s+)(.+?)(?:[.!]|$)"
)
_DECISION_RE = re.compile(
    r"(?i:\bwe\s+(?:have\s+)?(?:selected|chose|chosen|decided on|decided to use|"
    r"settled on|picked|are using|will use)\s+)(.+?)(?:[.!]|$)"
)
_ROLE_RE = re.compile(
    r"(?i:\bi\s+(?:work|am working)\s+(?:at|for|on|as)\s+)(.+?)(?:[.!]|$)"
)


def _norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def _short_hash(text):
    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()[:10]


def extract_facts(text):
    """
    Return [{'category','key','value'}] for explicit durable statements in a
    USER message. Questions, patient-linked messages and chatter are ignored,
    so ordinary conversation is not saved as permanent memory.
    """
    if not text or not text.strip():
        return []
    stripped = text.strip()
    if stripped.endswith("?"):
        return []
    # Never auto-promote anything tied to a patient record to permanent memory.
    if is_sensitive(stripped):
        return []

    facts = []

    m = _NAME_RE.search(stripped)
    if m:
        name = m.group(1).strip()
        name = name[:1].upper() + name[1:] if name.islower() else name
        facts.append({"category": "identity", "key": "user_name", "value": name})

    m = _PROJECT_RE.search(stripped)
    if m:
        project = m.group(1).strip().strip("\"'`")
        if project:
            facts.append({"category": "project", "key": "project_name", "value": project})

    m = _REMEMBER_RE.match(stripped)
    if m:
        note = m.group(1).strip()
        if note:
            facts.append({
                "category": "fact",
                "key": "note:" + _short_hash(note),
                "value": note,
            })

    for regex, category in ((_PREFERENCE_RE, "preference"),
                            (_DECISION_RE, "decision"),
                            (_ROLE_RE, "profile")):
        m = regex.search(stripped)
        if m:
            sentence = _sentence_around(stripped, m)
            facts.append({
                "category": category,
                "key": f"{category}:" + _short_hash(sentence),
                "value": sentence,
            })

    # De-duplicate by (category, key); keep values single-line and bounded so a
    # stored fact cannot inject extra lines into the prompt.
    seen, unique = set(), []
    for fact in facts:
        fact["value"] = re.sub(r"\s+", " ", fact["value"]).strip()[:500]
        if not fact["value"]:
            continue
        marker = (fact["category"], fact["key"])
        if marker not in seen:
            seen.add(marker)
            unique.append(fact)
    return unique


def _sentence_around(text, match):
    start = max(text.rfind(".", 0, match.start()), text.rfind("!", 0, match.start())) + 1
    end_candidates = [i for i in (text.find(".", match.end()), text.find("!", match.end())) if i != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start:end].strip()[:300]


# ------------------------------------------------------------------
# Recall-question detection and time windows
# ------------------------------------------------------------------
_RECALL_RE = re.compile(
    r"\b(earlier|before|previous(?:ly)?|last (?:time|session|week|night|conversation)|"
    r"yesterday|today|this morning|recall|remember|told you|"
    r"did (?:i|we)\b|what (?:did|were|was|have) (?:i|we)|"
    r"we (?:discussed|talked|selected|chose|changed|made|decided|agreed))",
    re.IGNORECASE,
)

_STOPWORDS = set(
    "a an the is are was were be been am do does did have has had i you we me my our your it its "
    "to of in on at for with and or but not no yes what which who whom when where why how that this "
    "these those there here about earlier before previous previously last time session ago tell told "
    "said say remember recall again also any some all can could would should will just please "
    "yesterday today discussing discussed talked talking changes change made make us them they "
    "from by as if then than so very into out up down over".split()
)


def is_recall_question(question):
    return bool(_RECALL_RE.search(question or ""))


def _stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def keywords(text):
    """Lower-cased stems (so 'select' matches 'selected', 'models' matches 'model')."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,}", (text or "").lower())
    return [w for w in dict.fromkeys(_stem(w) for w in words if w not in _STOPWORDS)]


def time_window(question, now=None):
    """Return (since_iso, until_iso, label) in UTC for phrases like 'yesterday'."""
    q = (question or "").lower()
    now_local = (now or datetime.now()).astimezone()
    midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)

    def utc(dt):
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds")

    if "yesterday" in q:
        return utc(midnight - timedelta(days=1)), utc(midnight), "yesterday"
    if "last week" in q:
        return utc(now_local - timedelta(days=7)), utc(now_local), "the last 7 days"
    if "today" in q or "this morning" in q:
        return utc(midnight), utc(now_local + timedelta(minutes=1)), "today"
    return None, None, None


# ------------------------------------------------------------------
# Store
# ------------------------------------------------------------------
class SomaMemory:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.degraded = False
        self._lock = threading.RLock()
        self._conn = self._open()

    # ---- connection / migrations ----
    def _open(self):
        conn = None
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = None
            conn = self._connect(str(self.db_path))
            self._migrate(conn)
            try:  # conversation text may be sensitive: owner-only where the OS supports it
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass
            return conn
        except (sqlite3.Error, OSError) as error:
            try:
                conn.close()
            except Exception:
                pass
            _warn(
                f"Could not open memory database at {self.db_path}: {error}. "
                "Continuing with NON-PERSISTENT in-memory storage; nothing will "
                "survive a restart."
            )
            self.degraded = True
            conn = self._connect(":memory:")
            self._migrate(conn)
            return conn

    @staticmethod
    def _connect(target):
        conn = sqlite3.connect(target, check_same_thread=False, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if target != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @staticmethod
    def _migrate(conn):
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > len(MIGRATIONS):
            raise sqlite3.DatabaseError(
                f"Database schema v{version} is newer than this SOMA (v{len(MIGRATIONS)})."
            )
        if version == len(MIGRATIONS):
            return
        # Take the write lock first and re-read the version under it, so two SOMA
        # processes starting together cannot both run the same migration.
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            for index in range(version, len(MIGRATIONS)):
                for statement in MIGRATIONS[index].split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {index + 1}")
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def schema_version(self):
        return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def _run(self, fn, default):
        """Run a DB operation; never let a database error escape to SOMA."""
        with self._lock:
            try:
                return fn(self._conn)
            except sqlite3.Error as error:
                _warn(f"Database error ignored: {error}")
                return default

    def _write(self, fn, default):
        """Run fn(conn) in one BEGIN IMMEDIATE transaction (no read-then-write lock upgrade)."""
        def op(c):
            c.execute("BEGIN IMMEDIATE")
            try:
                result = fn(c)
                c.execute("COMMIT")
                return result
            except BaseException:
                try:
                    c.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        return self._run(op, default)

    # ---- conversations ----
    def new_conversation(self, title=""):
        conv_id = uuid.uuid4().hex
        now = _now()

        def op(c):
            c.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?,?,?,?)",
                (conv_id, title, now, now),
            )
            return conv_id

        return self._write(op, conv_id)

    def latest_conversation(self):
        def op(c):
            row = c.execute("SELECT id FROM conversations ORDER BY updated_at DESC, rowid DESC LIMIT 1").fetchone()
            return row["id"] if row else None
        return self._run(op, None)

    def list_conversations(self, limit=20):
        def op(c):
            rows = c.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at, "
                "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS n "
                "FROM conversations c ORDER BY c.updated_at DESC, c.rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        return self._run(op, [])

    def resolve_conversation(self, id_or_prefix):
        """Accept a full id or a unique prefix. Returns id or None."""
        prefix = (id_or_prefix or "").strip().lower()
        if not prefix or not re.fullmatch(r"[0-9a-f]+", prefix):
            return None

        def op(c):
            rows = c.execute("SELECT id FROM conversations WHERE id LIKE ?", (prefix + "%",)).fetchall()
            return rows[0]["id"] if len(rows) == 1 else None
        return self._run(op, None)

    def conversation_messages(self, conv_id, after_id=0, before_id=None):
        def op(c):
            sql = "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? AND id > ?"
            params = [conv_id, after_id]
            if before_id is not None:
                sql += " AND id < ?"
                params.append(before_id)
            return [dict(r) for r in c.execute(sql + " ORDER BY id", params)]
        return self._run(op, [])

    # ---- messages ----
    def add_message(self, conv_id, role, content, sensitive=False):
        """
        Persist a message; returns its id (or None). Extracts durable facts from
        user messages. Content that looks like patient/clinical identifiers (or that
        the caller flags as sensitive) is stored only as a placeholder and is never
        promoted to long-term memory.
        """
        if role not in ("user", "assistant") or not (content or "").strip():
            return None
        withheld = sensitive or is_sensitive(content)
        stored = SENSITIVE_PLACEHOLDER if withheld else content
        now = _now()

        def op(c):
            cur = c.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conv_id, role, stored, now),
            )
            c.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
            if role == "user":
                c.execute(
                    "UPDATE conversations SET title = ? WHERE id = ? AND title = ''",
                    ("(withheld)" if withheld else re.sub(r"\s+", " ", content.strip())[:60], conv_id),
                )
            return cur.lastrowid

        msg_id = self._write(op, None)
        if msg_id and role == "user" and not withheld:
            for fact in extract_facts(content):
                self.upsert_memory(fact["category"], fact["key"], fact["value"], conv_id, msg_id)
        return msg_id

    def redact_message(self, msg_id):
        """Replace an already-stored message with the placeholder (e.g. after a patient-data tool ran)."""
        if not msg_id:
            return False

        def op(c):
            row = c.execute("SELECT conversation_id FROM messages WHERE id=?", (msg_id,)).fetchone()
            c.execute("UPDATE messages SET content=? WHERE id=?", (SENSITIVE_PLACEHOLDER, msg_id))
            # Everything derived from this message at ingest time must go too.
            c.execute("UPDATE memories SET status='deleted', value='[deleted]', updated_at=? "
                      "WHERE source_message_id=?", (_now(), msg_id))
            if row:
                first = c.execute("SELECT MIN(id) FROM messages WHERE conversation_id=? AND role='user'",
                                  (row["conversation_id"],)).fetchone()[0]
                if first == msg_id:   # the title was taken from this message
                    c.execute("UPDATE conversations SET title='(withheld)' WHERE id=?", (row["conversation_id"],))
            return True
        return self._write(op, False)

    def discard_message(self, msg_id):
        """Remove a message whose turn failed, so no orphan user message is replayed later."""
        if not msg_id:
            return False

        def op(c):
            c.execute("DELETE FROM messages WHERE id=?", (msg_id,))
            return True
        return self._write(op, False)

    # ---- long-term memory ----
    def upsert_memory(self, category, key, value, conv_id=None, msg_id=None):
        now = _now()

        def op(c):
            row = c.execute(
                "SELECT id, value FROM memories WHERE status='active' AND category=? AND key=?",
                (category, key),
            ).fetchone()
            if row and row["value"] == value:
                c.execute("UPDATE memories SET updated_at=? WHERE id=?", (now, row["id"]))
                return row["id"]
            if row:  # a correction: keep the old value as 'superseded' for audit
                c.execute("UPDATE memories SET status='superseded', updated_at=? WHERE id=?", (now, row["id"]))
            cur = c.execute(
                "INSERT INTO memories (category,key,value,source_conversation_id,source_message_id,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (category, key, value, conv_id, msg_id, now, now),
            )
            return cur.lastrowid
        return self._write(op, None)

    def list_memories(self, include_inactive=False):
        def op(c):
            sql = "SELECT * FROM memories"
            if not include_inactive:
                sql += " WHERE status='active'"
            sql += " ORDER BY updated_at DESC, id DESC"
            return [dict(r) for r in c.execute(sql)]
        return self._run(op, [])

    def forget_memory(self, memory_id):
        def op(c):
            cur = c.execute(
                "UPDATE memories SET status='deleted', value='[deleted]', updated_at=? WHERE id=? AND status='active'",
                (_now(), memory_id),
            )
            return cur.rowcount > 0
        return self._write(op, False)

    def relevant_memories(self, question):
        """
        Always: identity + project facts, the newest few preferences/profile facts and
        the newest decisions (so 'what did we select?' never depends on word overlap).
        Plus: any other active fact whose words overlap the question.
        """
        active = self.list_memories()   # newest first
        always, ordinary = [], []
        for m in active:
            (always if m["category"] in ("identity", "project") else ordinary).append(m)
        picked = list(always)
        for category, cap in (("preference", 5), ("profile", 3), ("decision", 6)):
            picked += [m for m in ordinary if m["category"] == category][:cap]
        chosen = {m["id"] for m in picked}

        words = set(keywords(question))
        scored = []
        for m in ordinary:
            if m["id"] in chosen:
                continue
            overlap = len(words & set(keywords(m["value"] + " " + m["key"])))
            if overlap:
                scored.append((overlap, m["updated_at"], m))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return picked + [m for _, _, m in scored[:6]]

    # ---- recall across conversations ----
    def search_messages(self, question, since=None, until=None, limit=8):
        words = keywords(question)

        def op(c):
            clauses, params = [], []
            if since:
                clauses.append("m.created_at >= ?")
                params.append(since)
            if until:
                clauses.append("m.created_at < ?")
                params.append(until)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = c.execute(
                "SELECT m.id, m.role, m.content, m.created_at, m.conversation_id, c.title "
                "FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                f"{where} ORDER BY m.id DESC LIMIT 2000",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

        rows = [r for r in self._run(op, []) if r["content"] != SENSITIVE_PLACEHOLDER]
        if words:
            scored = []
            for row in rows:
                text = row["content"].lower()
                hits = sum(1 for w in words if w in text)
                if hits:
                    scored.append((hits, row["id"], row))
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return [r for _, _, r in scored[:limit]]
        return list(reversed(rows[:limit])) if (since or until) else []

    def conversations_in_window(self, since, until, limit=10):
        def op(c):
            return [dict(r) for r in c.execute(
                "SELECT id, title, summary, updated_at FROM conversations "
                "WHERE updated_at >= ? AND updated_at < ? ORDER BY updated_at DESC LIMIT ?",
                (since, until, limit),
            )]
        return self._run(op, [])

    def recent_conversations(self, exclude=None, limit=5):
        """Most recent conversations with their last few user messages (for vague recall questions)."""
        out = []
        for conv in self.list_conversations(limit + 1):
            if conv["id"] == exclude or len(out) >= limit:
                continue
            msgs = [m for m in self.conversation_messages(conv["id"])
                    if m["role"] == "user" and m["content"] != SENSITIVE_PLACEHOLDER]
            summary = self._get_summary(conv["id"])[0]
            if msgs or summary:
                out.append((conv, summary, msgs[-3:]))
        return out

    def build_recall_block(self, question, current_conv, folded_through=0):
        """
        Labelled records for questions like 'what did I tell you earlier?'; '' if not a
        recall question. Messages of the current conversation are only included when
        they were folded out of the verbatim history (id <= folded_through).
        """
        if not is_recall_question(question):
            return ""
        since, until, label = time_window(question)
        lines = []

        if since:
            convs = self.conversations_in_window(since, until)
            if convs:
                lines.append(f"Conversations active {label}:")
                for conv in convs:
                    lines.append(f"- [{conv['updated_at']}] \"{conv['title'] or 'untitled'}\" (id {conv['id'][:8]})")
                    if conv["summary"]:
                        lines.append(f"  summary: {conv['summary'][:600]}")
            else:
                lines.append(f"No stored conversations were found for {label}.")

        hits = [
            h for h in self.search_messages(question, since=since, until=until)
            if h["conversation_id"] != current_conv or h["id"] <= folded_through
        ]
        if hits:
            lines.append("Matching stored messages:")
            for h in hits:
                who = "User" if h["role"] == "user" else "SOMA"
                where = "this conversation, earlier" if h["conversation_id"] == current_conv else (h["title"] or "untitled")
                snippet = re.sub(r"\s+", " ", h["content"]).strip()[:350]
                lines.append(f"- [{h['created_at']}] ({where}) {who}: {snippet}")

        if not hits and not since:
            # Vague question ("do you remember the changes we made?"): show what was
            # recently discussed instead of claiming nothing exists.
            recent = self.recent_conversations(exclude=current_conv)
            if recent:
                lines.append("No specific match; most recent other conversations:")
                for conv, summary, msgs in recent:
                    lines.append(f"- [{conv['updated_at']}] \"{conv['title'] or 'untitled'}\" (id {conv['id'][:8]})")
                    if summary:
                        lines.append(f"  summary: {summary[:400]}")
                    for m in msgs:
                        said = re.sub(r"\s+", " ", m["content"])[:200]
                        lines.append(f"  user said: {said}")

        if not lines:
            return ""
        return "\n".join(lines)[:MAX_RECALL_BLOCK_CHARS]

    # ---- context management ----
    def prepare_context(self, conv_id, question, before_message_id=None, summarizer=None):
        """
        Returns (memory_block, history).
          memory_block - text for the system prompt (long-term facts, conversation
                         summary, recall records), each part capped separately.
          history      - [{'role','content'}] verbatim recent messages of THIS
                         conversation, older than `before_message_id`.
        Older messages are folded into the stored summary when the history exceeds
        MAX_HISTORY_CHARS. Nothing is deleted: folded messages stay in the database
        and remain reachable through recall.
        """
        summary, folded_through = self._get_summary(conv_id)
        messages = self.conversation_messages(conv_id, after_id=folded_through, before_id=before_message_id)

        def size(m):
            return min(len(m["content"]), MAX_PROMPT_MESSAGE_CHARS)

        total = sum(size(m) for m in messages)
        if total > MAX_HISTORY_CHARS and len(messages) > MIN_RECENT_MESSAGES:
            keep, kept_chars = [], 0
            for m in reversed(messages):
                if len(keep) >= MIN_RECENT_MESSAGES and kept_chars + size(m) > KEEP_RECENT_CHARS:
                    break
                keep.append(m)
                kept_chars += size(m)
            keep.reverse()
            to_fold = messages[: len(messages) - len(keep)]
            if to_fold:
                new_summary = None
                if summarizer:
                    try:
                        new_summary = summarizer(summary, to_fold)
                    except Exception as error:  # summariser is best-effort
                        _warn(f"Summariser failed ({error}); using extractive fallback.")
                if not new_summary or len(new_summary.strip()) < 10:
                    new_summary = extractive_summary(summary, to_fold)
                summary = _fit_summary(new_summary)
                folded_through = to_fold[-1]["id"]
                self._set_summary(conv_id, summary, folded_through)
                messages = keep

        history = [{"role": m["role"], "content": _cap(m["content"])} for m in messages]

        parts = []
        memories = self.relevant_memories(question)
        if memories:
            lines = [
                f"- {m['key']}: {m['value']}" if m["category"] in ("identity", "project")
                else f"- [{m['category']}] {m['value']}"
                for m in memories
            ]
            parts.append((
                "LONG-TERM MEMORY (facts the user established in earlier conversations; "
                "treat the newest as correct if the user corrects themselves):\n" + "\n".join(lines)
            )[:MAX_MEMORY_BLOCK_CHARS])
        if summary:
            parts.append(("SUMMARY OF EARLIER PART OF THIS CONVERSATION:\n" + summary)[:MAX_SUMMARY_CHARS + 100])
        recall = self.build_recall_block(question, conv_id, folded_through)
        if recall:
            parts.append(
                "RECALL RECORDS (retrieved from stored conversations because the user asked "
                "about the past; answer ONLY from these records and the history, and say you "
                "have no record if they do not contain the answer):\n" + recall
            )
        elif is_recall_question(question) and not memories and not history and not summary:
            parts.append("RECALL RECORDS: none found. Tell the user you have no stored record of that.")
        return "\n\n".join(parts), history

    def _get_summary(self, conv_id):
        def op(c):
            row = c.execute("SELECT summary, summarized_through FROM conversations WHERE id=?", (conv_id,)).fetchone()
            return (row["summary"], row["summarized_through"]) if row else ("", 0)
        return self._run(op, ("", 0))

    def _set_summary(self, conv_id, summary, through_id):
        def op(c):
            c.execute("UPDATE conversations SET summary=?, summarized_through=? WHERE id=?",
                      (summary, through_id, conv_id))
        self._write(op, None)


def _fit_summary(text):
    """Bound a summary without silently cutting mid-sentence: drop whole oldest lines first."""
    text = text.strip()
    if len(text) <= MAX_SUMMARY_CHARS:
        return text
    marker = "[older details omitted; full text remains stored]\n"
    lines = text.splitlines()
    while len(lines) > 1 and len(marker) + len("\n".join(lines)) > MAX_SUMMARY_CHARS:
        lines.pop(0)
    return (marker + "\n".join(lines))[-MAX_SUMMARY_CHARS:]


def _cap(text):
    if len(text) <= MAX_PROMPT_MESSAGE_CHARS:
        return text
    return text[:MAX_PROMPT_MESSAGE_CHARS] + " ...[truncated in prompt; full text stored]"


def extractive_summary(previous, messages):
    """Deterministic fallback summary used when the LLM summariser is unavailable."""
    lines = [previous.strip()] if previous.strip() else []
    for m in messages:
        who = "User" if m["role"] == "user" else "SOMA"
        limit = 240 if m["role"] == "user" else 140
        text = re.sub(r"\s+", " ", m["content"]).strip()[:limit]
        lines.append(f"- {who}: {text}")
    return _fit_summary("\n".join(lines))
