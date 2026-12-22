"""
SQLite service for chat history persistence.

Stores chat sessions and messages with support for ratings and comments.
"""

import json
import logging
import sqlite3
import uuid
from collections import defaultdict as dd
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from .singleton import ThreadLocalDB

logger = logging.getLogger(__name__)

# a judgement, not a measurement: a project is a manual grouping the user maintains by
# hand, the memory a project carries is only as good as the filing, and the cap keeps
# the sidebar short enough to file into
PROJECTS_MAX_PER_USER = 20

# shared by the CREATE TABLE and the one-time rebuild in _relax_turn_metrics_columns, so the
# two cannot describe different tables
_TURN_METRICS_COLUMNS = """
    id TEXT PRIMARY KEY,
    session_id TEXT,
    message_id TEXT,
    user_id TEXT,
    iterations INTEGER NOT NULL,
    tool_call_count INTEGER,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cache_read_tokens INTEGER,
    cache_create_tokens INTEGER,
    cost_usd REAL NOT NULL,
    wall_ms INTEGER,
    tool_profile TEXT,
    model TEXT,
    source TEXT NOT NULL DEFAULT 'live',
    outcome TEXT NOT NULL DEFAULT 'complete',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
"""

# how far back each admin analytics period reaches; shared by the usage and cost queries
_ANALYTICS_PERIOD_DAYS = {"week": 7, "month": 30, "year": 365}
# days before a window that a trailing 7-day average of its first day reaches back to
_LEAD_IN_DAYS = 6


@dataclass
class ChatProject:
    """A user's project: a named container for chat sessions."""

    id: str
    user_id: str
    name: str
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None = None
    # newest updated_at among the sessions filed here, None when it holds none.
    # Derived per read by list_projects; no project row is written when a
    # session is filed or unfiled, so this cannot go stale. Other accessors
    # leave it None because they do not compute it
    last_activity_at: datetime | None = None
    # how many sessions are filed here, derived by the same read; 0 from the
    # accessors that do not compute it
    session_count: int = 0


@dataclass
class ChatSession:
    """A chat session with metadata."""

    id: str
    user_id: str
    title: str | None
    created_at: datetime
    updated_at: datetime
    rating: int | None
    comment: str | None
    phenotype_code: str | None
    shared: bool = False
    # the project this session is filed into, NULL when unfiled. Hidden from
    # non-owner (shared) reads and never copied by fork_session — which project
    # the owner keeps a conversation in is the owner's own organization
    project_id: str | None = None
    # written once, at the session's first turn; first writer wins. Tri-state:
    # NULL not rendered yet, '' rendered and deliberately empty, text rendered.
    # Hidden from non-owner (shared) reads and never copied by fork_session — it
    # describes the owner's other conversations, not this one
    context_digest: str | None = None
    # NULL unless the owner pinned this session; not copied by fork_session
    pinned_at: datetime | None = None
    # analysis fields populated only by list_all_sessions (LEFT JOIN); None/0
    # for sessions without an analysis row or for callers that don't query it
    disposition: str | None = None
    llm_quality_score: int | None = None  # the "LLM rating", 1-5 or None
    success_label: str | None = None
    issue_count: int = 0
    issue_categories: list[str] | None = None  # distinct categories for the session


@dataclass
class ChatMessageRecord:
    """A chat message stored in the database."""

    id: str
    session_id: str
    role: str
    content: str
    created_at: datetime
    thumbs_up: bool | None
    content_json: str | None = None  # JSON string of full message content blocks
    literature_backend: str | None = None  # literature search backend: europepmc or perplexity
    tool_profile: str | None = None  # tool profile: api, bigquery, rag, or None (all)
    tool_results_json: str | None = (
        None  # JSON string of tool_result blocks for this assistant turn
    )
    instruction_set_id: str | None = (
        None  # user instruction set in force for this turn, NULL if none
    )
    verbosity: str | None = None  # answer detail in force for this turn: brief or detailed


@dataclass
class ChatAttachment:
    """A file attachment for a chat message."""

    id: str
    session_id: str
    file_name: str
    file_type: str  # "image", "tsv", "excel"
    mime_type: str
    file_size: int
    storage_path: str
    created_at: datetime
    text_path: str | None = None  # parsed text/TSV representation (excel files)


class ChatHistoryDB(ThreadLocalDB):
    """
    SQLite database for chat history persistence.

    Uses thread-local connections for thread safety.
    """

    _foreign_keys = True

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        cursor = self._conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                rating INTEGER,
                comment TEXT,
                phenotype_code TEXT
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_sessions_user
            ON chat_sessions(user_id, updated_at DESC)
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                thumbs_up BOOLEAN,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session
            ON chat_messages(session_id, created_at ASC)
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_attachments (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                storage_path TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_attachments_session
            ON chat_attachments(session_id)
        """)

        # migrations: add columns if they don't exist
        cursor.execute("PRAGMA table_info(chat_messages)")
        columns = {row[1] for row in cursor.fetchall()}
        if "content_json" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN content_json TEXT")
        if "literature_backend" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN literature_backend TEXT")
        if "tool_profile" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN tool_profile TEXT")
        if "tool_results_json" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN tool_results_json TEXT")
        if "instruction_set_id" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN instruction_set_id TEXT")
        if "verbosity" not in columns:
            cursor.execute("ALTER TABLE chat_messages ADD COLUMN verbosity TEXT")
        # covers get_latest_instruction_set_ids. The column sits behind content_json and
        # tool_results_json in the row, so reading it from the table walks all of their overflow
        # pages, which is nearly the whole database file
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_instruction_set
            ON chat_messages(session_id, created_at, instruction_set_id)
            WHERE instruction_set_id IS NOT NULL
        """)

        # migrations: add columns to chat_sessions if they don't exist
        cursor.execute("PRAGMA table_info(chat_sessions)")
        session_columns = {row[1] for row in cursor.fetchall()}
        if "shared" not in session_columns:
            cursor.execute("ALTER TABLE chat_sessions ADD COLUMN shared BOOLEAN DEFAULT 0")
        if "context_digest" not in session_columns:
            cursor.execute("ALTER TABLE chat_sessions ADD COLUMN context_digest TEXT")
        if "pinned_at" not in session_columns:
            cursor.execute("ALTER TABLE chat_sessions ADD COLUMN pinned_at TIMESTAMP")
        # no REFERENCES chat_projects(id): SQLite cannot add a foreign key by ALTER, and
        # the accessors below already scope every project read and write by user_id, so
        # the key would only restate a check that has to be made in SQL anyway
        if "project_id" not in session_columns:
            cursor.execute("ALTER TABLE chat_sessions ADD COLUMN project_id TEXT")

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_sessions_project
            ON chat_sessions(user_id, project_id, updated_at DESC)
        """)

        # a user's named containers for sessions; archived_at hides one from the
        # sidebar without unfiling the sessions it holds
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_projects (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                archived_at TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_projects_user
            ON chat_projects(user_id, archived_at, updated_at DESC)
        """)

        # migrations: add columns to chat_attachments if they don't exist
        cursor.execute("PRAGMA table_info(chat_attachments)")
        attachment_columns = {row[1] for row in cursor.fetchall()}
        if "text_path" not in attachment_columns:
            cursor.execute("ALTER TABLE chat_attachments ADD COLUMN text_path TEXT")

        # cache of nightly conversation analysis results, keyed by session
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_analysis (
                session_id TEXT PRIMARY KEY REFERENCES chat_sessions(id) ON DELETE CASCADE,
                analyzed_at TIMESTAMP,
                analyzer_version INTEGER,
                source_updated_at TIMESTAMP,
                message_count INTEGER,
                user_rating INTEGER,
                llm_quality_score INTEGER,
                success_label TEXT,
                llm_disposition TEXT,
                topic TEXT,
                complexity INTEGER,
                metrics_json TEXT,
                topic_model TEXT,
                quality_model TEXT
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_analysis_analyzed_at
            ON conversation_analysis(analyzed_at)
        """)

        # migrations: add columns to conversation_analysis if they don't exist.
        # The CREATE above is a no-op on the long-lived production DB file, so a
        # column added only there would never appear and every INSERT naming it
        # would raise OperationalError (genetics-results-suite-9wv). Rows written
        # before this keep NULL models: which judge produced them is not recoverable.
        #
        # LATENT (same shape as the five migration blocks above, deliberately not
        # fixed here): the PRAGMA read and the ALTER are not atomic. Two processes
        # that both read table_info before either ALTER commits leave the loser
        # raising OperationalError: duplicate column name, which propagates out of
        # _init_db/__init__ — a backend pod fails to start, or the CronJob dies. The
        # window is the single deploy that first adds a column and it self-heals on
        # restart, so no locking is added.
        cursor.execute("PRAGMA table_info(conversation_analysis)")
        analysis_columns = {row[1] for row in cursor.fetchall()}
        if "topic_model" not in analysis_columns:
            cursor.execute("ALTER TABLE conversation_analysis ADD COLUMN topic_model TEXT")
        if "quality_model" not in analysis_columns:
            cursor.execute("ALTER TABLE conversation_analysis ADD COLUMN quality_model TEXT")

        # issue categories normalized to one row each so filtering and the
        # issue-mix plot are plain SQL GROUP BY rather than JSON parsing
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_issue (
                session_id TEXT REFERENCES chat_sessions(id) ON DELETE CASCADE,
                category TEXT
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_issue_session
            ON conversation_issue(session_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_issue_category
            ON conversation_issue(category)
        """)

        # per-turn cost/roundtrip telemetry, one row per assistant turn that ran.
        #
        # No foreign keys, deliberately, and PRAGMA foreign_keys is ON here so one would
        # abort the insert rather than be ignored: the row is written when the stream
        # finishes, but the assistant's chat_messages row is POSTed by the client only
        # afterwards, and a session whose creation failed or that was deleted mid-turn
        # has no row at all. Both ids are therefore nullable — a turn whose ids cannot be
        # resolved still contributes its iteration and cost numbers, which is what this
        # table is for.
        #
        # message_id, when present, is the client-generated chat_messages primary key and
        # is globally unique on its own, so it needs no session_id to disambiguate; the
        # partial unique index gives the "one row per assistant turn" guarantee without
        # forcing a key onto rows that have no message id.
        #
        # source is 'live' for rows written by the stream, 'log' for rows recovered
        # from the "Chat complete:" log line of turns that ran before this table existed,
        # and 'cache' for the zero-output requests prompt_cache.py sends between turns: a
        # conversation's keep-alive run (iterations = the number sent) or one re-read of
        # the shared prefix (no session, no user). A 'cache' row is spend, not a turn, so
        # a consumer that counts or averages turns must leave it out.
        # The log line carries only iterations, the two token totals and the cost, so a
        # 'log' row holds NULL — not 0 — in tool_call_count, the cache token counts and
        # wall_ms; a consumer that averages those must skip NULL rather than read a
        # backfilled turn as instantaneous and uncached.
        #
        # outcome is 'complete' for a turn that reached its "Chat complete" line and the
        # failure kind — 'error', 'timeout', 'cancelled' (the client went away) — for one
        # that did not. An abnormal row holds the figures of the model calls that finished
        # before the turn died, a floor on what the turn cost. Spend is spend, so cost
        # aggregates take every outcome; a per-turn distribution filters on 'complete',
        # or a cut-off turn reads as a cheap one.
        # 'rate_limited' and 'too_large' are requests chat_api refused before a turn
        # began: all-zero rows that exist so a saved user message with no reply can be
        # told from a turn that died.
        # one row per request the per-user rate limiter admitted, so its windows survive a
        # restart. Deliberately nothing but who and when: a secret chat's request is
        # counted here too, and a session or message id would say which conversation.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rate_limit_requests (
                user_id TEXT NOT NULL,
                ts REAL NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_rate_limit_requests_ts
            ON rate_limit_requests(ts)
        """)

        # a per-user year-in-review written by hand with scripts/wrapped.py. A row is also
        # what turns the front-page section on for that user, so who sees it lives here and
        # not in config that ships with the image
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_wrapped (
                user_id TEXT NOT NULL,
                year INTEGER NOT NULL,
                content_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, year)
            )
        """)

        cursor.execute(f"CREATE TABLE IF NOT EXISTS chat_turn_metrics ({_TURN_METRICS_COLUMNS})")
        self._relax_turn_metrics_columns(cursor)

        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_turn_metrics_message
            ON chat_turn_metrics(message_id) WHERE message_id IS NOT NULL
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_turn_metrics_session
            ON chat_turn_metrics(session_id, created_at ASC)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_turn_metrics_created_at
            ON chat_turn_metrics(created_at)
        """)

        cursor.execute("PRAGMA table_info(chat_turn_metrics)")
        metrics_columns = {row[1] for row in cursor.fetchall()}
        if "user_id" not in metrics_columns:
            cursor.execute("ALTER TABLE chat_turn_metrics ADD COLUMN user_id TEXT")
        if "outcome" not in metrics_columns:
            # every row written before the column existed was a completed turn: nothing
            # else reached the write
            cursor.execute(
                "ALTER TABLE chat_turn_metrics ADD COLUMN outcome TEXT NOT NULL DEFAULT 'complete'"
            )

        # delete_session has to reach this user's rows that carry no session id, and
        # per-user cost aggregation scans on user_id alone
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_turn_metrics_user
            ON chat_turn_metrics(user_id)
        """)

        self._conn.commit()

    @staticmethod
    def _relax_turn_metrics_columns(cursor: sqlite3.Cursor) -> None:
        """Rebuild chat_turn_metrics once so the columns a log-recovered turn cannot know
        accept NULL, and so the row carries its `source`.

        SQLite cannot drop a NOT NULL constraint in place. The rebuild is keyed on wall_ms
        still being NOT NULL, copies whichever of the current columns the old table has (a
        database predating user_id is rebuilt too, its rows keeping NULL there), and runs as
        one explicit transaction so a crash mid-way leaves the old table untouched. The
        indexes are recreated by the IF NOT EXISTS statements that follow in _init_db,
        which is why this runs before them.
        """
        cursor.execute("PRAGMA table_info(chat_turn_metrics)")
        info = cursor.fetchall()
        if not any(row[1] == "wall_ms" and row[3] for row in info):
            return
        present = {row[1] for row in info}
        wanted = [
            "id",
            "session_id",
            "message_id",
            "user_id",
            "iterations",
            "tool_call_count",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_create_tokens",
            "cost_usd",
            "wall_ms",
            "tool_profile",
            "model",
            "created_at",
        ]
        columns = ", ".join(c for c in wanted if c in present)
        cursor.execute("BEGIN")
        try:
            cursor.execute("DROP TABLE IF EXISTS chat_turn_metrics_relaxed")
            cursor.execute(f"CREATE TABLE chat_turn_metrics_relaxed ({_TURN_METRICS_COLUMNS})")
            cursor.execute(
                f"INSERT INTO chat_turn_metrics_relaxed ({columns}) "
                f"SELECT {columns} FROM chat_turn_metrics"
            )
            cursor.execute("DROP TABLE chat_turn_metrics")
            cursor.execute("ALTER TABLE chat_turn_metrics_relaxed RENAME TO chat_turn_metrics")
            cursor.execute("COMMIT")
        except BaseException:
            cursor.execute("ROLLBACK")
            raise
        logger.info("chat_turn_metrics rebuilt with nullable telemetry columns and source")

    def create_session(
        self,
        user_id: str,
        phenotype_code: str | None = None,
        project_id: str | None = None,
    ) -> ChatSession:
        """Create a new chat session, optionally filed into a project.

        Raises ValueError when project_id names a project that is not this
        user's. create_session has no falsy return — it either hands back a
        session or raises — so a rejected project is an exception, matching
        create_project's signal for a name it will not accept.
        """
        session_id = str(uuid.uuid4())
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        if project_id is not None:
            cursor.execute(
                "SELECT id FROM chat_projects WHERE id = ? AND user_id = ?",
                (project_id, user_id),
            )
            if cursor.fetchone() is None:
                raise ValueError("project not found for this user")
        try:
            cursor.execute(
                """
                INSERT INTO chat_sessions (id, user_id, phenotype_code, project_id)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, user_id, phenotype_code, project_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        return ChatSession(
            id=session_id,
            user_id=user_id,
            title=None,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            rating=None,
            comment=None,
            phenotype_code=phenotype_code,
            shared=False,
            project_id=project_id,
        )

    def get_session(self, session_id: str, user_id: str) -> ChatSession | None:
        """Get a session by ID, verifying ownership."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_id, title, created_at, updated_at, rating, comment, phenotype_code,
                   shared, project_id, context_digest, pinned_at
            FROM chat_sessions
            WHERE id = ? AND user_id = ?
            """,
            (session_id, user_id),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def list_sessions(self, user_id: str, limit: int = 50) -> list[ChatSession]:
        """List user's chat sessions, most recent first."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_id, title, created_at, updated_at, rating, comment, phenotype_code,
                   shared, project_id, pinned_at
            FROM chat_sessions
            WHERE user_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        return [self._row_to_session(row) for row in cursor.fetchall()]

    def update_session(
        self,
        session_id: str,
        user_id: str,
        title: str | None = None,
        rating: int | None = None,
        comment: str | None = None,
    ) -> bool:
        """Update session metadata. Returns True if updated."""
        updates = []
        params = []

        if title is not None:
            updates.append("title = ?")
            params.append(title)
        if rating is not None:
            updates.append("rating = ?")
            params.append(rating)
        if comment is not None:
            updates.append("comment = ?")
            params.append(comment)

        if not updates:
            return False

        # a title change alone is not activity: updated_at orders the sidebar, bounds a
        # project's memory window and marks a session for re-analysis
        if rating is not None or comment is not None:
            updates.append("updated_at = CURRENT_TIMESTAMP")
        params.extend([session_id, user_id])

        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                f"""
                UPDATE chat_sessions
                SET {", ".join(updates)}
                WHERE id = ? AND user_id = ?
                """,
                params,
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def touch_session(self, session_id: str) -> None:
        """Update the session's updated_at timestamp."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete a session and its messages. Returns True if deleted."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "DELETE FROM chat_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            )
            deleted = cursor.rowcount > 0
            # chat_turn_metrics carries no foreign key (see _init_db), so the cascade that
            # clears chat_messages and conversation_analysis does not reach it.
            #
            # The first clause is scoped by user_id as well as session_id: session_id is
            # client-supplied, so before record_turn_metrics started rejecting another
            # user's session id another user could have written a row carrying this one,
            # and deleting their row here would be silent loss of somebody else's data.
            # Rows with a NULL user_id are still taken: they are either an unauthenticated
            # deployment's (no ownership exists there) or predate the user_id column, and
            # in both cases nothing else will ever remove them.
            #
            # The second clause covers this user's rows that carry no session id: a turn
            # whose session could not be created before the request, or rows from before
            # the browser sent the ids. Such a row can never be attributed to any session —
            # keeping it would leave a permanent record that this user held a conversation
            # and what it cost, which is exactly what "delete my conversation" is meant to
            # remove. A message id on the row changes nothing: without a session the
            # browser saved no message for it to join to.
            if deleted:
                cursor.execute(
                    """
                    DELETE FROM chat_turn_metrics
                    WHERE (session_id = ? AND (user_id IS ? OR user_id IS NULL))
                       OR (user_id = ? AND session_id IS NULL)
                    """,
                    (session_id, user_id, user_id),
                )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return deleted

    def set_shared(self, session_id: str, user_id: str, shared: bool) -> bool:
        """Set the shared flag on a session. Returns False if user doesn't own it."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "UPDATE chat_sessions SET shared = ? WHERE id = ? AND user_id = ?",
                (shared, session_id, user_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def set_context_digest(self, session_id: str, user_id: str, text: str) -> bool:
        """Write the digest text pinned to a session. First writer wins.

        No-op (returns False) when the session already carries a digest —
        including the empty string — or does not belong to user_id. The digest
        is rendered once and never overwritten.

        The stored value is tri-state: NULL means no render has happened yet,
        '' means a render happened and produced nothing, and text is a real
        digest. A stored '' is a hit, not a miss: this layer offers no way to
        get back to NULL short of moving the session between projects, which
        is why that path nulls the column rather than clearing it to ''.

        A text that is empty after strip() is stored as '' rather than as
        whitespace, so the rendered-empty state has one representation and a
        blank render cannot occupy the slot under a value no caller can match.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        stored = text if text.strip() else ""
        try:
            cursor.execute(
                """
                UPDATE chat_sessions
                SET context_digest = ?
                WHERE id = ? AND user_id = ? AND context_digest IS NULL
                """,
                (stored, session_id, user_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def set_pinned(self, session_id: str, user_id: str, pinned: bool) -> bool:
        """Pin or unpin a session. Owner-only; returns True if a row was updated."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                UPDATE chat_sessions
                SET pinned_at = CASE WHEN ? THEN CURRENT_TIMESTAMP ELSE NULL END
                WHERE id = ? AND user_id = ?
                """,
                (pinned, session_id, user_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def create_project(self, user_id: str, name: str) -> ChatProject:
        """Create a project for user_id.

        Raises ValueError on a blank name or when the user already holds
        PROJECTS_MAX_PER_USER non-archived projects. Archived projects are not
        counted: they are out of the sidebar the cap exists to keep usable.
        """
        clean = name.strip()
        if not clean:
            raise ValueError("project name must not be empty")

        project_id = str(uuid.uuid4())
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            # the count is read before the INSERT opens a write transaction, so two
            # concurrent creates by the same user can both see room and leave 21. The
            # cap is a UI comfort limit, not an invariant anything reads back, so it is
            # not worth a lock or a trigger
            cursor.execute(
                "SELECT COUNT(*) FROM chat_projects WHERE user_id = ? AND archived_at IS NULL",
                (user_id,),
            )
            if cursor.fetchone()[0] >= PROJECTS_MAX_PER_USER:
                raise ValueError(f"at most {PROJECTS_MAX_PER_USER} projects per user")
            cursor.execute(
                "INSERT INTO chat_projects (id, user_id, name) VALUES (?, ?, ?)",
                (project_id, user_id, clean),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        cursor.execute(
            "SELECT id, user_id, name, created_at, updated_at, archived_at "
            "FROM chat_projects WHERE id = ?",
            (project_id,),
        )
        return self._row_to_project(cursor.fetchone())

    def list_projects(self, user_id: str) -> list[ChatProject]:
        """List the user's non-archived projects, most recently used first.

        Ordered by last_activity_at — the newest updated_at among the sessions
        filed in the project — falling back to the project row's own
        updated_at, which only a rename touches, for a project with no
        sessions. Deriving it here rather than stamping the project row on
        every file, unfile and turn keeps the write path untouched; the cost is
        one LEFT JOIN over a list the cap holds to PROJECTS_MAX_PER_USER rows.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT p.id, p.user_id, p.name, p.created_at, p.updated_at, p.archived_at,
                   MAX(s.updated_at) AS last_activity_at,
                   COUNT(s.id) AS session_count
            FROM chat_projects p
            LEFT JOIN chat_sessions s
              ON s.project_id = p.id AND s.user_id = p.user_id
            WHERE p.user_id = ? AND p.archived_at IS NULL
            GROUP BY p.id
            ORDER BY COALESCE(last_activity_at, p.updated_at) DESC, p.id DESC
            """,
            (user_id,),
        )
        return [self._row_to_project(row) for row in cursor.fetchall()]

    def rename_project(self, user_id: str, project_id: str, name: str) -> bool:
        """Rename a project. Returns False when it is not this user's."""
        clean = name.strip()
        if not clean:
            raise ValueError("project name must not be empty")
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                UPDATE chat_projects
                SET name = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND user_id = ?
                """,
                (clean, project_id, user_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def delete_project(self, user_id: str, project_id: str) -> bool:
        """Delete a project, unfiling its sessions. Returns False if it is not this user's.

        The sessions survive as unfiled conversations; only the grouping goes.
        Their context_digest is left as it stands: this layer only ever nulls
        it on a move between projects, and an unfiled session that is filed
        somewhere later goes through set_session_project, which nulls it then.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "DELETE FROM chat_projects WHERE id = ? AND user_id = ?",
                (project_id, user_id),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                cursor.execute(
                    """
                    UPDATE chat_sessions
                    SET project_id = NULL
                    WHERE project_id = ? AND user_id = ?
                    """,
                    (project_id, user_id),
                )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return deleted

    def delete_project_with_sessions(self, user_id: str, project_id: str) -> bool:
        """Delete a project and every session filed in it. Returns False if not this user's.

        Each session goes through delete_session, so the message cascade and the
        chat_turn_metrics deletion that carries no foreign key both happen. That
        means one transaction per session rather than one for the whole call: a
        failure partway through leaves the sessions already removed gone and the
        project itself still there, which is a state the user can retry from.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM chat_projects WHERE id = ? AND user_id = ?",
            (project_id, user_id),
        )
        if cursor.fetchone() is None:
            return False

        cursor.execute(
            "SELECT id FROM chat_sessions WHERE project_id = ? AND user_id = ?",
            (project_id, user_id),
        )
        for row in cursor.fetchall():
            self.delete_session(row["id"], user_id)

        return self.delete_project(user_id, project_id)

    def set_session_project(self, user_id: str, session_id: str, project_id: str | None) -> bool:
        """File a session into a project, or unfile it with project_id=None.

        Both ends are owner-checked: returns False when the session is not this
        user's, or when a named project is not. context_digest is nulled so the
        next turn renders one from the sessions of the project the conversation
        now belongs to; the stored digest describes the old grouping.

        Re-filing a session where it already is (None -> None included) is a
        no-op that returns True: nothing about the grouping changed, so the
        digest rendered for that grouping is still the right one and throwing
        it away would buy a re-render for nothing.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        if project_id is not None:
            cursor.execute(
                "SELECT id FROM chat_projects WHERE id = ? AND user_id = ?",
                (project_id, user_id),
            )
            if cursor.fetchone() is None:
                return False
        cursor.execute(
            "SELECT project_id FROM chat_sessions WHERE id = ? AND user_id = ?",
            (session_id, user_id),
        )
        current = cursor.fetchone()
        if current is None:
            return False
        if current["project_id"] == project_id:
            return True
        try:
            cursor.execute(
                """
                UPDATE chat_sessions
                SET project_id = ?, context_digest = NULL
                WHERE id = ? AND user_id = ?
                """,
                (project_id, session_id, user_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def list_sessions_in_project(
        self, user_id: str, project_id: str, limit: int = 50
    ) -> list[ChatSession]:
        """List the user's sessions filed in a project, most recent first."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_id, title, created_at, updated_at, rating, comment, phenotype_code,
                   shared, project_id, pinned_at
            FROM chat_sessions
            WHERE user_id = ? AND project_id = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (user_id, project_id, limit),
        )
        return [self._row_to_session(row) for row in cursor.fetchall()]

    def get_recent_sessions_for_digest(
        self,
        user_id: str,
        limit: int,
        project_id: str | None = None,
        include_pinned: bool = True,
        exclude_session_id: str | None = None,
    ) -> list[dict]:
        """Return this user's own sessions for digest rendering, newest first.

        Each dict carries id, title, created_at, updated_at, phenotype_code,
        pinned_at, first_user_message (the opening user turn's content), and
        assistant_content_json (that session's assistant messages' content_json,
        in conversation order). tool_results_json is not fetched.

        limit bounds the recency window by updated_at. With include_pinned, a
        pinned session (pinned_at NOT NULL) is still returned even when it
        falls outside that window, so a session pinned weeks ago keeps
        surfacing. exclude_session_id drops the session currently being
        started, which has no history of its own yet. Only user_id's own
        sessions are considered, never another user's shared sessions.

        project_id restricts BOTH the recency window and the pinned set to that
        project: a pin is a statement about a conversation inside a project, so
        a session pinned in another project must not leak into this project's
        memory. Callers scoping memory to a project pass project_id;
        project_id=None is the unrestricted window over all of the user's
        sessions, filed or not.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()

        conditions = ["user_id = ?"]
        where_params: list = [user_id]
        if project_id is not None:
            conditions.append("project_id = ?")
            where_params.append(project_id)
        if exclude_session_id is not None:
            conditions.append("id != ?")
            where_params.append(exclude_session_id)
        where = " AND ".join(conditions)
        pinned_clause = "OR pinned_at IS NOT NULL" if include_pinned else ""

        # id DESC because updated_at is CURRENT_TIMESTAMP and has one-second resolution: the
        # digest rendered from this list must be byte-stable, so ties must resolve the same
        # way every run, both for which rows make the limit and for the order they're returned in
        cursor.execute(
            f"""
            SELECT id, title, created_at, updated_at, phenotype_code, pinned_at
            FROM chat_sessions
            WHERE {where}
              AND (
                id IN (
                    SELECT id FROM chat_sessions
                    WHERE {where}
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                )
                {pinned_clause}
              )
            ORDER BY updated_at DESC, id DESC
            """,
            where_params + where_params + [limit],
        )
        session_rows = cursor.fetchall()
        if not session_rows:
            return []

        session_ids = [row["id"] for row in session_rows]
        placeholders = ",".join("?" for _ in session_ids)
        cursor.execute(
            f"""
            SELECT session_id, role, content, content_json
            FROM chat_messages
            WHERE session_id IN ({placeholders}) AND role IN ('user', 'assistant')
            ORDER BY session_id, created_at ASC, rowid ASC
            """,
            session_ids,
        )
        first_user_message: dict[str, str] = {}
        assistant_content_json: dict[str, list[str]] = dd(list)
        for row in cursor.fetchall():
            sid = row["session_id"]
            if row["role"] == "user" and sid not in first_user_message:
                first_user_message[sid] = row["content"]
            elif row["role"] == "assistant" and row["content_json"]:
                assistant_content_json[sid].append(row["content_json"])

        return [
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "phenotype_code": row["phenotype_code"],
                "pinned_at": row["pinned_at"],
                "first_user_message": first_user_message.get(row["id"]),
                "assistant_content_json": assistant_content_json.get(row["id"], []),
            }
            for row in session_rows
        ]

    def get_session_for_access(
        self, session_id: str, user_id: str
    ) -> tuple[ChatSession, bool] | None:
        """Get a session if user owns it or it is shared.

        Returns (session, is_owner) or None if not accessible.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_id, title, created_at, updated_at, rating, comment, phenotype_code,
                   shared, project_id, context_digest, pinned_at
            FROM chat_sessions
            WHERE id = ?
            """,
            (session_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        session = self._row_to_session(row)
        if session.user_id == user_id:
            return (session, True)
        if session.shared:
            # both describe how the owner keeps their OWN conversations — the digest
            # indexes the others, the project names the group — so a shared
            # (non-owner) reader must never see either
            session.context_digest = None
            session.project_id = None
            return (session, False)
        return None

    def add_message(
        self,
        session_id: str,
        message_id: str,
        role: str,
        content: str,
        content_json: str | None = None,
        literature_backend: str | None = None,
        tool_profile: str | None = None,
        tool_results_json: str | None = None,
        instruction_set_id: str | None = None,
        verbosity: str | None = None,
    ) -> ChatMessageRecord:
        """Add a message to a session. If message ID already exists, update it."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        # both DMLs and the commit share one try: the message and the session's updated_at have
        # to land together, so a failure in either has to leave neither behind
        try:
            cursor.execute(
                """
                INSERT INTO chat_messages (id, session_id, role, content, content_json, literature_backend, tool_profile, tool_results_json, instruction_set_id, verbosity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    content = excluded.content,
                    content_json = excluded.content_json,
                    literature_backend = excluded.literature_backend,
                    tool_profile = excluded.tool_profile,
                    tool_results_json = excluded.tool_results_json,
                    instruction_set_id = excluded.instruction_set_id,
                    verbosity = excluded.verbosity
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    content_json,
                    literature_backend,
                    tool_profile,
                    tool_results_json,
                    instruction_set_id,
                    verbosity,
                ),
            )
            # also touch the session
            cursor.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        return ChatMessageRecord(
            id=message_id,
            session_id=session_id,
            role=role,
            content=content,
            created_at=datetime.now(),
            thumbs_up=None,
            content_json=content_json,
            literature_backend=literature_backend,
            tool_profile=tool_profile,
            tool_results_json=tool_results_json,
            instruction_set_id=instruction_set_id,
            verbosity=verbosity,
        )

    def get_messages(self, session_id: str) -> list[ChatMessageRecord]:
        """Get all messages for a session, ordered by creation time."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, session_id, role, content, created_at, thumbs_up,
                   content_json, literature_backend, tool_profile, tool_results_json,
                   instruction_set_id, verbosity
            FROM chat_messages
            WHERE session_id = ?
            -- rowid breaks the tie: created_at comes from CURRENT_TIMESTAMP and has one-second
            -- resolution, so two messages in the same second are otherwise unordered and the
            -- engine may return them either way round. rowid is insertion order, which is the
            -- order the conversation happened in. Consumers that ask "which was last" depend on
            -- this (genetics-results-suite-uvh 9)
            ORDER BY created_at ASC, rowid ASC
            """,
            (session_id,),
        )
        return [self._row_to_message(row) for row in cursor.fetchall()]

    def get_session_costs(self) -> dict[str, float]:
        """Recorded cost of every session that has an attributed turn, keyed by session id.

        One query for the whole table rather than one per listed session: the admin list is
        fetched unpaged. A session absent from the result has no turn carrying its id —
        which for turns recovered from log lines without a session prefix is not the same
        as having cost nothing, so callers show it as unknown rather than 0.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT session_id, SUM(cost_usd) AS usd
            FROM chat_turn_metrics
            WHERE session_id IS NOT NULL
            GROUP BY session_id
            """
        )
        return {row["session_id"]: row["usd"] for row in cursor.fetchall()}

    def get_message_counts(self) -> dict[str, int]:
        """Number of messages in every session that has any, keyed by session id.

        Answered from the session index alone: counting through get_messages would load every
        stored tool result, which is what made the unpaged admin list take seconds.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute("SELECT session_id, COUNT(*) AS n FROM chat_messages GROUP BY session_id")
        return {row["session_id"]: row["n"] for row in cursor.fetchall()}

    def get_latest_instruction_set_ids(self) -> dict[str, str]:
        """Instruction set id on the last message that recorded one, keyed by session id.

        The selector can move mid-conversation, so the newest one is what was in force when the
        session ended. Sessions where no message recorded a set are absent.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT session_id, instruction_set_id
            -- pinned: left to itself the planner prefers the wider session index, which does
            -- not hold the column and so reads every message
            FROM chat_messages INDEXED BY idx_chat_messages_instruction_set
            WHERE instruction_set_id IS NOT NULL AND instruction_set_id != ''
            ORDER BY session_id, created_at, rowid
            """
        )
        # later rows overwrite earlier ones, leaving the last
        return {row["session_id"]: row["instruction_set_id"] for row in cursor.fetchall()}

    def get_first_user_message(self, session_id: str) -> str | None:
        """Get the first user message content for preview."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT content FROM chat_messages
            WHERE session_id = ? AND role = 'user'
            ORDER BY created_at ASC
            LIMIT 1
            """,
            (session_id,),
        )
        row = cursor.fetchone()
        return row["content"] if row else None

    def rate_message(self, message_id: str, thumbs_up: bool | None) -> bool:
        """Rate a message with thumbs up/down. Returns True if updated."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "UPDATE chat_messages SET thumbs_up = ? WHERE id = ?",
                (thumbs_up, message_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def add_attachment(
        self,
        attachment_id: str,
        session_id: str,
        file_name: str,
        file_type: str,
        mime_type: str,
        file_size: int,
        storage_path: str,
        text_path: str | None = None,
    ) -> ChatAttachment:
        """Add an attachment to a session."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO chat_attachments (id, session_id, file_name, file_type, mime_type, file_size, storage_path, text_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attachment_id,
                    session_id,
                    file_name,
                    file_type,
                    mime_type,
                    file_size,
                    storage_path,
                    text_path,
                ),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return ChatAttachment(
            id=attachment_id,
            session_id=session_id,
            file_name=file_name,
            file_type=file_type,
            mime_type=mime_type,
            file_size=file_size,
            storage_path=storage_path,
            created_at=datetime.now(),
            text_path=text_path,
        )

    def get_attachment(self, attachment_id: str, session_id: str) -> ChatAttachment | None:
        """Get an attachment by ID, verifying session ownership."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, session_id, file_name, file_type, mime_type, file_size, storage_path, created_at, text_path
            FROM chat_attachments
            WHERE id = ? AND session_id = ?
            """,
            (attachment_id, session_id),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_attachment(row)

    def get_session_attachments(self, session_id: str) -> list[ChatAttachment]:
        """Get all attachments for a session."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, session_id, file_name, file_type, mime_type, file_size, storage_path, created_at, text_path
            FROM chat_attachments
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            (session_id,),
        )
        return [self._row_to_attachment(row) for row in cursor.fetchall()]

    def delete_attachment(self, attachment_id: str, session_id: str) -> bool:
        """Delete an attachment. Returns True if deleted."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "DELETE FROM chat_attachments WHERE id = ? AND session_id = ?",
                (attachment_id, session_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return cursor.rowcount > 0

    def list_all_sessions(
        self,
        limit: int = 50,
        offset: int = 0,
        user_filter: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        session_id_filter: str | None = None,
        disposition: str | None = None,
        rating: int | None = None,
        success_label: str | None = None,
        min_issues: int | None = None,
        unrated: bool = False,
    ) -> tuple[list[ChatSession], int]:
        """List all sessions across all users with optional filters.

        Joins conversation_analysis so each returned ChatSession carries its
        analysis fields (disposition, llm_quality_score, success_label,
        issue_count, issue_categories). Sessions without an analysis row are
        still returned with NULL/empty analysis fields.

        Optional analysis filters (default None = no filter):
          disposition: exact match on llm_disposition
          rating: exact match on llm_quality_score (1-5)
          success_label: exact match on success_label
          min_issues: keep only sessions whose issue_count >= this value
          unrated: keep only sessions with no llm_quality_score (NULL); this is
            the "NA" rating case — a session with no analysis row OR an analysis
            row whose llm_quality_score is NULL. Mutually exclusive with `rating`.

        Returns (sessions, total_count) for pagination. The total count
        applies the same filters as the page query.
        """
        # issue_count is a scalar so it filters in WHERE without a GROUP BY;
        # keeping it a correlated subquery preserves the simple count/paginate shape
        issue_count_expr = "(SELECT COUNT(*) FROM conversation_issue ci WHERE ci.session_id = s.id)"

        conditions = []
        params: list = []

        if user_filter:
            conditions.append("s.user_id LIKE ?")
            params.append(f"%{user_filter}%")
        if date_from:
            conditions.append("s.created_at >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("s.created_at <= ?")
            params.append(date_to + " 23:59:59")
        if session_id_filter:
            conditions.append("s.id LIKE ?")
            params.append(f"%{session_id_filter}%")
        if disposition is not None:
            conditions.append("a.llm_disposition = ?")
            params.append(disposition)
        if rating is not None:
            conditions.append("a.llm_quality_score = ?")
            params.append(rating)
        if unrated:
            conditions.append("a.llm_quality_score IS NULL")
        if success_label is not None:
            conditions.append("a.success_label = ?")
            params.append(success_label)
        if min_issues is not None:
            conditions.append(f"{issue_count_expr} >= ?")
            params.append(min_issues)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT COUNT(*) as cnt
            FROM chat_sessions s
            LEFT JOIN conversation_analysis a ON a.session_id = s.id
            {where}
            """,
            params,
        )
        total = cursor.fetchone()["cnt"]

        # no context_digest, for the same reason as get_session_any_user
        cursor.execute(
            f"""
            SELECT s.id, s.user_id, s.title, s.created_at, s.updated_at,
                   s.rating, s.comment, s.phenotype_code, s.shared,
                   a.llm_disposition AS disposition,
                   a.llm_quality_score AS llm_quality_score,
                   a.success_label AS success_label,
                   {issue_count_expr} AS issue_count,
                   (SELECT GROUP_CONCAT(DISTINCT category)
                    FROM conversation_issue ci WHERE ci.session_id = s.id) AS issue_categories
            FROM chat_sessions s
            LEFT JOIN conversation_analysis a ON a.session_id = s.id
            {where}
            ORDER BY s.updated_at DESC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        )
        sessions = [self._row_to_session(row) for row in cursor.fetchall()]
        return sessions, total

    def list_all_analysis_rows(self) -> list[dict]:
        """Return raw per-conversation analysis rows for the quality plots.

        One row per session that has an analysis row, ordered by created_at.
        Each row carries: session_id, created_at, llm_quality_score,
        llm_disposition, success_label, and issue_categories (a list of
        distinct category strings, empty when the session has no issues).
        Aggregation is left to the client (no GROUP BY here).
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.id AS session_id, s.created_at AS created_at,
                   a.llm_quality_score AS llm_quality_score,
                   a.llm_disposition AS llm_disposition,
                   a.success_label AS success_label,
                   (SELECT GROUP_CONCAT(DISTINCT category)
                    FROM conversation_issue ci WHERE ci.session_id = s.id) AS issue_categories
            FROM conversation_analysis a
            JOIN chat_sessions s ON s.id = a.session_id
            ORDER BY s.created_at ASC
            """
        )
        rows = []
        for row in cursor.fetchall():
            cats = row["issue_categories"]
            rows.append(
                {
                    "session_id": row["session_id"],
                    "created_at": row["created_at"],
                    "llm_quality_score": row["llm_quality_score"],
                    "llm_disposition": row["llm_disposition"],
                    "success_label": row["success_label"],
                    "issue_categories": cats.split(",") if cats else [],
                }
            )
        return rows

    def get_session_any_user(self, session_id: str) -> ChatSession | None:
        """Get a session by ID without user ownership check (admin use)."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        # context_digest is not selected: it only indexes the owner's other sessions, whose
        # full transcripts an admin can already open
        cursor.execute(
            """
            SELECT id, user_id, title, created_at, updated_at, rating, comment, phenotype_code, shared
            FROM chat_sessions WHERE id = ?
            """,
            (session_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def fork_session(self, source_session_id: str, target_user_id: str) -> ChatSession | None:
        """Fork a shared session for another user.

        Copies the session and all messages with new UUIDs.
        Does NOT copy attachments, and does not carry over the source owner's
        project_id or context_digest: both describe how that user organizes and
        indexes their own conversations, and the fork belongs to someone else.
        Returns the new ChatSession, or None if source is not shared/not found.
        """
        source = self.get_session_any_user(source_session_id)
        if source is None or not source.shared:
            return None

        title = f"Fork of: {source.title or 'Untitled'}"
        new_session_id = str(uuid.uuid4())
        now = datetime.now()

        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        # the whole fork is one transaction: a failure partway through the message copy would
        # otherwise leave a session holding a truncated conversation
        try:
            cursor.execute(
                """
                INSERT INTO chat_sessions (id, user_id, title, phenotype_code)
                VALUES (?, ?, ?, ?)
                """,
                (new_session_id, target_user_id, title, source.phenotype_code),
            )

            # copy messages preserving order
            cursor.execute(
                """
                SELECT role, content, content_json, literature_backend, tool_profile, tool_results_json,
                       instruction_set_id, verbosity
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY created_at ASC
                """,
                (source_session_id,),
            )
            for row in cursor.fetchall():
                new_msg_id = str(uuid.uuid4())
                cursor.execute(
                    """
                    INSERT INTO chat_messages (id, session_id, role, content, content_json, literature_backend, tool_profile, tool_results_json, instruction_set_id, verbosity)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_msg_id,
                        new_session_id,
                        row["role"],
                        row["content"],
                        row["content_json"],
                        row["literature_backend"],
                        row["tool_profile"],
                        row["tool_results_json"],
                        row["instruction_set_id"],
                        row["verbosity"],
                    ),
                )

            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        return ChatSession(
            id=new_session_id,
            user_id=target_user_id,
            title=title,
            created_at=now,
            updated_at=now,
            rating=None,
            comment=None,
            phenotype_code=source.phenotype_code,
            shared=False,
        )

    @staticmethod
    def _split_lead_in(
        cursor: sqlite3.Cursor, table: str, days: int, rows: list[dict], zero: dict
    ) -> tuple[list[dict], list[dict]]:
        """Split daily rows reaching _LEAD_IN_DAYS before the window into (lead_in, in_window).

        The lead-in is what a trailing average needs to be right from the window's first day. It
        is zero-filled, because a quiet day is a real zero to that average, and empty when
        nothing was recorded before the window, because those days are not.
        """
        cursor.execute("SELECT date('now', ?) AS start", (f"-{days} days",))
        start = cursor.fetchone()["start"]
        in_window = [r for r in rows if r["date"] >= start]
        cursor.execute(f"SELECT 1 FROM {table} WHERE created_at < ? LIMIT 1", (start,))
        if cursor.fetchone() is None:
            return [], in_window
        by_date = {r["date"]: r for r in rows}
        first = date.fromisoformat(start)
        lead_dates = [(first - timedelta(days=n)).isoformat() for n in range(_LEAD_IN_DAYS, 0, -1)]
        return [by_date.get(d, {"date": d, **zero}) for d in lead_dates], in_window

    def get_usage_analytics(self, period: str = "week") -> dict:
        """Daily unique users and conversation counts for the period, as `data`, and the same
        for the days just before it, as `lead_in` (see _split_lead_in).

        period: 'week' (7 days), 'month' (30 days), or 'year' (365 days)
        """
        days = _ANALYTICS_PERIOD_DAYS.get(period, 7)
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT date(created_at) as day,
                   COUNT(DISTINCT user_id) as unique_users,
                   COUNT(*) as conversations
            FROM chat_sessions
            WHERE created_at >= date('now', ?)
            GROUP BY date(created_at)
            ORDER BY day ASC
            """,
            (f"-{days + _LEAD_IN_DAYS} days",),
        )
        rows = [
            {
                "date": row["day"],
                "unique_users": row["unique_users"],
                "conversations": row["conversations"],
            }
            for row in cursor.fetchall()
        ]
        lead_in, data = self._split_lead_in(
            cursor, "chat_sessions", days, rows, {"unique_users": 0, "conversations": 0}
        )
        return {"lead_in": lead_in, "data": data}

    def get_cost_analytics(self, period: str = "week") -> dict:
        """LLM spend over the period: per day, and per user next to that user's conversations.

        Both halves use the same window, `created_at >= date('now', -N days)`, as
        get_usage_analytics, so the Cost and usage tab's plot and table agree with the Conversations
        tab's plot about which days are in. The two halves count different things on
        purpose: `usd` sums every turn recorded in the window, while `conversations` and
        `avg_messages` describe the sessions *created* in it — a turn taken this week in a
        conversation opened last month is this week's spend but not this week's
        conversation. A user therefore appears with spend and no conversations, or the
        reverse, and both are correct.

        Rows of chat_turn_metrics predating the user_id column carry NULL there; they are
        grouped under "(unknown)" rather than dropped, so the table's total matches the plot.
        """
        days = _ANALYTICS_PERIOD_DAYS.get(period, 7)
        since = (f"-{days} days",)
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT date(created_at) AS day, SUM(cost_usd) AS usd
            FROM chat_turn_metrics
            WHERE created_at >= date('now', ?)
            GROUP BY day
            ORDER BY day ASC
            """,
            (f"-{days + _LEAD_IN_DAYS} days",),
        )
        lead_in, daily = self._split_lead_in(
            cursor,
            "chat_turn_metrics",
            days,
            [{"date": row["day"], "usd": row["usd"]} for row in cursor.fetchall()],
            {"usd": 0.0},
        )

        users: dict[str, dict] = {}

        def entry(user_id: str | None) -> dict:
            key = user_id or "(unknown)"
            return users.setdefault(
                key,
                {
                    "user": key,
                    "conversations": 0,
                    "avg_messages": 0.0,
                    "max_messages": 0,
                    "usd": 0.0,
                    "avg_usd": None,
                    "max_usd": None,
                },
            )

        # one row per session opened in the window: its message count and the cost of every
        # turn attributed to it, whenever that turn ran — a conversation's cost is the whole
        # conversation's. The per-conversation USD figures average over sessions that have at
        # least one attributed turn, and are None for a user with none: a session whose turns
        # were recovered from log lines that carried no session id would otherwise count as a
        # free conversation and drag the mean down.
        cursor.execute(
            """
            SELECT s.user_id,
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS messages,
                   (SELECT SUM(cost_usd) FROM chat_turn_metrics t WHERE t.session_id = s.id) AS usd
            FROM chat_sessions s
            WHERE s.created_at >= date('now', ?)
            """,
            since,
        )
        messages_by_user: dict[str, list[int]] = {}
        usd_by_user: dict[str, list[float]] = {}
        for row in cursor.fetchall():
            key = entry(row["user_id"])["user"]
            messages_by_user.setdefault(key, []).append(row["messages"])
            if row["usd"] is not None:
                usd_by_user.setdefault(key, []).append(row["usd"])
        for key, counts in messages_by_user.items():
            e = users[key]
            e["conversations"] = len(counts)
            e["avg_messages"] = sum(counts) / len(counts)
            e["max_messages"] = max(counts)
        for key, costs in usd_by_user.items():
            e = users[key]
            e["avg_usd"] = sum(costs) / len(costs)
            e["max_usd"] = max(costs)

        cursor.execute(
            """
            SELECT user_id, SUM(cost_usd) AS usd
            FROM chat_turn_metrics
            WHERE created_at >= date('now', ?)
            GROUP BY user_id
            """,
            since,
        )
        for row in cursor.fetchall():
            entry(row["user_id"])["usd"] = row["usd"]

        return {
            "lead_in": lead_in,
            "daily": daily,
            "users": sorted(users.values(), key=lambda u: (-u["usd"], u["user"])),
        }

    def list_sessions_with_comments(self) -> list[dict]:
        """List sessions with non-empty comments, ordered by created_at DESC.

        Returns dicts with user_id, comment, created_at, session_id for use
        in the unified admin feedback feed.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        # id DESC because created_at is CURRENT_TIMESTAMP and has one-second resolution: sessions
        # commented inside one second tie on it and SQLite is then free to return them in either
        # order. This listing is half of the paginated admin feedback feed, whose page boundary
        # can only be stable if each source's own order is
        cursor.execute(
            """
            SELECT user_id, comment, created_at, id as session_id
            FROM chat_sessions
            WHERE comment IS NOT NULL AND comment != ''
            ORDER BY created_at DESC, id DESC
            """
        )
        # aware UTC, matching what llm_config_db's list_all_user_comments returns for the other
        # half of the feed: the merge sorts on isoformat() of these, and one side rendering a
        # +00:00 suffix the other lacks would order a cross-source tie by the suffix rather than
        # by the (source, id) tiebreak that is there to decide it
        return [
            {
                "user_id": row["user_id"],
                "comment": row["comment"],
                "created_at": self._as_utc_or_epoch(row["created_at"]),
                "session_id": row["session_id"],
            }
            for row in cursor.fetchall()
        ]

    def record_rate_limit_request(self, user_id: str, ts: float, keep_seconds: float) -> None:
        """Persist one admitted request and drop the rows no window can still reach."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        try:
            conn.execute(
                "INSERT INTO rate_limit_requests (user_id, ts) VALUES (?, ?)", (user_id, ts)
            )
            conn.execute("DELETE FROM rate_limit_requests WHERE ts <= ?", (ts - keep_seconds,))
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def get_wrapped(self, user_id: str) -> tuple[int, dict] | None:
        """The user's most recent year-in-review as (year, content), or None."""
        row = self._conn.execute(
            "SELECT year, content_json FROM user_wrapped WHERE user_id = ? "
            "ORDER BY year DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def set_wrapped(self, user_id: str, year: int, content: dict) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO user_wrapped (user_id, year, content_json) VALUES (?, ?, ?)",
            (user_id, year, json.dumps(content)),
        )
        self._conn.commit()

    def delete_wrapped(self, user_id: str, year: int) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM user_wrapped WHERE user_id = ? AND year = ?", (user_id, year)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def list_wrapped(self) -> list[tuple[str, int, str]]:
        """(user_id, year, created_at) for every stored year-in-review."""
        return [
            tuple(row)
            for row in self._conn.execute(
                "SELECT user_id, year, created_at FROM user_wrapped ORDER BY year, user_id"
            )
        ]

    def load_rate_limit_requests(self, since: float) -> dict[str, list[float]]:
        """Request times per user, for the limiter to restore its windows from."""
        requests: dict[str, list[float]] = {}
        for user_id, ts in self._conn.execute(
            "SELECT user_id, ts FROM rate_limit_requests WHERE ts > ? ORDER BY ts", (since,)
        ):
            requests.setdefault(user_id, []).append(ts)
        return requests

    def record_turn_metrics(
        self,
        *,
        session_id: str | None,
        message_id: str | None,
        user_id: str | None,
        iterations: int,
        tool_call_count: int,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_create_tokens: int,
        cost_usd: float,
        wall_ms: int,
        tool_profile: str | None = None,
        model: str | None = None,
        outcome: str = "complete",
        source: str = "live",
    ) -> str | None:
        """Record the cost and roundtrip profile of one assistant turn.

        `outcome` is 'complete' for a turn that finished and the failure kind for one that
        did not; see the table comment in _init_db for what an abnormal row's figures mean.

        A single INSERT under its own commit: this runs while an SSE stream is open and
        the database file sits on a volume shared with the nightly analysis job, so the
        write must not extend over anything else. Re-recording the same message_id
        overwrites rather than raising, mirroring add_message's upsert.

        message_id is client-supplied and globally unique only by convention, so the
        upsert is scoped to user_id: without that, anyone could send another user's
        message_id and have their own turn's numbers overwrite that user's row, zeroing
        its cost and reassigning its session. The DO UPDATE's WHERE makes the conflicting
        write a no-op instead — nothing is inserted and nothing is overwritten. `IS` and
        not `=` so that a NULL user_id still matches itself: `NULL = NULL` is NULL, which
        would turn every re-record of a row carrying no user — the rows predating the
        user_id column, or any in-process caller that passes None — into a silent no-op.

        session_id is client-supplied on the same footing and gets the same treatment: the
        INSERT is conditional on the id not naming a chat_sessions row owned by somebody
        else, so one user cannot tag their turn's cost onto another user's conversation.
        A session id that names NO chat_sessions row is still accepted, and the reason is
        what the guard is FOR, not any client's timing: an id nobody owns violates nobody's
        ownership, while requiring a known row would silently drop the cost of every turn
        whose session row is absent at write time — session creation failed, or the
        conversation was deleted while the turn was still streaming — and bias every figure
        derived from this table. It is no longer true, and must not be re-derived from, the
        reason this once gave: since genetics-results-suite-vda the browser resolves the
        session BEFORE the request (LLMChat.tsx), because session_id became the `sid` claim
        of the per-execution sandbox credential. Do not tighten this to require a known
        session on the strength of that obsolete premise.

        The check is skipped when user_id is NULL, which nothing in the service can reach:
        chat_api's /chat/v1/chat is the only caller of stream_chat, it is not @is_public,
        and its `user` comes from Depends(auth_required) — which returns "anonymous", not
        None, when auth is disabled. NULL is therefore an in-process-caller-only state.

        Returns the row id, or None when the write was rejected as another user's row or
        another user's session.
        """
        row_id = str(uuid.uuid4())
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        try:
            # user_id=None opts this call out of the session-ownership guard: the NOT
            # EXISTS below is gated on `? IS NOT NULL`. Nothing reachable from the API can
            # do that (see the docstring), but an in-process caller that passes None would
            # disable the guard for itself silently, and no test would fail.
            cursor.execute(
                """
                INSERT INTO chat_turn_metrics (
                    id, session_id, message_id, user_id, iterations, tool_call_count,
                    input_tokens, output_tokens, cache_read_tokens, cache_create_tokens,
                    cost_usd, wall_ms, tool_profile, model, outcome, source
                )
                SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM chat_sessions
                    WHERE id = ? AND ? IS NOT NULL AND user_id IS NOT ?
                )
                ON CONFLICT(message_id) WHERE message_id IS NOT NULL DO UPDATE SET
                    session_id = excluded.session_id,
                    iterations = excluded.iterations,
                    tool_call_count = excluded.tool_call_count,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    cache_create_tokens = excluded.cache_create_tokens,
                    cost_usd = excluded.cost_usd,
                    wall_ms = excluded.wall_ms,
                    tool_profile = excluded.tool_profile,
                    model = excluded.model,
                    outcome = excluded.outcome
                WHERE chat_turn_metrics.user_id IS excluded.user_id
                """,
                (
                    row_id,
                    session_id,
                    message_id,
                    user_id,
                    iterations,
                    tool_call_count,
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_create_tokens,
                    cost_usd,
                    wall_ms,
                    tool_profile,
                    model,
                    outcome,
                    source,
                    session_id,
                    user_id,
                    user_id,
                ),
            )
            written = cursor.rowcount > 0
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        if not written:
            # Both guards land here with rowcount 0 and SQLite cannot say which fired, but
            # the arguments narrow it without asking the database: a NULL message_id cannot
            # trip the upsert guard (its ON CONFLICT is scoped by the partial index `WHERE
            # message_id IS NOT NULL`), and a NULL user_id cannot trip the session guard.
            if message_id is None:
                cause = f"session_id={session_id} belongs to a different user"
            elif user_id is None:
                cause = f"message_id={message_id} is already recorded for a different user"
            else:
                cause = (
                    f"either message_id={message_id} is already recorded for a different "
                    f"user or session_id={session_id} belongs to a different user — both "
                    f"guards were eligible for this write"
                )
            logger.warning(f"Turn metrics rejected for user {user_id}: {cause}")
            return None
        return row_id

    def get_turn_metrics(self, session_id: str) -> list[dict]:
        """Return the recorded turn metrics for a session, oldest first."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, session_id, message_id, user_id, iterations, tool_call_count,
                   input_tokens, output_tokens, cache_read_tokens, cache_create_tokens,
                   cost_usd, wall_ms, tool_profile, model, source, outcome, created_at
            FROM chat_turn_metrics
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            (session_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def backfill_turn_metrics_from_log(self, turns: list[dict]) -> dict[str, int]:
        """Insert turns recovered from "Chat complete:" log lines as source='log' rows.

        Each turn is a dict with `log_id` (the log entry's insertId), `created_at` (the log
        timestamp, "YYYY-MM-DD HH:MM:SS" UTC like CURRENT_TIMESTAMP writes), `user_id`,
        `session_id` (None when the line predates the session prefix or says "unknown"),
        `model`, `iterations`, `input_tokens`, `output_tokens` and `cost_usd`.

        Idempotent two ways. The row id is derived from the log entry's insertId, so the
        same export run twice inserts nothing the second time (INSERT OR IGNORE on the
        primary key). And no line at or after the earliest live row is taken: one live
        'complete' row exists exactly when one "Chat complete:" line does, so from that
        instant on the table is already complete and a log row would double-count the
        turn. A database with no live rows yet takes every line.

        The unknowable columns — tool_call_count, the cache token counts, wall_ms — are
        left NULL rather than written as 0; see the table comment in _init_db.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute("SELECT MIN(created_at) FROM chat_turn_metrics WHERE source = 'live'")
        live_from = cursor.fetchone()[0]

        inserted = existing = after_live = 0
        try:
            for t in turns:
                if live_from is not None and t["created_at"] >= live_from:
                    after_live += 1
                    continue
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO chat_turn_metrics (
                        id, session_id, message_id, user_id, iterations, input_tokens,
                        output_tokens, cost_usd, model, source, created_at
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, 'log', ?)
                    """,
                    (
                        f"log:{t['log_id']}",
                        t.get("session_id"),
                        t["user_id"],
                        t["iterations"],
                        t["input_tokens"],
                        t["output_tokens"],
                        t["cost_usd"],
                        t.get("model"),
                        t["created_at"],
                    ),
                )
                if cursor.rowcount > 0:
                    inserted += 1
                else:
                    existing += 1
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return {
            "inserted": inserted,
            "already_present": existing,
            "skipped_after_live": after_live,
            "live_from": live_from,
        }

    def upsert_analysis(
        self,
        metrics: object,
        analyzer_version: int,
        source_updated_at: str | datetime | None,
        message_count: int,
        topic_model: str | None = None,
        quality_model: str | None = None,
    ) -> None:
        """Persist analysis for one session: one conversation_analysis row plus
        its conversation_issue rows, replacing any prior rows for the session.

        ``metrics`` is a ConversationMetrics instance or a dict with the same
        fields. ``topic_model``/``quality_model`` name the judge models that
        produced this row, so an aggregate over the quality columns can GROUP BY
        them instead of silently mixing judges. Pass a model only for a field this
        call actually recomputed; ``None`` (the default) leaves whatever the row
        already holds, so a row keeps the model recorded when it was last really
        judged. A NULL that survives means "judged before the columns existed".
        The whole write is a single short transaction so it does not block live
        chat writers (no LLM calls or loops happen under the lock).
        """
        m = metrics if isinstance(metrics, dict) else vars(metrics)

        session_id = m["session_id"]
        issue_categories = m.get("llm_issue_categories") or []
        if isinstance(source_updated_at, datetime):
            source_updated_at = source_updated_at.isoformat()

        metrics_json = json.dumps(m, default=str)

        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        # the analysis row and its issue rows are one transaction, as the docstring promises:
        # committing the row without its issues, or deleting the issues without replacing them,
        # would leave the two out of sync until the next nightly run
        try:
            cursor.execute(
                """
            INSERT INTO conversation_analysis (
                session_id, analyzed_at, analyzer_version, source_updated_at,
                message_count, user_rating, llm_quality_score, success_label,
                llm_disposition, topic, complexity, metrics_json,
                topic_model, quality_model
            )
            VALUES (?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                analyzed_at = CURRENT_TIMESTAMP,
                analyzer_version = excluded.analyzer_version,
                source_updated_at = excluded.source_updated_at,
                message_count = excluded.message_count,
                user_rating = excluded.user_rating,
                llm_quality_score = excluded.llm_quality_score,
                success_label = excluded.success_label,
                llm_disposition = excluded.llm_disposition,
                topic = excluded.topic,
                complexity = excluded.complexity,
                metrics_json = excluded.metrics_json,
                -- COALESCE, not plain assignment: a re-upsert that did NOT recompute
                -- the field passes NULL, and must leave the model recorded when the
                -- row was last actually judged. Overwriting would let the nightly
                -- run restamp every replayed-from-cache row with today's model and
                -- destroy the mix this column exists to expose.
                topic_model = COALESCE(excluded.topic_model, topic_model),
                quality_model = COALESCE(excluded.quality_model, quality_model)
                """,
                (
                    session_id,
                    analyzer_version,
                    source_updated_at,
                    message_count,
                    m.get("user_rating"),
                    m.get("llm_quality_score"),
                    m.get("success_label"),
                    m.get("llm_disposition"),
                    m.get("topic"),
                    m.get("complexity"),
                    metrics_json,
                    topic_model,
                    quality_model,
                ),
            )

            # replace the session's issue rows wholesale to keep them in sync
            cursor.execute("DELETE FROM conversation_issue WHERE session_id = ?", (session_id,))
            if issue_categories:
                cursor.executemany(
                    "INSERT INTO conversation_issue (session_id, category) VALUES (?, ?)",
                    [(session_id, category) for category in issue_categories],
                )

            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def get_analysis_map(self) -> dict[str, dict]:
        """Return a session_id -> analysis-row dict map for fast lookup."""
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM conversation_analysis")
        return {row["session_id"]: dict(row) for row in cursor.fetchall()}

    def get_stale_or_missing_session_ids(self, force: bool, analyzer_version: int) -> list[str]:
        """Return session ids needing (re)analysis.

        A session is stale when it has no analysis row, its chat_sessions
        updated_at is newer than its analyzed_at (conversation continued), or
        its analyzer_version differs from the current one. ``force`` selects
        every session regardless.
        """
        conn = self._conn
        self._discard_stale_transaction(conn)
        cursor = conn.cursor()
        if force:
            cursor.execute("SELECT id FROM chat_sessions")
            return [row["id"] for row in cursor.fetchall()]

        cursor.execute(
            """
            SELECT s.id
            FROM chat_sessions s
            LEFT JOIN conversation_analysis a ON a.session_id = s.id
            WHERE a.session_id IS NULL
               OR s.updated_at > a.analyzed_at
               OR a.analyzer_version != ?
            """,
            (analyzer_version,),
        )
        return [row["id"] for row in cursor.fetchall()]

    @staticmethod
    def _discard_stale_transaction(conn: sqlite3.Connection) -> None:
        """Roll back a transaction an earlier failed write left open on this connection.

        Python's legacy isolation_level opens a transaction before any DML, and the connection
        is cached for the life of the thread, so a write that raised without rolling back would
        hold the write lock against every other writer of this file until that thread happened
        to commit something else. WAL removes the reader/writer contention, not that.

        Every write accessor here now rolls back on failure, so what can still be found open on
        entry is a rollback that itself raised or a DML composed directly on db._conn (the tests
        do the latter deliberately). Discarding it is safe because it is by construction an
        abandoned write: every accessor commits before returning, so anything still pending
        belongs to a call that raised, and the connection belongs to this thread alone.

        The methods that run several DMLs under one commit — add_message, fork_session,
        upsert_analysis, and _init_db — are unaffected: each discards once on entry, before its
        own first statement, and none of them calls another accessor after that point
        (fork_session's only nested read runs before its first INSERT). _init_db runs from
        __init__ alone and Singleton publishes the instance only after it has committed.
        """
        if conn.in_transaction:
            logger.warning("rolling back a transaction left open by an earlier failed write")
            conn.rollback()

    @staticmethod
    def _as_utc_or_epoch(value: object) -> datetime:
        """Parse a stored timestamp as UTC, degrading to the epoch when it cannot be parsed.

        Mirrors the helper of the same name in llm_config_db, for the same reason: created_at
        carries no NOT NULL and no format check, so a row written outside these accessors can
        hold anything SQLite accepts, and the admin listing this feeds must not 500 on one bad
        row. The epoch sorts oldest, which is where SQLite already puts a NULL in a DESC order.
        fromisoformat raises TypeError on NULL and ValueError on a blank string, hence both the
        isinstance guard and the except.
        """
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
                return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        logger.warning("unusable stored timestamp %r, falling back to the epoch", value)
        return datetime(1970, 1, 1, tzinfo=timezone.utc)

    def _row_to_attachment(self, row: sqlite3.Row) -> ChatAttachment:
        return ChatAttachment(
            id=row["id"],
            session_id=row["session_id"],
            file_name=row["file_name"],
            file_type=row["file_type"],
            mime_type=row["mime_type"],
            file_size=row["file_size"],
            storage_path=row["storage_path"],
            created_at=datetime.fromisoformat(row["created_at"]),
            text_path=row["text_path"],
        )

    def _row_to_project(self, row: sqlite3.Row) -> ChatProject:
        keys = row.keys()
        return ChatProject(
            id=row["id"],
            user_id=row["user_id"],
            name=row["name"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            archived_at=(
                datetime.fromisoformat(row["archived_at"]) if row["archived_at"] else None
            ),
            session_count=row["session_count"] if "session_count" in keys else 0,
            last_activity_at=(
                datetime.fromisoformat(row["last_activity_at"])
                if "last_activity_at" in keys and row["last_activity_at"]
                else None
            ),
        )

    def _row_to_session(self, row: sqlite3.Row) -> ChatSession:
        keys = row.keys()
        # GROUP_CONCAT returns a comma-joined string; surface it as a list on
        # the dataclass so callers get a ready-to-serialize array
        cats = row["issue_categories"] if "issue_categories" in keys else None
        return ChatSession(
            id=row["id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            rating=row["rating"],
            comment=row["comment"],
            phenotype_code=row["phenotype_code"],
            shared=bool(row["shared"]) if row["shared"] is not None else False,
            project_id=row["project_id"] if "project_id" in keys else None,
            context_digest=row["context_digest"] if "context_digest" in keys else None,
            pinned_at=(
                datetime.fromisoformat(row["pinned_at"])
                if "pinned_at" in keys and row["pinned_at"]
                else None
            ),
            disposition=row["disposition"] if "disposition" in keys else None,
            llm_quality_score=row["llm_quality_score"] if "llm_quality_score" in keys else None,
            success_label=row["success_label"] if "success_label" in keys else None,
            issue_count=row["issue_count"] if "issue_count" in keys else 0,
            issue_categories=cats.split(",") if cats else [],
        )

    def _row_to_message(self, row: sqlite3.Row) -> ChatMessageRecord:
        keys = row.keys()
        return ChatMessageRecord(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
            thumbs_up=row["thumbs_up"],
            content_json=row["content_json"] if "content_json" in keys else None,
            literature_backend=row["literature_backend"] if "literature_backend" in keys else None,
            tool_profile=row["tool_profile"] if "tool_profile" in keys else None,
            tool_results_json=row["tool_results_json"] if "tool_results_json" in keys else None,
            instruction_set_id=row["instruction_set_id"] if "instruction_set_id" in keys else None,
            verbosity=row["verbosity"] if "verbosity" in keys else None,
        )


# module-level instance, initialized lazily
_chat_history_db: ChatHistoryDB | None = None


def get_chat_history_db() -> ChatHistoryDB:
    """Get the singleton chat history database instance."""
    global _chat_history_db
    if _chat_history_db is None:
        from genetics_mcp_server.config import get_settings

        settings = get_settings()
        db_path = getattr(settings, "chat_history_db", "/mnt/disks/data/chat_history.db")
        _chat_history_db = ChatHistoryDB(db_path)
    return _chat_history_db
