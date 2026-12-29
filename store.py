"""SQLite store for better-context: tag assignments + pending drop queue.

Mirrors the concepts (not the code) of CortexKit Magic Context's
``tags`` / ``pending_ops`` tables. Connections are opened per operation
so clones share the file without shared handles.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tags (
    tag_number   INTEGER NOT NULL,
    session_id   TEXT NOT NULL,
    ordinal      INTEGER NOT NULL,
    part_index   INTEGER NOT NULL,
    kind         TEXT NOT NULL CHECK(kind IN ('text', 'tool')),
    fingerprint  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active'
                 CHECK(status IN ('active', 'dropped', 'compacted')),
    drop_mode    TEXT,
    original     TEXT,
    created_at   INTEGER NOT NULL,
    tool_call_id TEXT,
    arc_ordinal  INTEGER,
    PRIMARY KEY (session_id, tag_number)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tags_identity
    ON tags (session_id, ordinal, part_index);
CREATE TABLE IF NOT EXISTS pending_ops (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    tag_id     INTEGER NOT NULL,
    operation  TEXT NOT NULL CHECK(operation IN ('drop')),
    queued_at  INTEGER NOT NULL,
    force_full INTEGER NOT NULL DEFAULT 0,
    UNIQUE (session_id, tag_id, operation)
);
CREATE TABLE IF NOT EXISTS session_meta (
    session_id TEXT PRIMARY KEY,
    counter    INTEGER NOT NULL DEFAULT 0
);
"""


def fingerprint(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()[:16]


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.executescript(SCHEMA)
            # Migration: original content (for better_context_expand), added after spike.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(tags)").fetchall()}
            if "original" not in cols:
                conn.execute("ALTER TABLE tags ADD COLUMN original TEXT")
            # Migration: tool-arc grouping (tool_call_id / arc_ordinal).
            if "tool_call_id" not in cols:
                conn.execute("ALTER TABLE tags ADD COLUMN tool_call_id TEXT")
            if "arc_ordinal" not in cols:
                conn.execute("ALTER TABLE tags ADD COLUMN arc_ordinal INTEGER")
            op_cols = {r[1] for r in conn.execute("PRAGMA table_info(pending_ops)").fetchall()}
            if "force_full" not in op_cols:
                conn.execute("ALTER TABLE pending_ops ADD COLUMN force_full INTEGER NOT NULL DEFAULT 0")
            conn.execute(f"PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextlib.contextmanager
    def _db(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def next_tag_number(self, session_id: str) -> int:
        with self._db() as conn:
            row = conn.execute(
                "SELECT counter FROM session_meta WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            n = (row["counter"] if row else 0) + 1
            conn.execute(
                "INSERT INTO session_meta (session_id, counter) VALUES (?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET counter = excluded.counter",
                (session_id, n),
            )
            return n

    def get_tag(self, session_id: str, ordinal: int, part_index: int) -> sqlite3.Row | None:
        with self._db() as conn:
            return conn.execute(
                "SELECT * FROM tags WHERE session_id = ? AND ordinal = ? AND part_index = ?",
                (session_id, ordinal, part_index),
            ).fetchone()

    def insert_tag(
        self, session_id: str, ordinal: int, part_index: int, kind: str, fp: str, now: int,
        original: str = "", tool_call_id: str | None = None, arc_ordinal: int | None = None,
    ) -> int:
        n = self.next_tag_number(session_id)
        with self._db() as conn:
            # A rewritten history at this ordinal invalidates the stale tag.
            conn.execute(
                "DELETE FROM tags WHERE session_id = ? AND ordinal = ? AND part_index = ?",
                (session_id, ordinal, part_index),
            )
            conn.execute(
                "INSERT INTO tags (tag_number, session_id, ordinal, part_index, kind, "
                "fingerprint, original, created_at, tool_call_id, arc_ordinal) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (n, session_id, ordinal, part_index, kind, fp, original, now,
                 tool_call_id, arc_ordinal),
            )
        return n

    def set_tag_arc(self, session_id: str, tag_number: int,
                    tool_call_id: str | None, arc_ordinal: int | None) -> None:
        """Backfill arc linkage on a re-seen tag (pre-migration rows)."""
        with self._db() as conn:
            conn.execute(
                "UPDATE tags SET tool_call_id = COALESCE(tool_call_id, ?), "
                "arc_ordinal = COALESCE(arc_ordinal, ?) "
                "WHERE session_id = ? AND tag_number = ?",
                (tool_call_id, arc_ordinal, session_id, tag_number),
            )

    def arc_tool_tag_numbers(self, session_id: str, seed_tag_number: int) -> list[int] | None:
        """Tool-result tag numbers in the arc containing the seed tag.

        The seed may be a tool tag (its arc_ordinal) or the issuing
        assistant message's text tag (its ordinal is the arc ordinal).
        Returns None when the seed is unknown or belongs to no arc.
        """
        with self._db() as conn:
            seed = conn.execute(
                "SELECT kind, ordinal, arc_ordinal FROM tags "
                "WHERE session_id = ? AND tag_number = ?",
                (session_id, seed_tag_number),
            ).fetchone()
            if seed is None:
                return None
            arc = seed["arc_ordinal"] if seed["kind"] == "tool" else seed["ordinal"]
            if seed["kind"] == "tool" and arc is None:
                return None
            return [
                r[0]
                for r in conn.execute(
                    "SELECT tag_number FROM tags WHERE session_id = ? AND kind = 'tool' "
                    "AND arc_ordinal = ? ORDER BY tag_number",
                    (session_id, arc),
                ).fetchall()
            ]

    def get_tag_by_number(self, session_id: str, tag_number: int):
        with self._db() as conn:
            return conn.execute(
                "SELECT * FROM tags WHERE session_id = ? AND tag_number = ?",
                (session_id, tag_number),
            ).fetchone()

    def set_tag_dropped(self, session_id: str, tag_number: int, drop_mode: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE tags SET status = 'dropped', drop_mode = ? "
                "WHERE session_id = ? AND tag_number = ?",
                (drop_mode, session_id, tag_number),
            )

    def remove_pending_op(self, session_id: str, tag_id: int) -> None:
        with self._db() as conn:
            conn.execute(
                "DELETE FROM pending_ops WHERE session_id = ? AND tag_id = ?",
                (session_id, tag_id),
            )

    def search(self, session_id: str, query: str, limit: int = 10) -> list[dict]:
        """Case-insensitive substring search over stored originals.

        Returns snippets only (window around the first match) — the agent
        calls better_context_expand(tag) for the full text.
        """
        if not query.strip():
            return []
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._db() as conn:
            rows = conn.execute(
                "SELECT tag_number, kind, status, drop_mode, original FROM tags "
                "WHERE session_id = ? AND original LIKE ? ESCAPE '\\' ORDER BY tag_number LIMIT ?",
                (session_id, f"%{escaped}%", max(1, min(int(limit), 25))),
            ).fetchall()
        out = []
        for r in rows:
            text = r["original"]
            idx = text.lower().find(query.lower())
            start = max(0, idx - 60)
            end = min(len(text), idx + len(query) + 60)
            snippet = ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")
            out.append({
                "tag": r["tag_number"], "kind": r["kind"], "status": r["status"],
                "drop_mode": r["drop_mode"], "snippet": snippet.replace("\n", " "),
            })
        return out

    def pending_tag_ids(self, session_id: str) -> set[int]:
        return set(self.pending_drops(session_id))

    def queue_drop(self, session_id: str, tag_id: int, now: int, force_full: bool = False) -> None:
        with self._db() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO pending_ops (session_id, tag_id, operation, queued_at, force_full) "
                "VALUES (?, ?, 'drop', ?, ?)",
                (session_id, tag_id, now, 1 if force_full else 0),
            )

    def pending_force_full(self, session_id: str) -> set[int]:
        with self._db() as conn:
            return {
                r[0]
                for r in conn.execute(
                    "SELECT tag_id FROM pending_ops WHERE session_id = ? AND force_full = 1",
                    (session_id,),
                ).fetchall()
            }

    def pending_drops(self, session_id: str) -> list[int]:
        with self._db() as conn:
            return [
                r["tag_id"]
                for r in conn.execute(
                    "SELECT tag_id FROM pending_ops WHERE session_id = ? ORDER BY queued_at",
                    (session_id,),
                ).fetchall()
            ]


def default_db_path(hermes_home: str | None = None) -> Path:
    base = Path(hermes_home) if hermes_home else Path(
        os.environ.get("HERMES_HOME", Path.home() / ".hermes")
    )
    return base / "better-context.db"
