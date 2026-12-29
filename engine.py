"""better-context: tag-and-drop context engine (spike phase).

Spike scope: `select_context()` tags every text part with a stable
``§N§`` prefix on the outgoing request only. Compaction delegates to
the stock compressor. Drops/expand arrive in the next phases.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from agent.context_engine.contract import ContextEngine

from .apply import apply_drops
from .ranges import parse_range_string
from .store import Store, default_db_path
from .tagger import tag_messages

logger = logging.getLogger(__name__)


class BetterContextEngine(ContextEngine):
    def __init__(self, db_path=None, hermes_home: str | None = None):
        import os as _os

        def _env_int(name, default):
            try:
                return int(_os.environ.get(name, default))
            except ValueError:
                return default

        self.protected_budget_tokens = _env_int("BETTER_CONTEXT_PROTECTED_TOKENS", None) if _os.environ.get("BETTER_CONTEXT_PROTECTED_TOKENS") else None
        self.skeleton_window = _env_int("BETTER_CONTEXT_SKELETON_WINDOW", 20)
        self.skeleton_max_input_bytes = _env_int("BETTER_CONTEXT_SKELETON_MAX_INPUT_BYTES", 1024)
        self._db_path = db_path
        self._hermes_home = hermes_home
        self._store: Store | None = None
        self._session_id: str | None = None
        self._host = None
        self._stock = None
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.threshold_tokens = 0
        self.context_length = 0
        self.compression_count = 0
        self.threshold_percent = 0.75
        self.protect_first_n = 3
        self.protect_last_n = 6

    @property
    def name(self) -> str:
        return "better-context"

    # --- lifecycle -----------------------------------------------------
    def bind_host(self, host) -> None:
        self._host = host

    def on_session_start(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._hermes_home = kwargs.get("hermes_home") or self._hermes_home
        self._load_profile_config()
        self._load_profile_env()
        self._ensure_store()

    def _load_profile_config(self) -> None:
        """Read ``context.better_context_reduce:`` ints from the profile's config.yaml.

        Flat ``key: int`` lines only, nested under ``context:`` then
        ``better_context_reduce:`` (2-space indent each). ``.env`` is loaded after and
        still wins, preserving existing deployments.
        """
        if not self._hermes_home:
            return
        try:
            lines = Path(self._hermes_home, "config.yaml").read_text().splitlines()
        except OSError:
            return
        in_context = in_ctx = False
        for raw in lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if indent == 0:
                in_context = stripped == "context:"
                in_ctx = False
            elif in_context and indent == 2:
                in_ctx = stripped == "better_context_reduce:"
            elif in_ctx and indent == 4 and ":" in stripped:
                key, _, val = stripped.partition(":")
                val = val.strip().strip('"').strip("'")
                try:
                    n = int(val)
                except ValueError:
                    continue
                if key.strip() == "protected_tokens":
                    self.protected_budget_tokens = n
                elif key.strip() == "skeleton_window":
                    self.skeleton_window = n
                elif key.strip() == "skeleton_max_input_bytes":
                    self.skeleton_max_input_bytes = n

    def _load_profile_env(self) -> None:
        """Read BETTER_CONTEXT_* from the profile's own .env (the multiplexed
        gateway process does not inherit profile .env files)."""
        if not self._hermes_home:
            return
        env_file = Path(self._hermes_home) / ".env"
        try:
            lines = env_file.read_text().splitlines()
        except OSError:
            return

        def _get(key: str) -> str | None:
            for line in lines:
                line = line.strip()
                if line.startswith(key + "="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
            return None

        if _get("BETTER_CONTEXT_PROTECTED_TOKENS"):
            try:
                self.protected_budget_tokens = int(_get("BETTER_CONTEXT_PROTECTED_TOKENS"))
            except ValueError:
                pass
        for attr, key in (("skeleton_window", "BETTER_CONTEXT_SKELETON_WINDOW"),
                          ("skeleton_max_input_bytes", "BETTER_CONTEXT_SKELETON_MAX_INPUT_BYTES")):
            if _get(key):
                try:
                    setattr(self, attr, int(_get(key)))
                except ValueError:
                    pass

    def _ensure_store(self) -> Store:
        if self._store is None:
            path = self._db_path or default_db_path(self._hermes_home)
            self._store = Store(path)
        return self._store

    # --- token state ---------------------------------------------------
    def update_from_response(self, usage: dict) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        self.last_total_tokens = int(usage.get("total_tokens", 0) or 0)
        if self.context_length:
            self.threshold_tokens = int(self.context_length * self.threshold_percent)

    def update_model(self, model, context_length, **kwargs) -> None:
        self.context_length = int(context_length or 0)
        self.threshold_tokens = int(self.context_length * self.threshold_percent)

    # --- compaction: delegate to stock --------------------------------
    def _stock_compressor(self):
        if self._stock is None:
            if self._host is None:
                raise RuntimeError("better-context: no host bound")
            self._stock = self._host.stock_compressor()
        return self._stock

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return self._stock_compressor().should_compress(prompt_tokens)

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        return self._stock_compressor().compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=memory_context,
        )

    # --- spike: tagging only ------------------------------------------
    def select_context(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        incoming_message: dict[str, Any] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]] | None:
        if not self._session_id:
            logger.debug("better-context: no session id yet, passing through")
            return None
        try:
            store = self._ensure_store()
            tagged = tag_messages(request_messages, self._session_id, store)
            logger.debug(
                "better-context select: session=%s budget=%s better_context_len=%s pending=%s msgs=%d",
                self._session_id, self.protected_budget_tokens, self.context_length,
                store.pending_drops(self._session_id), len(tagged),
            )
            return apply_drops(
                tagged, self._session_id, store, context_length=self.context_length,
                skeleton_window=self.skeleton_window,
                skeleton_max_input_bytes=self.skeleton_max_input_bytes,
                protected_budget_tokens=self.protected_budget_tokens,
            )
        except Exception:
            logger.exception("better-context: tagging/apply failed, passing request through")
            return None

    # --- agent tools ---------------------------------------------------
    # Bare function schemas (name/description/parameters), NOT wrapped in
    # {"type": "function", "function": ...}: the tool-snapshot re-injection
    # path reads schema["name"] directly and drops wrapped schemas.
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "better_context_reduce",
                "description": (
                    "Stamp tagged items (§N§) as no longer needed. Queue-only: "
                    "items stay readable until the next request rebuild, then "
                    "become '[dropped §N§]' placeholders or are removed. "
                    "Use better_context_expand(tag=N) to recover. Recent items are "
                    "protected and will be held."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "drop": {"type": "string",
                                 "description": "Tag IDs: '3-5', '1,2,9', '1-5,8,12-15'. "
                                                "Or 'arc:N' to drop every tool result issued "
                                                "by the arc containing tag N."}
                    },
                    "required": ["drop"],
                },
            },
            {
                "name": "better_context_expand",
                "description": "Recover the original content of a dropped or tagged item by tag number.",
                "parameters": {
                    "type": "object",
                    "properties": {"tag": {"type": "integer", "description": "Tag number N from §N§."}},
                    "required": ["tag"],
                },
            },
            {
                "name": "better_context_search",
                "description": (
                    "Search this session's tagged history (including dropped items) "
                    "by substring. Returns snippets only; use better_context_expand(tag=N) "
                    "for the full text."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Substring to find (case-insensitive)."},
                        "limit": {"type": "integer", "description": "Max results (default 10, max 25)."},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "better_context_status",
                "description": "Report better-context state: pending drops, dropped count, context usage.",
                "parameters": {"type": "object", "properties": {}},
            },
        ]

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs) -> str:
        import json as _json

        if not self._session_id:
            return _json.dumps({"error": "no active session"})
        store = self._ensure_store()
        try:
            if name == "better_context_reduce":
                return _json.dumps(self._reduce(store, (args or {}).get("drop", "")))
            if name == "better_context_expand":
                return _json.dumps(self._better_context_expand(store, (args or {}).get("tag")))
            if name == "better_context_search":
                try:
                    limit = int((args or {}).get("limit", 10))
                except (TypeError, ValueError):
                    limit = 10
                return _json.dumps({"query": (args or {}).get("query", ""),
                                    "results": store.search(self._session_id,
                                                            (args or {}).get("query", ""), limit)})
            if name == "better_context_status":
                return _json.dumps({
                    "pending_drops": store.pending_drops(self._session_id),
                    "last_prompt_tokens": self.last_prompt_tokens,
                    "context_length": self.context_length,
                    "protected_budget_tokens": self.protected_budget_tokens,
                })
            return _json.dumps({"error": f"Unknown context engine tool: {name}"})
        except Exception as exc:  # never crash the agent from a tool
            logger.exception("better-context tool %s failed", name)
            return _json.dumps({"error": str(exc)})

    def _reduce(self, store: Store, drop: str) -> dict[str, Any]:
        # Tokens: plain tag numbers/ranges, or `arc:N` — drop every tool
        # result issued by the arc containing tag N (force-full removal).
        arc_seeds: list[int] = []
        plain_tokens: list[str] = []
        for token in (drop or "").split(","):
            token = token.strip()
            if not token:
                continue
            if token.lower().startswith("arc:"):
                try:
                    arc_seeds.append(int(token[4:].strip()))
                except ValueError:
                    return {"error": f"Invalid arc syntax: {token!r}"}
            else:
                plain_tokens.append(token)
        try:
            ids = parse_range_string(",".join(plain_tokens)) if plain_tokens else []
        except ValueError as exc:
            return {"error": f"Invalid range syntax: {exc}"}
        expanded: list[int] = []
        for seed in arc_seeds:
            members = store.arc_tool_tag_numbers(self._session_id, seed)
            if members is None:
                return {"error": f"Unknown arc seed tag §{seed}§"}
            if not members:
                return {"error": f"Tag §{seed}§ belongs to no tool arc"}
            expanded.extend(members)
        unique = list(dict.fromkeys(ids + expanded))
        unknown, compacted = [], []
        rows = {}
        for n in unique:
            row = store.get_tag_by_number(self._session_id, n)
            if row is None:
                unknown.append(n)
            else:
                rows[n] = row
                if row["status"] == "compacted":
                    compacted.append(n)
        if unknown:
            return {"error": f"Unknown tag(s): {', '.join(f'§{n}§' for n in unknown)}"}
        if compacted:
            return {"error": f"Tag(s) from before compaction: {', '.join(f'§{n}§' for n in compacted)}"}
        pending = store.pending_tag_ids(self._session_id)
        queued = [n for n in unique if rows[n]["status"] == "active" and n not in pending]
        arc_set = set(expanded)
        for n in queued:
            store.queue_drop(self._session_id, n, int(time.time()), force_full=n in arc_set)
        return {"queued": queued,
                "arcs_expanded": {seed: store.arc_tool_tag_numbers(self._session_id, seed)
                                  for seed in arc_seeds},
                "already_dropped_or_queued": [n for n in unique if n not in queued]}

    def _better_context_expand(self, store: Store, tag: Any) -> dict[str, Any]:
        try:
            n = int(tag)
        except (TypeError, ValueError):
            return {"error": "tag must be an integer"}
        row = store.get_tag_by_number(self._session_id, n)
        if row is None:
            return {"error": f"Unknown tag §{n}§"}
        return {"tag": n, "kind": row["kind"], "status": row["status"],
                "drop_mode": row["drop_mode"], "content": row["original"]}

    def clone_for_agent(self):
        # Fresh instance sharing the durable backend file; no open handles.
        return BetterContextEngine(db_path=self._db_path, hermes_home=self._hermes_home)
