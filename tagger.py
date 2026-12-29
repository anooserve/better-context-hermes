"""Tag assignment for Hermes OpenAI-style messages.

Identity is ``(session_id, ordinal, part_index)`` guarded by a content
fingerprint: if the same ordinal carries different content (history was
rewritten by a compression), the old tag is stale and a fresh one is
assigned. This is a spike-grade identity; a later phase should key on
``tool_call_id`` for tool messages and stable message ids when present.

Rendering: text content gets a ``§N§ `` prefix. Tool *calls* are never
rewritten (arguments must stay valid); tool *results* (role=tool) are
text parts and get tagged like any other text.
"""

from __future__ import annotations

import copy
import time
from typing import Any

from .store import Store, fingerprint

TAG_RE = None  # filled lazily to avoid importing re at module scope cost concerns


def strip_tag_prefix(value: str) -> str:
    import re

    stripped = value
    for _ in range(8):
        prev = stripped
        stripped = re.sub(r"^\s*§\d+§\s*", "", stripped)
        stripped = re.sub(r"^\s*§\d+\s*", "", stripped)  # dangling-open guard
        if stripped == prev:
            break
    return stripped


def _text_parts(msg: dict[str, Any]) -> list[int]:
    """Indices into content parts that hold plain text, or [0] for str content."""
    content = msg.get("content")
    if isinstance(content, str):
        return [0]
    if isinstance(content, list):
        return [
            i
            for i, part in enumerate(content)
            if isinstance(part, dict) and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
    return []


def _get_text(msg: dict[str, Any], part_index: int) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return content[part_index]["text"]


def _set_text(msg: dict[str, Any], part_index: int, value: str) -> None:
    content = msg.get("content")
    if isinstance(content, str):
        msg["content"] = value
    else:
        content[part_index]["text"] = value


def tag_messages(
    messages: list[dict[str, Any]], session_id: str, store: Store
) -> list[dict[str, Any]]:
    """Return a deep-copied, tagged copy. Input is never mutated."""
    out = copy.deepcopy(messages)
    now = int(time.time())
    # Tool-arc linkage: tool_call_id -> ordinal of the assistant message
    # that issued it (the arc's head).
    caller_ordinal: dict[str, int] = {}
    for ordinal, msg in enumerate(out):
        for call in msg.get("tool_calls") or []:
            if call.get("id"):
                caller_ordinal[call["id"]] = ordinal
    for ordinal, msg in enumerate(out):
        role = msg.get("role")
        if role == "system":
            continue  # system prompt is cache anchor; never tagged
        is_tool = role == "tool"
        call_id = msg.get("tool_call_id") if is_tool else None
        arc = caller_ordinal.get(call_id) if is_tool else None
        for part_index in _text_parts(msg):
            raw = _get_text(msg, part_index)
            clean = strip_tag_prefix(raw)
            if not clean:
                continue
            kind = "tool" if role == "tool" else "text"
            fp = fingerprint(clean)
            existing = store.get_tag(session_id, ordinal, part_index)
            if existing is not None and existing["fingerprint"] == fp:
                tag_number = existing["tag_number"]
                if is_tool and (existing["tool_call_id"] is None or existing["arc_ordinal"] is None):
                    store.set_tag_arc(session_id, tag_number, call_id, arc)
            else:
                tag_number = store.insert_tag(session_id, ordinal, part_index, kind, fp, now,
                                              original=clean, tool_call_id=call_id,
                                              arc_ordinal=arc)
            _set_text(msg, part_index, f"§{tag_number}§ {clean}")
    return out
