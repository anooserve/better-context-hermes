"""Apply pending drops to a tagged request copy.

Invariants (from Magic Context, observed in source):

- Placeholder is a pure function of the tag id: ``[dropped §N§]``.
- Drop mode is decided once, persisted, and replayed byte-identically
  on every later pass. This module re-applies persisted modes; it only
  *decides* for newly-eligible pending drops.
- Protected tail (token-mass walk from the end) vetoes first application.
- Tool drops: newest ``skeleton_window`` calls with input <=
  ``skeleton_max_input_bytes`` keep the call with real arguments and a
  placeholder result; otherwise the call+result pair is removed together.
  A full drop never orphans a tool_call_id.
"""

from __future__ import annotations

from typing import Any

from .store import Store
from .tagger import _text_parts, _get_text, _set_text, strip_tag_prefix

SKELETON_WINDOW = 20
SKELETON_MAX_INPUT_BYTES = 1024  # upstream tool-input-size.ts
PROTECTED_FRACTION = 0.08
PROTECTED_MAX_MESSAGES = 6  # never protect more than the last N messages


def placeholder(tag_number: int) -> str:
    return f"[dropped §{tag_number}§]"


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _message_mass(msg: dict[str, Any]) -> int:
    total = 0
    for pi in _text_parts(msg):
        total += _est_tokens(strip_tag_prefix(_get_text(msg, pi)))
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += _est_tokens(str(fn.get("arguments") or ""))
        total += _est_tokens(str(fn.get("name") or ""))
    return total


def _has_thinking(msg: dict[str, Any]) -> bool:
    # Hermes carries reasoning as top-level fields on API replay messages
    # (copy_reasoning_content_for_api), not as content parts.
    for key in ("reasoning_content", "reasoning"):
        value = msg.get(key)
        if isinstance(value, str) and value.strip():
            return True
    if msg.get("reasoning_details"):
        return True
    content = msg.get("content")
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") in ("thinking", "reasoning") for p in content
    )


def protected_tags(
    messages: list[dict[str, Any]], tag_lookup: dict[tuple[int, int], int],
    context_length: int, fraction: float = PROTECTED_FRACTION,
    budget_tokens: int | None = None,
) -> set[int]:
    """Tags in the protected tail: walk from the end until the token budget is spent.

    Text parts sharing a message with a thinking/reasoning part are also
    protected (dropping beside signed reasoning risks provider rejection,
    mirroring Magic Context's thinkingDropProtected veto).
    """
    if budget_tokens is None:
        if context_length <= 0:
            # No window known: protect the last 6 messages, matching host defaults.
            protected = set()
            for ordinal in range(max(0, len(messages) - 6), len(messages)):
                for pi in _text_parts(messages[ordinal]):
                    protected.add(tag_lookup.get((ordinal, pi)))
            for ordinal, msg in enumerate(messages):
                if _has_thinking(msg):
                    for pi in _text_parts(msg):
                        protected.add(tag_lookup.get((ordinal, pi)))
            return {t for t in protected if t is not None}
        budget_tokens = max(1, int(context_length * fraction))
    budget = budget_tokens
    spent = 0
    protected = set()
    msgs_protected = 0
    for ordinal, msg in enumerate(messages):
        if _has_thinking(msg):
            for pi in _text_parts(msg):
                protected.add(tag_lookup.get((ordinal, pi)))
    for ordinal in range(len(messages) - 1, -1, -1):
        # Both caps apply: a fraction of a large window can exceed the
        # entire history of a small chat, protecting everything forever.
        if msgs_protected >= PROTECTED_MAX_MESSAGES:
            break
        spent += _message_mass(messages[ordinal])
        if spent > budget and protected:
            break
        msgs_protected += 1
        for pi in _text_parts(messages[ordinal]):
            protected.add(tag_lookup.get((ordinal, pi)))
    return {t for t in protected if t is not None}


def apply_drops(
    tagged: list[dict[str, Any]], session_id: str, store: Store,
    context_length: int = 0, skeleton_window: int = SKELETON_WINDOW,
    skeleton_max_input_bytes: int = SKELETON_MAX_INPUT_BYTES,
    protected_fraction: float = PROTECTED_FRACTION,
    protected_budget_tokens: int | None = None,
) -> list[dict[str, Any]]:
    # Map (ordinal, part_index) -> tag_number for parts present in this request.
    tag_lookup: dict[tuple[int, int], int] = {}
    for ordinal, msg in enumerate(tagged):
        if msg.get("role") == "system":
            continue
        for pi in _text_parts(msg):
            row = store.get_tag(session_id, ordinal, pi)
            if row is not None:
                tag_lookup[(ordinal, pi)] = row["tag_number"]

    pending = store.pending_tag_ids(session_id)
    force_full = store.pending_force_full(session_id)
    protected = protected_tags(tagged, tag_lookup, context_length, protected_fraction,
                               budget_tokens=protected_budget_tokens)

    # Resolve effective drop mode per tag number, deciding + persisting new ones.
    modes: dict[int, str] = {}  # tag_number -> 'placeholder' | 'skeleton_real' | 'full'
    for tag_number in set(tag_lookup.values()):
        row = store.get_tag_by_number(session_id, tag_number)
        if row is None:
            continue
        if row["status"] == "dropped" and row["drop_mode"]:
            modes[tag_number] = row["drop_mode"]
            continue
        if tag_number not in pending or tag_number in protected:
            continue  # not queued, or vetoed by protection (stays queued)
        if row["kind"] == "tool" and tag_number in force_full:
            modes[tag_number] = "full"  # arc drops remove the pair outright
        elif row["kind"] == "tool":
            modes[tag_number] = _decide_tool_mode(
                tagged, tag_lookup, tag_number, skeleton_window, skeleton_max_input_bytes
            )
        else:
            modes[tag_number] = "placeholder"
        store.set_tag_dropped(session_id, tag_number, modes[tag_number])
        store.remove_pending_op(session_id, tag_number)

    # Which tool_call_ids get fully removed (call + result pair).
    full_tool_call_ids: set[str] = set()
    for ordinal, msg in enumerate(tagged):
        if msg.get("role") != "tool":
            continue
        for pi in _text_parts(msg):
            if modes.get(tag_lookup.get((ordinal, pi), -1)) == "full":
                if msg.get("tool_call_id"):
                    full_tool_call_ids.add(msg["tool_call_id"])

    out: list[dict[str, Any]] = []
    for ordinal, msg in enumerate(tagged):
        role = msg.get("role")
        if role == "system":
            out.append(msg)
            continue
        # Text-part drops first (placeholder / skeleton result).
        new_msg = msg
        for pi in _text_parts(msg):
            mode = modes.get(tag_lookup.get((ordinal, pi), -1))
            if mode in ("placeholder", "skeleton_real"):
                import copy as _copy
                if new_msg is msg:
                    new_msg = _copy.deepcopy(new_msg)
                _set_text(new_msg, pi, placeholder(tag_lookup[(ordinal, pi)]))
        # Full tool-pair removal.
        if role == "tool" and msg.get("tool_call_id") in full_tool_call_ids:
            continue
        if role == "assistant" and full_tool_call_ids and new_msg.get("tool_calls"):
            import copy as _copy
            new_msg = _copy.deepcopy(new_msg)
            kept = [c for c in new_msg["tool_calls"] if c.get("id") not in full_tool_call_ids]
            if kept:
                new_msg["tool_calls"] = kept
            else:
                new_msg.pop("tool_calls", None)
                content = new_msg.get("content")
                if not content or (isinstance(content, str) and not content.strip()):
                    continue  # assistant message was only that tool call
        out.append(new_msg)
    return out


def _decide_tool_mode(tagged, tag_lookup, tag_number, skeleton_window, max_input_bytes) -> str:
    """Find the owning tool call; skeleton only inside the newest window + small input."""
    owner_ordinal: int | None = None
    call: dict[str, Any] | None = None
    for ordinal, msg in enumerate(tagged):
        if msg.get("role") != "tool":
            continue
        for pi in _text_parts(msg):
            if tag_lookup.get((ordinal, pi)) == tag_number:
                owner_ordinal = ordinal
                break
        if owner_ordinal is not None:
            break
    if owner_ordinal is None:
        return "full"
    call_id = tagged[owner_ordinal].get("tool_call_id")
    # Count tool calls after (and including) this one in the request.
    positions = []
    for msg in tagged:
        for c in msg.get("tool_calls") or []:
            positions.append(c.get("id"))
    try:
        age_from_newest = len(positions) - 1 - positions.index(call_id)
    except ValueError:
        return "full"
    if age_from_newest >= skeleton_window:
        return "full"
    for msg in tagged:
        for c in msg.get("tool_calls") or []:
            if c.get("id") == call_id:
                call = c
                break
    args = str((call or {}).get("function", {}).get("arguments") or "")
    return "skeleton_real" if len(args.encode("utf-8", "replace")) <= max_input_bytes else "full"
