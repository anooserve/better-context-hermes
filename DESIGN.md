# hermes-ctx-reduce — design

Tag-and-drop context reduction for Hermes Agent, modelled on CortexKit's
Magic Context (`ctx_reduce` / `ctx_expand`), implemented as a Hermes
`ContextEngine` plugin. MIT-licensed upstream; this is a clean-room
reimplementation from observed behaviour, not a copy of upstream code.
Upstream: https://github.com/cortexkit/magic-context (inspected at
`297e32f`, 2026-12-28).

## What Magic Context actually does (observed)

### Separation of concerns

- **Tagging** (`tag-messages.ts`, `tagger.ts`, `storage-tags.ts`): every
  *part* — text block, tool call, file attachment — gets a stable `§N§`
  prefix on the outgoing request only. Identity is per-part, not per-message:
  text tags keyed by `messageId: p{ordinal}`, tool tags by composite
  `(sessionId, callId, ownerMsgId)`. Tags are persisted in SQLite
  (`tags` table: `tagNumber, messageId, type ∈ {message,tool,file},
  status ∈ {active,dropped,compacted}, dropMode, toolName, byte/token counts`).
  Token counts computed once on fresh insert.
- **`ctx_reduce`** (`tools/ctx-reduce/tools.ts`): parses a range string
  (`"3-5,8,12-15"`), validates all tags exist, rejects already-dropped /
  already-queued / pre-compaction tags, refuses to stamp its own tool calls,
  then **only inserts rows into `pending_ops`** (`operation='drop'`, in one
  transaction). It never mutates the transcript. Reply: "Stamped N tags.
  They'll be cleared on the next rebuild."
- **Application** (`apply-operations.ts`, `tool-drop-target.ts`): on a
  later transform pass (the one already rebuilding the prompt cache),
  pending drops are applied to a copy of the message list. The drop mode is
  decided **once, at first application, persisted in `tags.drop_mode`, and
  replayed byte-identically on every later pass** — this is the cache-safety
  invariant. Placeholder is a pure function of the tag id:
  `buildReplacementContent(n) = "[dropped §n§]"` (no content/role/window
  input — any derivation from mutated content caused cache catastrophes).
- **Drop rendering**:
  - text/file part → `[dropped §N§]`
  - tool call inside newest-20 window with small input →
    `skeleton_real`: keep the `tool_use` with **real** arguments, result →
    `[dropped §N§]` (prevents models hallucinating fake tool calls and
    prevents synthetic argument markers being copied into new calls)
  - otherwise → `full`: remove call + result pair together
  - unremovable cases (result ends the request, host can't remove
    structurally, beside native reasoning) → skeleton with real args
  - heuristic dedup drops are always `full` (newest duplicate kept as anchor)
- **Protection**: newest material protected by **token mass**, not tag count
  (`protected_tokens`, derived ~8% of usable window: 200k → 16k, 1M → 50k).
  A pending drop on a protected tag is vetoed at application time, not at
  queue time. Active thinking/reasoning parts are also vetoed.
- **`ctx_expand`** (`tools/ctx-expand/`): recovers originals from the
  archive by `tag=N` (text part or tool call with full input/output),
  `message=N`, or `start`/`end` ordinals. The raw transcript is never
  destroyed by a drop.
- **Cache discipline**: drops ride an already-rebuilding pass; a drop never
  opens a rebuild by itself (except emergency recovery). Deferred drops are
  re-evaluated only when the protection window/policy changed.

### Why this shape matters

The whole design exists to keep two invariants: (1) the model can drop
things it has finished with *without* a summarisation LLM call, and (2)
every later pass replays exactly the same bytes, so provider prompt caches
keep hitting. Any port that re-derives drop decisions per-request will
bust caches and must be rejected in review.

## Hermes fit (verified against v1.1.1, installed)

`agent/context_engine/contract.py`:

- `select_context(request_messages, *, conversation_messages=None,
  incoming_message=None, budget_tokens=0)` — runs on **every** provider
  request, request-only replacement, stored transcript untouched, runs
  before cache-control/sanitizers. This is the exact analogue of Magic
  Context's transform hook: tagging + drop application live here.
- `get_tool_schemas()` / `handle_tool_call(name, args, messages=...)` —
  engine tools. Session id comes from `on_session_start(session_id)`;
  `handle_tool_call` itself receives only the live message list.
- `compress()` / `should_compress()` — delegate to
  `bind_host()` → `host.stock_compressor()` so stock summarisation
  behaviour is unchanged. `on_compaction_started/ended` hooks let us mark
  tags `compacted` so `ctx_reduce` on them errors, matching upstream.
- `clone_for_agent()` — must return a fresh engine sharing the SQLite
  backend (deepcopy of connections/locks is unsafe); override it.
- Message shape is OpenAI-style (`role`, `content` str | parts,
  `tool_calls`, `tool_call_id`) — different from OpenCode's part model,
  so the tagger must be written against Hermes shapes, not ported 1:1.

## Plugin design

Name: `ctx-reduce` (engine name `ctx-reduce`), user-installed plugin
`~/.hermes/plugins/ctx-reduce/`, catalog-publishable later.

### Modules

| Module | Responsibility |
|---|---|
| `engine.py` | `ContextEngine` subclass: `select_context` (tag + apply), `compress`/`should_compress` delegate to stock, tool dispatch, `clone_for_agent` |
| `store.py` | SQLite (`$HERMES_HOME/ctx-reduce.db`, 0600): `tags`, `pending_ops`, `session_meta`. Mirrors upstream schema concepts; no historian/memory tables |
| `tagger.py` | Assign stable ids per part: text blocks by `(session_id, message_index, part_index)` fingerprint; tool calls by `(session_id, tool_call_id, owner_index)` composite. Persist on first sight; reuse thereafter |
| `apply.py` | Pending-op application: protection veto, drop-mode decision (persist once), skeleton/full rendering, tool-pair safety (never orphan a `tool_call_id`), `[dropped §N§]` placeholder |
| `tools.py` | `ctx_reduce(drop=...)` queue-only, `ctx_expand(tag=N)` recovery, `ctx_status()` diagnostics |
| `ranges.py` | Range parsing `"3-5,8,12-15"`, unknown/duplicate/protected/conflict validation |
| `protection.py` | Token-mass protected tail from `update_from_response` usage; default 8% of context window, configurable |

### Deliberate omissions (v1)

No historian, compartments, dreamer, memory, `ctx_search`, git search,
age-based auto-reclaim, nudges, Rust core. Tag + drop + expand only.
These are separable later modules; v1 must be small enough to review.

### Settings

`plugins.entries.ctx-reduce.settings`:

| Setting | Default | Meaning |
|---|---|---|
| `protected_fraction` | `0.08` | Protected tail as fraction of context window |
| `skeleton_window` | `20` | Newest N tool calls keep skeleton_real drops |
| `skeleton_max_input_bytes` | (upstream value TBD from `tool-input-size.ts`) | Above this, full drop even in window |
| `db_path` | `$HERMES_HOME/ctx-reduce.db` | SQLite location |
| `redact_on_store` | `false` | Future: credential redaction before persistence (upstream default is also off; document the risk) |

## Laravel portability note

The tag/drop core is host-agnostic data processing: tagger (identity
rules), `pending_ops` queue, protection window (token-mass walk),
apply pass with persisted drop modes. All map directly onto PHP + PDO
SQLite with the same tables. The only host-specific parts are the
transform hook (`select_context`) and tool dispatch — in Laravel these
become a request middleware / tool handler over the same message array.
Keep the Python modules free of Hermes imports except `engine.py` so a
PHP port is a translation, not a rewrite.

## Status (2026-12-29)

v1 loop proven live on the `ctxreduce-test` profile: tagging, `ctx_reduce`
queue, apply pass (tag 1 → `dropped`/`placeholder`, pending cleared),
`ctx_expand` round-trip. 17 unit tests pass. Gotchas found live:
- Discovery heuristic requires literal `ContextEngine` in `__init__.py`.
- `get_tool_schemas()` must return bare schemas; wrapped form is dropped
  by the tool-snapshot re-injection path.
- Gateway caches plugin modules — code changes need a gateway restart.
- Profile `.env` is not inherited by the multiplexed gateway; the engine
  reads its profile's `.env` itself in `on_session_start`.

Known gaps vs Magic Context (phase 2): per-tool-call tagging and tool-arc
grouping, content-form conversion layer, historian/compartments. Settings come from `context.ctx_reduce:` in
the profile `config.yaml` (protected_tokens, skeleton_window,
skeleton_max_input_bytes); `CTX_REDUCE_*` in the profile `.env` still wins
over config.yaml.

Segmentation, audited against 1,094 live tags (2026-12-29): the host
flattens every message to string `content` before `select_context`, so
list-part tagging (text/image/thinking parts) never fires on Hermes traffic
— kept as harmless future-proofing. Reasoning rides as top-level
`reasoning_content`/`reasoning` fields on API replay messages, and
`_has_thinking` now vetoes those too (previously it only checked content
parts, so the veto never fired live).

## Old chats

No recomp needed for tagging. `select_context` runs on every request over
the full history, and the tagger assigns tags to previously untagged parts
on first sight (verified live: a compressor-era session resumed after
enabling got its original prompt/response backfilled as tags 1–2, then
tagged the new turn). Upstream `/ctx-recomp` only rebuilds historian
compartments from raw history — a feature this plugin does not have.
Caveat: history already rewritten by stock compression is tagged as-is
(summary + tail); pre-compression originals remain reachable only via
`session_search`, not `ctx_expand`.

## Build plan

1. **Spike** (test profile only): minimal engine that tags every part in
   `select_context` and returns the tagged copy; verify tags render,
   retries are idempotent, stored `state.db` unchanged, cache prefix
   behaviour observable in logs. Confirm `on_session_start` session id
   reaches `handle_tool_call` via engine state.
2. **Store + queue**: `store.py`, `ctx_reduce` tool (queue only).
3. **Apply pass**: `apply.py` + protection window; drop rendering with
   persisted modes; pairing safety tests.
4. **Expand**: `ctx_expand(tag=N)` from store (store original part
   content at tag-assignment time, or re-derive from `conversation_messages`
   — decide in spike: persisting originals is simpler and matches upstream).
5. **Tests**: pytest — range parsing, protection veto, skeleton vs full
   boundaries, pair integrity (no orphan tool results), byte-identical
   replay across passes, unknown/already-dropped errors, clone isolation.
6. **Trial**: scratch profile, `context.engine: ctx-reduce`, long session
   with large tool outputs; measure prompt-token drop and confirm
   `ctx_expand` restores verbatim.
7. **Publish prep**: README, plugin manifest, MIT + upstream attribution
   note, submit to Hermes plugin catalog.

## Risks / unknowns

- `select_context` runs on retries too — tagging must be idempotent
  (strip existing `§N§` prefixes before re-tagging; upstream has 8 passes
  of malformed-prefix stripping for a reason).
- Anthropic signed-thinking adjacency: dropping beside a reasoning block
  may need skeleton-forcing; verify with a Claude model in trial.
- Gateway subagents share the process — engine instances are per-agent
  via `clone_for_agent`; tags must be session-scoped, never global.
- SQLite writes from concurrent agents: WAL mode + short transactions.
