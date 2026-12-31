---
name: better-context
description: Use when better_context_* tools are available.
---

# better-context — tagged context dropping

Use when the active context engine is `better-context` (check: `context.engine: better-context` in the profile config, or `§N§` tags visible in the conversation). Text parts and tool results carry stable `§N§` tags on the outgoing request only — the stored transcript is never rewritten.

## Tools

- `better_context_reduce(drop="3-5,8,12-15")` — queue tagged items for removal. **Queue only**: items stay fully readable until the next request, then become `[dropped §N§]` placeholders (text) or lose their tool call+result pair (older/large tool drops). Recent small tool calls keep their real arguments with a stubbed result. Use `arc:N` to drop every tool result issued by the arc (one assistant turn's tool-call batch) containing tag N — arc drops always remove the whole pair, and never drop the issuing assistant's text.
- `better_context_expand(tag=N)` — recover the original content of any tagged or dropped item, verbatim.
- `better_context_search(query, limit=10)` — find tagged history (including dropped items) by substring; returns snippets only, then `better_context_expand` for the full text.
- `better_context_status()` — pending drops, context length, protected budget.

## Context management habits (proactive, not reactive)

Context is a budget: manage it continuously, don't wait until it is full. The
goal is to keep the window small enough that the model stays sharp and caches
stay warm — aim to stay under ~25–30% of the window on ordinary work, and
treat anything above ~50% as a prompt to drop *now*, not later.

- **Check, then drop, after every completed step.** Call `better_context_status()`
  at milestones (task done, sub-task done, before a long investigation). If
  there is droppable material, drop it in the same turn — do not leave it for
  "later". Batch drops; one call per batch, not one per item.
- **Be aggressive with tool results — they are the bulk.** Grep output, file
  reads, terminal dumps, web extractions: once the conclusion is in your
  reply, a commit, a kanban comment, or a file, drop the original. Prefer
  `arc:N` drops for whole investigation batches — one call clears a turn's
  worth of tool pairs.
- **Record before you drop.** The rule that makes aggressive dropping safe:
  the conclusion must live somewhere durable (the file you edited, the board
  comment, your own summary in the reply) *before* the evidence is dropped.
  If you can't state the conclusion in one line, don't drop yet.
- **Expand, don't re-fetch.** Before re-reading a file, re-running a grep, or
  re-searching, try `better_context_search` / `better_context_expand` — the
  original is recoverable verbatim and costs far less than a fresh tool call.
- **Keep the protected zone clean.** Recent messages are protected
  automatically; don't hoard detail there. Put durable state in files and
  kanban comments, not in long chat recaps, so older turns can be dropped
  without losing the thread.
- **Drop early, drop often, verify cheaply.** A drop that turns out wrong is
  recoverable with one `expand` call. A full window that degrades reasoning
  is not. When in doubt between dropping and keeping, drop — and note what
  you dropped so `expand` is a one-liner if needed.

## Principles

- **Drop in decay order, not cliff order.** Oldest first, tool results before
  text, text last. History should fade gracefully — a turn you worked on 30
  minutes ago is droppable; the turn you just finished is not, however
  tempting. Age-based shedding is the default; agent-driven drops are the
  exception for obviously dead material.
- **Capture while you drop.** Before dropping a turn that settled something,
  promote it — `fact_store` for durable facts, a kanban comment for task
  state, a file for anything longer. A drop with nothing recorded is amnesia;
  a drop with the fact saved is compression.
- **Consolidate, don't just accumulate.** Periodically run `fact_store
  review` / check for duplicates and end facts that no longer hold, and prune
  stale kanban comments. Memory quality decays without maintenance.
- **One context manager per profile.** Two managers double-compress and
  thrash the cache. Hermes has `better-context` and `ctx-reduce` as separate
  engines; use exactly one per profile, and don't hand-manage drops on top of
  an automatic engine.
- **Recall is cheap; re-doing work is not.** `better_context_search` /
  `expand` is the recall path — use it before re-reading files, re-running
  greps, or re-searching the web for something you already found.
- **Deferred intentions need a home.** There is no deferred-note tool here:
  if you drop a turn where you decided to do something later, record the
  intention durably (kanban comment or todo) — dropped intentions are lost
  intentions.

## Never drop

- User messages, recent work (the newest ~8% of the window or last 6 messages, whichever is smaller, is protected automatically and drops there are held), anything beside signed thinking/reasoning (held automatically), `better_context_reduce`'s own calls, or anything you may need to quote exactly.
- If unsure, don't drop — `better_context_expand` recovery is possible, but a dropped item is out of the model's view until then.

## Notes

- Drops are decided once and replayed byte-identically, so prompt caches stay warm. Do not expect a drop to take effect on the current turn.
- Unknown, already-dropped, or pre-compaction tags are rejected with an error — re-check the visible `§N§` numbers.
- If the engine is not active, none of these tools exist; do not invent tags.

## Enablement and settings

Two toggles, not one: `context.engine: better-context` selects the engine (the real switch) and `plugins.enabled` gates execution of user plugin code — anything in `plugins.disabled` is refused even if `context.engine` names it. Settings live under `context.better_context:` in the profile `config.yaml` (`protected_tokens`, `skeleton_window`, `skeleton_max_input_bytes`); `BETTER_CONTEXT_*` in the profile `.env` overrides them.

Code changes need a gateway restart — the gateway caches plugin modules. A restart requested from inside the gateway process is blocked (it would kill the requesting process), so run `hermes gateway restart` from a separate shell; a restart requested mid-turn drains first and only relaunches after the active turn ends.

## Building / verifying the plugin

Source is `~/code/better-context-hermes`; the installed copy is `~/.hermes/plugins/better-context` (plus any per-profile `plugins/` dir that exists) — sync after edits. See `references/build-and-verify.md` for discovery, schema, rename propagation, and live-verification pitfalls.
