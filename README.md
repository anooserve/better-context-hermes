# ctx-reduce

Tag-and-drop context reduction for Hermes Agent, as a context-engine plugin.

Every text part and tool result in the outgoing request gets a stable `§N§`
prefix. The agent can then drop chunks it has finished with — queue-only,
applied on the next request, fully recoverable. The stored transcript is
never rewritten; tagging and drops apply to the request copy only.
Compaction still delegates to Hermes' stock compressor.

## Tools

| Tool | What it does |
|---|---|
| `ctx_reduce(drop)` | Queue tags for removal: `"3-5,8,12-15"`, or `arc:N` to drop every tool result issued by the arc (assistant turn's tool-call batch) containing tag `N` |
| `ctx_expand(tag)` | Recover the original content of any tagged or dropped item, verbatim |
| `ctx_search(query, limit)` | Find tagged history (including dropped items) by substring; returns snippets |
| `ctx_status()` | Pending drops, context length, protection budget |

Drops take effect on the next request: text becomes `[dropped §N§]`, older or
large tool drops remove the whole call+result pair, and recent small tool
calls keep their real arguments with a stubbed result. The newest 8% of the
window or last 6 messages (whichever is smaller) is protected, and text
beside reasoning is never dropped.

## Install

```sh
cp -r ctx-reduce ~/.hermes/plugins/
hermes plugins enable ctx-reduce
hermes config set context.engine ctx-reduce
hermes gateway restart
```

Both settings matter: `context.engine` selects the engine, and
`plugins.enabled` gates execution of user plugin code (anything in
`plugins.disabled` is refused even if `context.engine` names it).

## Settings

In the profile's `config.yaml`:

```yaml
context:
  engine: ctx-reduce
  ctx_reduce:
    protected_tokens: 24576      # explicit protection budget (tokens)
    skeleton_window: 20          # recent tool calls eligible for skeleton drops
    skeleton_max_input_bytes: 1024
```

`CTX_REDUCE_*` environment variables in the profile's `.env` override these.

## Development

```sh
python -m unittest discover -s tests -t .
```

Keep `engine.py` the only module importing Hermes; `store.py`, `tagger.py`,
`apply.py`, and `ranges.py` are plain Python over SQLite, so the core can be
ported without the Hermes runtime.

## License

MIT — see [LICENSE](LICENSE).
