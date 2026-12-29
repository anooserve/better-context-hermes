import json
import tempfile
import unittest
from pathlib import Path

from better_context_reduce_pkg.apply import apply_drops, placeholder
from better_context_reduce_pkg.ranges import parse_range_string
from better_context_reduce_pkg.store import Store
from better_context_reduce_pkg.tagger import tag_messages


def _conv():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question " + "x" * 400},
        {"role": "assistant", "content": "old answer",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "listing " + "y" * 400},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "new answer"},
    ]


class RangeTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_range_string("3-5,8,12-15"), [3, 4, 5, 8, 12, 13, 14, 15])
        self.assertEqual(parse_range_string(" 1 , 2-2 "), [1, 2])

    def test_bad(self):
        for bad in ("", "0", "5-3", "a", "1-", "1,,2"):
            with self.assertRaises(ValueError, msg=bad):
                parse_range_string(bad)


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._tmp.name) / "db.sqlite")
        self.tagged = tag_messages(_conv(), "s1", self.store)
        # tags: 1=user old, 2=assistant old, 3=tool result, 4=new user, 5=new assistant

    def tearDown(self):
        self._tmp.cleanup()

    def _queue(self, *numbers):
        for n in numbers:
            self.store.queue_drop("s1", n, 1)

    def test_no_pending_is_tagged_only(self):
        out = apply_drops(self.tagged, "s1", self.store, context_length=1000)
        self.assertEqual(out, self.tagged)

    def test_text_drop_becomes_placeholder_and_persists(self):
        self._queue(1)
        out = apply_drops(self.tagged, "s1", self.store, context_length=1000)
        self.assertEqual(out[1]["content"], placeholder(1))
        self.assertEqual(self.store.get_tag_by_number("s1", 1)["status"], "dropped")
        self.assertEqual(self.store.pending_drops("s1"), [])
        # Replay is byte-identical without re-deciding.
        self.assertEqual(out, apply_drops(self.tagged, "s1", self.store, context_length=1000))

    def test_recent_tool_drop_is_skeleton(self):
        self._queue(3)
        out = apply_drops(self.tagged, "s1", self.store, context_length=1000)
        self.assertEqual(out[3]["content"], placeholder(3))
        self.assertEqual(out[2]["tool_calls"][0]["function"]["arguments"], '{"command":"ls"}')
        self.assertEqual(self.store.get_tag_by_number("s1", 3)["drop_mode"], "skeleton_real")

    def test_old_tool_drop_is_full_pair_removal(self):
        self._queue(3)
        out = apply_drops(self.tagged, "s1", self.store, context_length=1000,
                          skeleton_window=0)
        self.assertNotIn("c1", json.dumps(out))
        self.assertFalse(any(m.get("role") == "tool" for m in out))
        self.assertEqual(self.store.get_tag_by_number("s1", 3)["drop_mode"], "full")

    def test_reasoning_content_field_is_vetoed(self):
        # Hermes form: reasoning rides as a top-level field, content is a str.
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old " + "x" * 400},
            {"role": "assistant", "content": "answer beside reasoning " + "y" * 400,
             "reasoning_content": "signed reasoning block"},
            {"role": "user", "content": "new question"},
        ]
        store = Store(Path(self._tmp.name) / "db4.sqlite")
        tagged = tag_messages(msgs, "s4", store)
        store.queue_drop("s4", 2, 1)
        out = apply_drops(tagged, "s4", store, context_length=200_000)
        self.assertIn("answer beside reasoning", out[2]["content"])
        self.assertIn(2, store.pending_drops("s4"))

    def test_thinking_adjacent_text_is_vetoed(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old " + "x" * 400},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "reasoning here"},
                {"type": "text", "text": "answer beside reasoning " + "y" * 400},
            ]},
            {"role": "user", "content": "new question"},
        ]
        store = Store(Path(self._tmp.name) / "db2.sqlite")
        tagged = tag_messages(msgs, "s2", store)
        store.queue_drop("s2", 2, 1)  # the text part beside the thinking block
        # Large window: the tail budget alone would allow the drop.
        out = apply_drops(tagged, "s2", store, context_length=200_000)
        self.assertIn("answer beside reasoning", out[2]["content"][1]["text"])
        self.assertIn(2, store.pending_drops("s2"))

    def test_small_history_large_window_drops_old(self):
        # Regression: 8% of a 200k window (16k tokens) exceeded this whole
        # history's mass, so every drop was held forever. The last-6-messages
        # cap must let old tags drop even when the budget would not.
        msgs = [{"role": "system", "content": "sys"}]
        msgs += [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i} " + "z" * 100}
                 for i in range(10)]
        store = Store(Path(self._tmp.name) / "db3.sqlite")
        tagged = tag_messages(msgs, "s3", store)
        store.queue_drop("s3", 1, 1)  # oldest user message
        out = apply_drops(tagged, "s3", store, context_length=200_000)
        self.assertEqual(out[1]["content"], placeholder(1))
        self.assertNotIn(1, store.pending_drops("s3"))

    def test_protected_tail_vetoes(self):
        # Tiny window: only the last ~16 tokens protected -> tag 5 held, tag 1 applied.
        self._queue(1, 5)
        out = apply_drops(self.tagged, "s1", self.store, context_length=1000,
                          protected_fraction=0.08)
        self.assertEqual(out[1]["content"], placeholder(1))
        self.assertIn("§5§", out[5]["content"])
        self.assertIn(5, self.store.pending_drops("s1"))


class EngineToolTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        from better_context_reduce_pkg.engine import BetterContextEngine
        self.engine = BetterContextEngine(db_path=Path(self._tmp.name) / "db.sqlite")
        self.engine.on_session_start("s1")
        self.engine.context_length = 200_000
        self.engine.select_context(_conv())

    def tearDown(self):
        self._tmp.cleanup()

    def test_better_context_reduce_queues_only(self):
        resp = json.loads(self.engine.handle_tool_call("better_context_reduce", {"drop": "1,3"}))
        self.assertEqual(resp["queued"], [1, 3])
        # Queue-only: next select_context applies, tool result untouched until then.
        self.assertEqual(self.engine._store.pending_drops("s1"), [1, 3])

    def test_better_context_search_finds_and_snippets(self):
        resp = json.loads(self.engine.handle_tool_call("better_context_search", {"query": "OLD QUESTION"}))
        self.assertEqual(len(resp["results"]), 1)
        self.assertEqual(resp["results"][0]["tag"], 1)
        self.assertIn("old question", resp["results"][0]["snippet"])
        # LIKE wildcards in the query are literal, not patterns.
        self.assertEqual(json.loads(self.engine.handle_tool_call(
            "better_context_search", {"query": "old_questio%"}))["results"], [])
        self.assertEqual(json.loads(self.engine.handle_tool_call(
            "better_context_search", {"query": "  "}))["results"], [])

    def test_profile_config_yaml_settings(self):
        from better_context_reduce_pkg.engine import BetterContextEngine
        home = Path(self._tmp.name) / "home"
        home.mkdir()
        (home / "config.yaml").write_text(
            "context:\n  engine: better-context\n  better_context_reduce:\n"
            "    protected_tokens: 42\n    skeleton_window: 3\n"
            "    skeleton_max_input_bytes: 64\nmodel: {}\n")
        eng = BetterContextEngine(db_path=Path(self._tmp.name) / "c.sqlite",
                              hermes_home=str(home))
        eng.on_session_start("cfg1")
        self.assertEqual(eng.protected_budget_tokens, 42)
        self.assertEqual(eng.skeleton_window, 3)
        self.assertEqual(eng.skeleton_max_input_bytes, 64)
        # .env still wins over config.yaml.
        (home / ".env").write_text("BETTER_CONTEXT_PROTECTED_TOKENS=7\n")
        eng2 = BetterContextEngine(db_path=Path(self._tmp.name) / "c2.sqlite",
                               hermes_home=str(home))
        eng2.on_session_start("cfg2")
        self.assertEqual(eng2.protected_budget_tokens, 7)

    def test_clone_gets_own_session_tags(self):
        # Host clones the engine per agent then calls on_session_start(child).
        child = self.engine.clone_for_agent()
        child.on_session_start("child-1")
        out = child.select_context(_conv())
        self.assertTrue(out[1]["content"].startswith("§1§"))
        # Parent's numbering and pending state are untouched by the child.
        self.assertEqual(self.engine._store.pending_drops("s1"), [])
        self.assertEqual(child._store.pending_drops("child-1"), [])
        self.engine.handle_tool_call("better_context_reduce", {"drop": "1"})
        self.assertEqual(self.engine._store.pending_drops("s1"), [1])
        self.assertEqual(child._store.pending_drops("child-1"), [])

    def test_arc_drop_removes_whole_parallel_batch(self):
        conv = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do two things"},
            {"role": "assistant", "content": "running both",
             "tool_calls": [
                 {"id": "c1", "type": "function",
                  "function": {"name": "terminal", "arguments": '{"command":"ls"}'}},
                 {"id": "c2", "type": "function",
                  "function": {"name": "terminal", "arguments": '{"command":"pwd"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "listing " + "y" * 200},
            {"role": "tool", "tool_call_id": "c2", "content": "path " + "z" * 200},
        ]
        conv += [{"role": "user" if i % 2 == 0 else "assistant", "content": f"filler{i}"}
                 for i in range(8)]
        self.engine.select_context(conv)
        store = self.engine._store
        tool_tags = [store.get_tag("s1", o, 0)["tag_number"] for o in (3, 4)]
        resp = json.loads(self.engine.handle_tool_call("better_context_reduce", {"drop": f"arc:{tool_tags[0]}"}))
        self.assertEqual(resp["queued"], tool_tags)
        self.assertEqual(resp["arcs_expanded"], {str(tool_tags[0]): tool_tags})
        self.assertEqual(store.pending_force_full("s1"), set(tool_tags))
        # Apply: both pairs removed even though skeleton window would keep
        # recent small calls; issuing assistant text is preserved.
        out = self.engine.select_context(conv)
        dump = json.dumps(out)
        self.assertNotIn("listing", dump)
        self.assertNotIn("path " + "z" * 200, dump)
        self.assertNotIn('"id": "c1"', dump)
        self.assertNotIn('"id": "c2"', dump)
        self.assertIn("running both", dump)
        for t in tool_tags:
            self.assertEqual(store.get_tag_by_number("s1", t)["drop_mode"], "full")

    def test_arc_unknown_and_non_arc_seed(self):
        self.assertIn("Unknown arc seed", self.engine.handle_tool_call(
            "better_context_reduce", {"drop": "arc:99"}))
        # Tag 1 is the opening user message: no tool arc.
        self.assertIn("no tool arc", self.engine.handle_tool_call(
            "better_context_reduce", {"drop": "arc:1"}))

    def test_better_context_reduce_unknown_and_duplicate(self):
        self.assertIn("Unknown", self.engine.handle_tool_call("better_context_reduce", {"drop": "99"}))
        self.engine.handle_tool_call("better_context_reduce", {"drop": "1"})
        resp = json.loads(self.engine.handle_tool_call("better_context_reduce", {"drop": "1"}))
        self.assertEqual(resp["queued"], [])
        self.assertEqual(resp["already_dropped_or_queued"], [1])

    def test_better_context_expand_roundtrip(self):
        resp = json.loads(self.engine.handle_tool_call("better_context_expand", {"tag": 1}))
        self.assertTrue(resp["content"].startswith("old question"))
        self.assertEqual(resp["status"], "active")

    def test_schemas_cover_tools(self):
        names = {s["name"] for s in self.engine.get_tool_schemas()}
        self.assertEqual(names, {"better_context_reduce", "better_context_expand", "better_context_search", "better_context_status"})


if __name__ == "__main__":
    unittest.main()
