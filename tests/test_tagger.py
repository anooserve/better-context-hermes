import copy
import json
import tempfile
import unittest
from pathlib import Path

from better_context_reduce_pkg.store import Store
from better_context_reduce_pkg.tagger import tag_messages

MSGS = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "List the files in /tmp."},
    {
        "role": "assistant",
        "content": "Listing them now.",
        "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "terminal", "arguments": '{"command": "ls /tmp"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "a.txt\nb.txt\n"},
    {"role": "assistant", "content": "Two files: a.txt and b.txt."},
]


class TaggerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._tmp.name) / "better-context.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_tags_text_and_tool_parts_only(self):
        out = tag_messages(MSGS, "sess-1", self.store)
        self.assertEqual(out[0]["content"], "You are helpful.")  # system untouched
        self.assertTrue(out[1]["content"].startswith("§1§ "))
        self.assertTrue(out[2]["content"].startswith("§2§ "))
        self.assertTrue(out[3]["content"].startswith("§3§ "))
        self.assertTrue(out[4]["content"].startswith("§4§ "))
        self.assertEqual(
            json.loads(out[2]["tool_calls"][0]["function"]["arguments"]),
            {"command": "ls /tmp"},
        )

    def test_input_not_mutated(self):
        original = copy.deepcopy(MSGS)
        tag_messages(MSGS, "sess-1", self.store)
        self.assertEqual(MSGS, original)

    def test_stable_across_calls(self):
        self.assertEqual(
            tag_messages(MSGS, "sess-1", self.store),
            tag_messages(MSGS, "sess-1", self.store),
        )

    def test_retagging_is_idempotent(self):
        once = tag_messages(MSGS, "sess-1", self.store)
        self.assertEqual(once, tag_messages(once, "sess-1", self.store))

    def test_fingerprint_change_gets_new_tag(self):
        first = tag_messages(MSGS, "sess-1", self.store)
        changed = copy.deepcopy(MSGS)
        changed[1]["content"] = "Different question entirely."
        out = tag_messages(changed, "sess-1", self.store)
        self.assertTrue(out[1]["content"].startswith("§"))
        self.assertNotEqual(out[1]["content"], first[1]["content"])
        self.assertIn("Different question entirely.", out[1]["content"])

    def test_list_content_parts(self):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}]
        out = tag_messages(msgs, "sess-1", self.store)
        self.assertTrue(out[0]["content"][0]["text"].startswith("§1§ hello"))
        self.assertEqual(out[0]["content"][1]["type"], "image_url")


if __name__ == "__main__":
    unittest.main()
