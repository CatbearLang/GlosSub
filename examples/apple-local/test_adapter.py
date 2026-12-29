"""Offline regression tests. Run with python3 -m unittest discover -s examples/apple-local."""
from pathlib import Path
import sys
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "bin"))
import demo

KIND = "translation_subtitle_batch"
PROMPT = """Translate ONLY these TARGET_CUES ids: [3, 4, 5]

CONTEXT_BEFORE (read-only, do NOT output):
2|-|本

TARGET_CUES:
3|S0|split|はい
4|-|いいえ
5|-|話

CONTEXT_AFTER (read-only, do NOT output):
6|-|次
"""


class AdapterTests(unittest.TestCase):
    @patch.object(demo, "generate")
    def test_one_rejection_uses_installed_engine_only_for_that_cue(self, generate):
        generate.side_effect = [demo.EngineError("rejected"), {"t": "Sí"}, {"t": "No"},
                                {"t": "Historia"}]
        response = demo.complete(KIND, PROMPT)
        self.assertEqual([(row["i"], row["t"]) for row in response["items"]],
                         [(3, "Sí"), (4, "No"), (5, "Historia")])
        self.assertEqual(generate.call_args_list, [
            call("translate", "はい"), call("translate-installed", "はい"),
            call("translate", "いいえ"), call("translate", "話")])

    @patch.object(demo, "generate")
    def test_failed_cue_is_missing_not_blank_or_music(self, generate):
        generate.side_effect = [demo.EngineError("rejected"), demo.EngineError("not installed"),
                                {"t": "No"}, {"t": "Historia"}]
        response = demo.complete(KIND, PROMPT)
        self.assertEqual([item["i"] for item in response["items"]], [4, 5])
        generate.side_effect = [demo.EngineError("rejected"), demo.EngineError("not installed")]
        with self.assertRaisesRegex(demo.EngineError, "Fragmento 3: rejected.*not installed"):
            demo.complete(KIND, "TARGET_CUES:\n3|-|はい\n")

    @patch.object(demo, "generate")
    def test_empty_and_oversized_outputs_are_rejected(self, generate):
        for result in ["", "   ", "x" * 61, "x" * 26, None]:
            generate.side_effect = [{"t": result}, {"t": "Sí"}]
            self.assertEqual(demo.translate(0, "はい"), "Sí")

    @patch.object(demo, "generate")
    def test_one_failed_alignment_keeps_other_groups(self, generate):
        group = {"s": [0], "t": "Sí"}
        generate.side_effect = [demo.EngineError("rejected"), {"g": [group]}]
        response = demo.complete("align_subtitle_batch",
                                 "id=3\nsrc: 0:いいえ\ntgt: No\n\nid=4\nsrc: 0:はい\ntgt: Sí\n")
        self.assertEqual(response["cues"], [{"i": 4, "g": [group]}])


if __name__ == "__main__":
    unittest.main()
