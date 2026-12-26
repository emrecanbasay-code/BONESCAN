"""python -m unittest tests.test_cloud_readers  (ağ ve anahtar gerekmez)"""
import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cloud_readers as c  # noqa: E402

KEYS = {"ANTHROPIC_API_KEY": "gizli-a", "OPENAI_API_KEY": "gizli-o", "BONESCAN_LOCAL": "1", "BONESCAN_API_KEY": ""}
RGB = np.zeros((454, 373, 3), np.uint8)


def answer(fracture="yes", box=(100, 200, 300, 400)):
    return json.dumps({"fracture": fracture, "bone": "Radius", "region": "distal", "note": "n",
                       "box": dict(zip(("x_min", "y_min", "x_max", "y_max"), box))})


def response(status, body):
    r = mock.Mock(status_code=status)
    r.json.return_value = body
    return r


def claude_ok(text):
    return response(200, {"stop_reason": "end_turn", "content": [{"type": "thinking"}, {"type": "text", "text": text}],
                          "usage": {"input_tokens": 5, "output_tokens": 7}})


def gpt_ok(text):
    return response(200, {"status": "completed", "usage": {"input_tokens": 5, "output_tokens": 7}, "output": [
        {"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": text}]}]})


class ReaderTest(unittest.TestCase):
    def run_with(self, claude, gpt, env=KEYS):
        self.calls = {}

        def post(url, headers, json, timeout):
            who = "claude" if "anthropic" in url else "gpt"
            self.calls.setdefault(who, []).append((headers, json))
            return claude if who == "claude" else gpt

        with mock.patch.dict(os.environ, env), mock.patch("requests.post", post), mock.patch("time.sleep"):
            return {k: f.result() for k, f in c.start(RGB).items()}

    def test_reads_and_scales_box(self):
        r = self.run_with(claude_ok(answer()), gpt_ok(answer("no")))
        sent = 1024 / 454
        self.assertEqual(r["claude"]["fracture"], "yes")
        self.assertAlmostEqual(r["claude"]["box"][0], 100 / sent, delta=0.5)
        self.assertEqual((r["gpt"]["fracture"], r["gpt"]["box"]), ("no", None))
        png = base64.b64decode(self.calls["claude"][0][1]["messages"][0]["content"][0]["source"]["data"])
        self.assertEqual(max(Image.open(io.BytesIO(png)).size), 1024)
        self.assertFalse(self.calls["gpt"][0][1]["store"])

    def test_errors_do_not_leak_keys(self):
        r = self.run_with(response(401, {}), response(500, {"error": {"message": "x"}}))
        self.assertIn("anahtarı", r["claude"]["error"])
        self.assertEqual(len(self.calls["gpt"]), 2)  # bir kez yeniden dener
        self.assertNotIn("gizli", json.dumps(r))

    def test_incomplete_answers(self):
        bad = response(200, {"stop_reason": "schema_enforcement_failed", "content": []})
        r = self.run_with(bad, gpt_ok("bozuk"))
        self.assertTrue(r["claude"]["error"] and r["gpt"]["error"])
        self.assertIsNone(c.vote(True, True, r))

    def test_open_server_needs_password(self):
        env = {**KEYS, "BONESCAN_LOCAL": ""}
        self.assertEqual(self.run_with(None, None, env), {})
        with mock.patch.dict(os.environ, {**env, "BONESCAN_API_KEY": "x"}):
            self.assertEqual(c.available(), ["claude", "gpt"])

    def test_vote(self):
        def level(yolo, conv, *answers):
            return c.vote(yolo, conv, {str(i): {"fracture": a} for i, a in enumerate(answers)})["level"]
        self.assertEqual(level(False, False, "no", "no"), "clear")
        self.assertEqual(level(False, False, "uncertain", "no"), "review")
        self.assertEqual(level(True, False, "no", "no"), "review")
        self.assertEqual(level(False, False, "yes", "yes"), "suspect")


if __name__ == "__main__":
    unittest.main()
