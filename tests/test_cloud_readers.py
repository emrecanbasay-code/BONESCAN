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

KEYS = {"ANTHROPIC_API_KEY": "gizli-a", "OPENAI_API_KEY": "gizli-o", "GEMINI_API_KEY": "",
        "BONESCAN_GEMINI_VOTE": "", "BONESCAN_LOCAL": "1", "BONESCAN_API_KEY": ""}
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


def gemini_ok(fracture="yes", box=(200, 100, 400, 300), **over):
    text = json.dumps({"fracture": fracture, "bone": "Radius", "region": "distal", "note": "n", "box_2d": box})
    return response(200, {"status": "completed", "steps": [
        {"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": text}]}],
        "usage": {"total_input_tokens": 5, "total_output_tokens": 7, "total_thought_tokens": 20,
                  "total_tokens": 32}, **over})


class ReaderTest(unittest.TestCase):
    def run_with(self, claude, gpt, env=KEYS, gemini=None, only=None):
        self.calls = {}

        def post(url, headers, json, timeout):
            who = "claude" if "anthropic" in url else "gemini" if "googleapis" in url else "gpt"
            self.calls.setdefault(who, []).append((headers, json))
            return {"claude": claude, "gpt": gpt, "gemini": gemini}[who]

        with mock.patch.dict(os.environ, env), mock.patch("requests.post", post), mock.patch("time.sleep"):
            return {k: f.result() for k, f in c.start(RGB, only).items()}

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

    def test_gemini(self):
        env = {**KEYS, "GEMINI_API_KEY": "gizli-g"}
        r = self.run_with(claude_ok(answer("no", (0,) * 4)), gpt_ok(answer("no", (0,) * 4)), env, gemini_ok())
        g = r["gemini"]
        # box_2d [ymin, xmin, ymax, xmax] / 1000 -> özgün piksel [x0, y0, x1, y1] (373x454)
        for got, want in zip(g["box"], (37.3, 90.8, 111.9, 181.6)):
            self.assertAlmostEqual(got, want, places=3)
        self.assertEqual((g["input_tokens"], g["output_tokens"]), (5, 27))  # düşünme dahil
        body = self.calls["gemini"][0][1]
        self.assertFalse(body["store"])
        self.assertIn("box_2d", body["input"][1]["text"])
        self.assertIn("in pixels", self.calls["claude"][0][1]["messages"][0]["content"][1]["text"])

        with mock.patch.dict(os.environ, env):
            v = c.vote(False, False, r)  # oy vermez ama yeşil sonucu engeller
            self.assertEqual((v["count"], v["total"], v["level"], v["observers"]), (0, 4, "review", ["gemini"]))
            self.assertEqual(c.vote(True, False, r)["level"], "review")
        with mock.patch.dict(os.environ, {**env, "BONESCAN_GEMINI_VOTE": "1"}):
            v = c.vote(True, False, r)
            self.assertEqual((v["count"], v["total"], v["level"], v["observers"]), (2, 5, "suspect", []))

    def test_gemini_errors(self):
        env = {**KEYS, "GEMINI_API_KEY": "gizli-g"}
        for bad in (gemini_ok(status="incomplete"), gemini_ok(box=(1, 2)),
                    response(400, {"error": {"message": "API key not valid."}})):
            r = self.run_with(None, None, env, bad, only=["gemini"])
            self.assertEqual(list(r), ["gemini"])  # only: diğerlerine istek gitmez
            self.assertEqual(list(self.calls), ["gemini"])
            self.assertTrue(r["gemini"]["error"])
            self.assertNotIn("gizli", json.dumps(r))
        self.assertIn("geçersiz", r["gemini"]["error"])

    def test_vote(self):
        def level(yolo, conv, *answers):
            return c.vote(yolo, conv, {str(i): {"fracture": a} for i, a in enumerate(answers)})["level"]
        self.assertEqual(level(False, False, "no", "no"), "clear")
        self.assertEqual(level(False, False, "uncertain", "no"), "review")
        self.assertEqual(level(True, False, "no", "no"), "review")
        self.assertEqual(level(False, False, "yes", "yes"), "suspect")


if __name__ == "__main__":
    unittest.main()
