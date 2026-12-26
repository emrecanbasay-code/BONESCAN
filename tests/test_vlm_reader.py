"""python -m unittest tests.test_vlm_reader  (model ağırlığı gerekmez)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlm_reader import report_flags_fracture, vote  # noqa: E402


class ReportTest(unittest.TestCase):
    def check(self, expected, *reports):
        for r in reports:
            self.assertEqual(report_flags_fracture(r), expected, r)

    def test_fracture(self):
        self.check(True,
                   "Fracture of the left distal tibia and fibula. A cast is in place.",
                   "No acute fracture in the left foot. There is a fracture at the base of the right fifth metatarsal.",
                   "Fracture of the left distal humerus. The proximal ulna shows a healed fracture.")

    def test_no_fracture(self):
        self.check(False,
                   "No acute fracture in the left wrist.",
                   "Osteopenia is noted. No fracture is visible in the left ankle.",
                   "Severe osteoarthritis at right knee.",
                   "Evidence of prior fracture of the calcaneus. No acute fracture is noted.")


class VoteTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(vote(False, 0.1, 0.37, False)["level"], "clear")
        self.assertEqual(vote(True, 0.1, 0.37, False)["level"], "review")
        self.assertEqual(vote(True, 0.1, 0.37, True)["level"], "suspect")
        self.assertEqual(vote(True, 0.37, 0.37, True)["count"], 3)


if __name__ == "__main__":
    unittest.main()
