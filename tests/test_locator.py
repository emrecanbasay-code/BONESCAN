"""python -m unittest tests.test_locator  (model ağırlığı gerekmez)"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import locator  # noqa: E402


def box(conf, *xyxy):
    return {"confidence": conf, "box": list(xyxy)}


class LocatorTest(unittest.TestCase):
    def test_select(self):
        self.assertEqual(locator.select([]), [])
        got = locator.select([box(0.2, 0, 0, 1, 1), box(0.4, 0, 0, 1, 1)])
        self.assertEqual([b["confidence"] for b in got], [0.4])  # düşük skorlu ek kutu yok
        got = locator.select([box(0.9 - i / 100, 0, 0, 1, 1) for i in range(8)])
        self.assertEqual(len(got), locator.MAX_BOXES)

    def test_confirm(self):
        got = locator.confirm([box(0.9, 0, 0, 10, 10), box(0.9, 50, 50, 60, 60)], [box(0.3, 1, 1, 9, 9)])
        self.assertEqual([b["confirms_yolo"] for b in got], [True, False])

    def test_wrong_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pt"
            p.write_bytes(b"baska dosya")
            with self.assertRaises(ValueError):
                locator.ensure_model(p)


if __name__ == "__main__":
    unittest.main()
