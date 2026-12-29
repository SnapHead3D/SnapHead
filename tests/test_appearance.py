"""Check directional correction with a generated diffuse chart."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
try:
    import numpy as np
    import cv2
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy and OpenCV")
class LightingTests(unittest.TestCase):
    def test_evidence_and_direction(self):
        from core.groom.appearance import equalize

        v, u = np.indices((1280, 1280), dtype="f")
        a = abs(u - 639.5)
        support = np.ones_like(a)
        bright = np.full((*a.shape, 3), 165, "f")
        dark = bright.copy()
        dark[:, 640:] -= 35
        for photo, w in [(bright, support), (dark, 0 * support), (dark[:, ::-1], support)]:
            test = dark.copy()
            equalize(test, photo, w, support, v, u, a, False)
            np.testing.assert_array_equal(test, dark)
        test = dark.copy()
        equalize(test, dark, support, support, v, u, a, False)
        self.assertGreater(test[446, 830, 0], dark[446, 830, 0])
        self.assertLess(test[446, 830, 0], bright[446, 830, 0])
        np.testing.assert_array_equal(test[1000:], dark[1000:])


if __name__ == "__main__":
    unittest.main()
