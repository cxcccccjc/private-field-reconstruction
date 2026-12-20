"""Numerical checks for the signed channel and the synthetic reconstruction."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from reconstruct import reconstruct, signed, exact


class TestPCFR(unittest.TestCase):
    def test_channel(self):
        for eps, keys, size in [(0.5, 3, 80), (1, 3, 80), (1.5, 2, 40), (4, 1, 10)]:
            with self.subTest(epsilon=eps):
                self.assertEqual(signed.optimal(eps), keys)
                states, law = signed.matrix(keys, eps)
                self.assertEqual(law.shape, (10, size))
                np.testing.assert_allclose(law.sum(axis=1), 1)
                np.testing.assert_array_equal(states.sum(axis=1), keys)
                self.assertTrue((states.reshape(-1, 5, 2).sum(axis=-1) <= 1).all())
                self.assertTrue((law.max(axis=0) <= np.exp(eps) * law.min(axis=0) + 1e-13).all())
                key_gain, sign_gain = signed.gains(keys, eps)
                counts = (law @ states).reshape(10, 5, 2)
                total = (counts.sum(axis=2) - (keys - key_gain) / 5) / key_gain
                contrast = (counts[:, :, 0] - counts[:, :, 1]) / sign_gain
                observed = np.repeat(np.eye(5), 2, axis=0)
                np.testing.assert_allclose(total, observed, atol=1e-12)
                np.testing.assert_allclose(
                    contrast, observed * (-1) ** np.arange(10)[:, None], atol=1e-12
                )

    def test_prediction(self):
        pred, truth, fit, bounds, counts = reconstruct()
        self.assertEqual(pred.shape, (2, 1, 8, 8))
        self.assertEqual(pred.shape, truth.shape)
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(np.all(np.abs(pred) <= 2))
        self.assertTrue(0 <= fit["weight"] <= 1)
        self.assertEqual(bounds.shape, (16, 19, 2))
        self.assertTrue(np.all((bounds >= 0) & (bounds <= 1)))
        np.testing.assert_array_equal(counts.sum(axis=-1), 3 * 1024)
        np.testing.assert_allclose(pred, reconstruct()[0], atol=1e-12, rtol=1e-12)

    def test_interval_envelope_and_cap(self):
        histogram = np.zeros((1, 2, 10), dtype=int)
        histogram[:, :, 0] = 1024
        raw = exact.cp(histogram, 1, 4, 2048, 0, close=False)
        closed = exact.cp(histogram, 1, 4, 2048, 0)
        adjusted = exact.cp(histogram, 1, 4, 2048, 102)
        self.assertGreater(raw.max(), 0)
        self.assertTrue((closed >= raw).all())
        self.assertTrue((adjusted <= closed).all())
        np.testing.assert_allclose(closed[:, :, 1], 0)


if __name__ == "__main__":
    unittest.main()
