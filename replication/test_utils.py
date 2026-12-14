"""Checks of utils.py against direct computations.

    python -m unittest replication/test_utils.py

The data are random, so the tests need neither the recordings nor the audio.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils


def mixture(seed, n=5000, sources=6, channels=24, noise=0.05):
    """Channels that mix a few smooth sources, plus a little noise of their own."""
    rng = np.random.default_rng(seed)
    s = lfilter(np.ones(5) / 5, 1, rng.standard_normal((n, sources)), axis=0)
    x = s @ rng.standard_normal((sources, channels)) + noise * rng.standard_normal((n, channels))
    return x / x.std(0)


class Filters(unittest.TestCase):
    def test_dsample(self):
        x = np.arange(20.0).reshape(10, 2)
        np.testing.assert_allclose(utils.dsample(x, 3), [x[:3].mean(0), x[3:6].mean(0), x[6:9].mean(0)])

    def test_smooth(self):
        x = np.random.default_rng(0).standard_normal((200, 3))
        y = utils.smooth(x, 4)
        for t in range(3, 200):
            np.testing.assert_allclose(y[t], x[t - 3:t + 1].mean(0))
        # a fractional width gives the oldest sample part of a weight
        y = utils.smooth(x, 2.5)
        np.testing.assert_allclose(y[10], (x[10] + x[9] + 0.5 * x[8]) / 2.5)

    def test_multismooth(self):
        x = np.random.default_rng(1).standard_normal((100, 2))
        y = utils.multismooth(x, [1, 2, 4])
        self.assertEqual(y.shape, (100, 6))
        np.testing.assert_allclose(y[:, 0], x[:, 0])
        np.testing.assert_allclose(y[:, 2], utils.smooth(x[:, :1], 4)[:, 0])
        np.testing.assert_allclose(y[:, 3], x[:, 1])

    def test_multishift(self):
        x = np.arange(10.0)[:, None] * [1, 10]
        y = utils.multishift(x, [0, 2])
        np.testing.assert_array_equal(y[:, :2], np.c_[x[:8, 0], x[2:, 0]])
        np.testing.assert_array_equal(y[:, 2:], np.c_[x[:8, 1], x[2:, 1]])

    def test_relshift(self):
        x, y = np.arange(10.0)[:, None], 100 + np.arange(10.0)[:, None]
        a, b = utils.relshift(x, y, 3)
        np.testing.assert_array_equal(a - b, 3 - 100)
        a, b = utils.relshift(x, y, -3)
        np.testing.assert_array_equal(a - b, -3 - 100)


class Regression(unittest.TestCase):
    def test_regw(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((500, 3))
        y = x @ rng.standard_normal((3, 2)) + 5 + 0.1 * rng.standard_normal((500, 2))
        design = np.c_[np.ones(500), x]
        fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        np.testing.assert_allclose(utils.regw(y, x), fit)

        w = (rng.random((500, 2)) > 0.2).astype(float)
        z = utils.regw(y, x, w)
        for c in range(2):
            keep = w[:, c] == 1
            b = np.linalg.lstsq(design[keep], y[keep, c], rcond=None)[0]
            np.testing.assert_allclose(z[:, c], design @ b)

    def test_detrend(self):
        rng = np.random.default_rng(3)
        t = np.linspace(-1, 1, 3000)[:, None]
        noise = 0.1 * rng.standard_normal((3000, 1))
        x = 5 + 3 * t - 4 * t ** 3 + noise
        x[1000:1050] += 100
        y, w = utils.detrend(x, 10)
        self.assertTrue(np.all(w[1000:1050] == 0))
        keep = np.r_[:1000, 1050:3000]
        np.testing.assert_allclose(y[keep], noise[keep], atol=0.05)


class Outliers(unittest.TestCase):
    def test_outliers(self):
        clean = mixture(4)
        x = clean.copy()
        x[2000:2030, 5] += 20
        w, y = utils.outliers(x, np.ones(x.shape), 2, 4)
        self.assertTrue(np.all(w[2000:2030, 5] == 0))
        self.assertLess(np.abs(y[2000:2030, 5] - clean[2000:2030, 5]).max(), 1)

    def test_sns(self):
        x = mixture(5)
        y = utils.sns(x, 10)
        c = x.T @ x
        r = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        for i in range(x.shape[1]):
            others = np.argsort(-r[:, i] ** 2, kind="stable")[1:11]
            b = np.linalg.lstsq(x[:, others], x[:, i], rcond=None)[0]
            np.testing.assert_allclose(y[:, i], x[:, others] @ b, rtol=1e-6, atol=1e-9)

    def test_find_bad_channels(self):
        rng = np.random.default_rng(6)
        x = mixture(6, channels=32)
        x[:, 3] = 40 * rng.standard_normal(len(x))
        x[:, 9] += 5000
        np.testing.assert_array_equal(utils.find_bad_channels(x, 0.5, 3, 3000, 1.5), [3, 9])
        np.testing.assert_array_equal(utils.find_bad_channels(x, 0.5, None, 3000), [9])
        np.testing.assert_array_equal(utils.find_bad_channels(x, 0.5, None, None, 1.5), [3, 9])

    def test_interpolate_bad_channels(self):
        positions = np.c_[[0.0, 1, 3, 4, 7, 12], np.zeros(6)]
        to_good, from_good = utils.interpolate_bad_channels([2, 3], positions)
        np.testing.assert_array_equal(to_good, np.eye(6)[:, [0, 1, 4, 5]])
        expected = np.zeros((4, 6))
        expected[[0, 1, 2, 3], [0, 1, 4, 5]] = 1
        # channel 2 is 2, 3 and 4 away from channels 1, 0 and 4; channel 3 is
        # 3 away from channels 1 and 4 (the lower number first), 4 from channel 0
        expected[[1, 0, 2], 2] = np.array([1 / 2, 1 / 3, 1 / 4]) / (1 / 2 + 1 / 3 + 1 / 4)
        expected[[1, 2, 0], 3] = np.array([1 / 3, 1 / 3, 1 / 4]) / (1 / 3 + 1 / 3 + 1 / 4)
        np.testing.assert_allclose(from_good, expected)


class CCA(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        common = rng.standard_normal((3000, 2))
        self.x = common @ rng.standard_normal((2, 5)) + rng.standard_normal((3000, 5))
        self.y = common @ rng.standard_normal((2, 3)) + rng.standard_normal((3000, 3))

    def test_cca(self):
        a, b, r = utils.cca([self.x], [self.y], [0])
        # the canonical correlations of the raw (not demeaned) data
        qx, qy = np.linalg.qr(self.x)[0], np.linalg.qr(self.y)[0]
        np.testing.assert_allclose(r[0], np.linalg.svd(qx.T @ qy, compute_uv=False), rtol=1e-6)
        u, v = self.x @ a[0], self.y @ b[0]
        np.testing.assert_allclose(u.T @ u, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(v.T @ v, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(u.T @ v, np.diag(r[0]), atol=1e-8)

    def test_shifts(self):
        y = np.roll(self.x[:, :1], -3, 0)  # y(t) = x(t + 3)
        _, _, r = utils.cca([self.x], [y], [0, 3, 6])
        self.assertAlmostEqual(r[1, 0], 1, places=8)
        self.assertLess(r[0, 0], 0.9)

    def test_held_out_trial(self):
        """A fold is fitted without its trial, and scored on it."""
        rng = np.random.default_rng(9)
        xx = [self.x[i::4] for i in range(4)]
        yy = [self.y[i::4] for i in range(4)]
        aa, bb, rr = utils.cca_crossvalidate(xx, yy, [0, 2])

        xx2 = [rng.standard_normal(xx[0].shape)] + xx[1:]
        yy2 = [rng.standard_normal(yy[0].shape)] + yy[1:]
        aa2, bb2, rr2 = utils.cca_crossvalidate(xx2, yy2, [0, 2])
        np.testing.assert_allclose(np.abs(aa2[0]), np.abs(aa[0]), atol=1e-10)
        np.testing.assert_allclose(np.abs(bb2[0]), np.abs(bb[0]), atol=1e-10)
        self.assertFalse(np.allclose(rr2[:, :, 0], rr[:, :, 0]))

        x, y = utils.relshift(xx[0], yy[0], 2)
        u, v = x @ aa[0][1], y @ bb[0][1]
        expected = [np.corrcoef(u[:, j], v[:, j])[0, 1] for j in range(u.shape[1])]
        np.testing.assert_allclose(rr[:, 1, 0], expected)


if __name__ == "__main__":
    unittest.main()
