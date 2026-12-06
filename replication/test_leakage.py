"""Check that the trial left out never reaches the model of its fold.

    python -m unittest replication/test_leakage.py

The data are random, so the test needs neither the recordings nor the audio.
Trial 0 is left out; it is then replaced by other data, and everything fitted
in the fold must come out the same.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replicate as r


def recording(seed, trials=4, n=9000):
    rng = np.random.default_rng(seed)
    env = [np.convolve(rng.standard_normal(n), np.ones(8) / 8, "same") for _ in range(trials)]
    mixing = rng.standard_normal((1, 128))
    eeg = [np.roll(e, 10)[:, None] @ mixing + rng.standard_normal((n, 128)) for e in env]
    return eeg, env


class HeldOutTrial(unittest.TestCase):
    def setUp(self):
        self.eeg, self.env = recording(0)
        other_eeg, other_env = recording(1)
        self.eeg2 = [other_eeg[0]] + self.eeg[1:]
        self.env2 = [other_env[0]] + self.env[1:]
        self.rest = [1, 2, 3]

    def fold(self, name, eeg, env, shift=10):
        x, y, maps = r.features(name, eeg, env, self.rest)
        xs, ys = r.at(shift, x, y)
        model, seen = r.fit(name, [xs[k] for k in self.rest], [ys[k] for k in self.rest])
        return x, y, maps, model, seen

    def test_pca_and_weights(self):
        for name in r.MODELS:
            with self.subTest(model=name):
                a = self.fold(name, self.eeg, self.env)
                b = self.fold(name, self.eeg2, self.env2)
                for p, q in zip(a[2], b[2]):
                    np.testing.assert_allclose(np.abs(p), np.abs(q), atol=1e-8)
                for attr in ("coef_", "x_weights_", "y_weights_", "x_mean_", "y_mean_"):
                    if hasattr(a[3], attr):
                        np.testing.assert_allclose(np.abs(getattr(a[3], attr)), np.abs(getattr(b[3], attr)),
                                                   atol=1e-8)
                np.testing.assert_allclose(a[4], b[4])
                if name == "forward":
                    self.assertEqual(a[3].channel_, b[3].channel_)

    def test_classifier_training_data(self):
        for name in ("backward", "forward", "cca3"):
            with self.subTest(model=name):
                x, y, *_ = self.fold(name, self.eeg, self.env)
                x2, y2, *_ = self.fold(name, self.eeg2, self.env2)
                a = r.segment_scores(name, x, y, 0, self.rest, 10)
                b = r.segment_scores(name, x2, y2, 0, self.rest, 10)
                for (_, seen), (_, seen2) in zip(a, b):
                    for s, t in zip(seen, seen2):
                        np.testing.assert_allclose(np.abs(s), np.abs(t), atol=1e-8)

    def test_held_out_trial_matters(self):
        x, y, *_ = self.fold("cca1", self.eeg, self.env)
        x2, y2, *_ = self.fold("cca1", self.eeg2, self.env2)
        self.assertFalse(np.allclose(x[0], x2[0]))


if __name__ == "__main__":
    unittest.main()
