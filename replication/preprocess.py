"""Prepare the Natural Speech recordings as de Cheveigne et al. (2018) describe.

The EEG comes from the Dryad release of the Natural Speech set (128 Hz, cut at
the audio onset), the audio from the wav files of its OpenNeuro release
(ds004408), which are the same 20 segments.

    python replication/preprocess.py          # the eight subjects of the paper
    python replication/preprocess.py 4 9      # or any others

EEG, run by run: robust detrending with a 10th order polynomial, STAR, a 20 ms
boxcar, a 0.1 Hz high-pass (Butterworth, order 2) and the average reference,
then 64 Hz. The paper names the 64 Hz step first, but the boxcar is there to
remove 50 Hz and its harmonics, so like the authors' scripts we keep 128 Hz
until the end. The paper does not say what was done with electrodes that are
broken for a whole run. The authors' preprocessing script finds them after
detrending, cleans the other channels and then interpolates them from their
neighbours, and we do the same, with STAR as the cleaning step.

Envelope: the squared audio averaged over 1/64 s bins, to the power 1/3. Each
run is cut to the length of its audio, or of the EEG if that is shorter.
"""
import os
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat, wavfile
from scipy.signal import butter, filtfilt, lfilter, lfilter_zi

HERE = Path(__file__).resolve().parent
EEG = Path(os.environ.get("NATURAL_SPEECH", HERE.parent / "data" / "Natural Speech")) / "EEG"
AUDIO = Path(os.environ.get("SPEECH_AUDIO", HERE.parent / "data" / "ds004408" / "stimuli"))
OUT = HERE / "prepared"

# Subjects 1-10 are the ten of Di Liberto et al. (2015). The paper left out two
# of them, recorded with a 160-channel system. In the Dryad files, 4 and 9 are
# the two that were exported differently: every run is cut 0.1 s before the end
# of the audio, with the same length for both, while the others go on for 1 to
# 5 s after it. We take them to be the two the paper left out.
SUBJECTS = [1, 2, 3, 5, 6, 7, 8, 10]
RUNS = range(1, 21)
FS = 128

# electrode positions, in the order of the Dryad files (A1 to D32)
POSITIONS = np.array(list(mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"].values()))


def main(subjects):
    OUT.mkdir(exist_ok=True)
    envs = [envelope(run) for run in RUNS]
    for s in subjects:
        eeg, env, bad, change = [], [], [], []
        for run, e in zip(RUNS, envs):
            x = loadmat(EEG / f"Subject{s}" / f"Subject{s}_Run{run}.mat")["eegData"]
            n = min(len(x) // 2, len(e))
            x, b, c = preprocess(x[:2 * n].astype(float))
            eeg.append(x)
            env.append(e[:n])
            bad.append(np.isin(np.arange(x.shape[1]), b))
            change.append(c)
        np.savez(OUT / f"{s}.npz", eeg=np.vstack(eeg).astype(np.float32), env=np.concatenate(env),
                 lengths=[len(e) for e in env], bad=bad, star_change=change)
        print(f"subject {s}: {np.sum(bad) / len(bad):.1f} bad channels per run, "
              f"STAR changed {100 * np.mean(change):.1f}% of the power", flush=True)


def envelope(run):
    rate, a = wavfile.read(AUDIO / f"audio{run:02d}.wav")
    a = (a[:, 0] if a.ndim > 1 else a).astype(float)
    power = np.r_[0, np.cumsum(a ** 2)]
    step = rate / 64
    edges = np.arange(int(len(a) // step) + 1) * step
    return (np.diff(np.interp(edges, np.arange(len(power)), power)) / step) ** (1 / 3)


def preprocess(x):
    x = detrend(x, 10)
    bad = bad_channels(x)
    good = np.setdiff1d(np.arange(x.shape[1]), bad)
    y = x.copy()
    y[:, good] = star(x[:, good])
    change = ((y - x) ** 2).sum() / ((x[:, good] - x[:, good].mean(0)) ** 2).sum()
    x = interpolate(y, bad)
    x = smooth(x, FS / 50)
    b, a = butter(2, 0.1 / (FS / 2), "high")
    x = lfilter(b, a, x, axis=0, zi=lfilter_zi(b, a)[:, None] * x[0])[0]
    x = x - x.mean(1, keepdims=True)
    return dsample(x, 2), bad, change


def detrend(x, order, thresh=3, iterations=3):
    """nt_detrend: polynomial fit per channel, refitted without the samples it fits worst."""
    t = np.linspace(-1, 1, len(x))
    basis = np.stack([t ** k for k in range(order + 1)], 1)
    w = np.ones(x.shape)
    for _ in range(iterations):
        trend = np.empty(x.shape)
        for c in range(x.shape[1]):
            keep = w[:, c] > 0
            trend[:, c] = basis @ np.linalg.lstsq(basis[keep], x[keep, c], rcond=None)[0]
        d = (x - trend) * w
        w = np.minimum(w, np.abs(d) <= thresh * d.std(0, ddof=1))
    return x - trend


def bad_channels(x, proportion=0.5, thresh1=3, thresh2=3000, thresh3=1.5):
    """nt_find_bad_channels, with the thresholds of the authors' script.

    A sample is bad if its absolute value is more than thresh1 times the median
    absolute value of the run, or more than thresh2, or if it differs from its
    nt_sns projection by more than thresh3 times the median absolute value of the
    projections. A channel is bad if more than `proportion` of its samples are.
    """
    a = np.abs(x)
    ok = (a <= thresh1 * np.median(a)) & (a <= thresh2)
    p = sns(x)
    ok &= np.abs(p - x) <= thresh3 * np.median(np.abs(p))
    return np.flatnonzero((~ok).mean(0) > proportion)


def sns(x, neighbours=10):
    """nt_sns: each channel projected on the channels most correlated with it."""
    c = x.T @ x
    d = 1 / np.sqrt(np.diag(c))
    r2 = (c * d[:, None] * d) ** 2
    y = np.empty_like(x)
    for i in range(len(c)):
        near = np.argsort(-r2[:, i], kind="stable")[1:neighbours + 1]
        y[:, i] = x[:, near] @ np.linalg.pinv(c[np.ix_(near, near)]) @ c[near, i]
    return y


def interpolate(x, bad, n=3):
    """nt_interpolate_bad_channels: inverse distance weighted mean of the n nearest good channels."""
    good = np.setdiff1d(np.arange(x.shape[1]), bad)
    for c in bad:
        d = np.linalg.norm(POSITIONS[good] - POSITIONS[c], axis=1)
        near = np.argsort(d)[:n]
        w = 1 / d[near]
        x[:, c] = x[:, good[near]] @ (w / w.sum())
    return x


def star(x, thresh=1.0, width=10, iterations=3):
    """nt_star with its defaults (de Cheveigne, 2016).

    Finds the samples where some channel strays from what the other channels
    predict, and replaces the worst channel there by that prediction. With 128
    channels the default threshold flags every sample, and nt_star's own
    safeguard raises it by 10% until at least 30% of the samples pass.
    """
    mean = x.mean(0)
    scale = np.sqrt(((x - mean) ** 2).mean(0))
    x = (x - mean) / scale
    n, m = x.shape
    box = np.ones(width) / width

    def regression(cov):
        # column c: weights that predict channel c from all the others
        p = np.linalg.pinv(cov, rcond=1e-15, hermitian=True)
        return np.eye(m) - p / np.diag(p)

    b = regression(x.T @ x)
    left = iterations
    while left:
        good = np.ones(n, bool)
        dev = np.abs(x @ b - x) + np.finfo(float).eps
        for c in range(m):
            if not good.any():
                break
            d = filtfilt(box, 1, dev[:, c] / dev[good, c].mean(), padlen=3 * (width - 1))
            good &= d < thresh
        if left == iterations and good.mean() < 0.3:
            thresh *= 1.1
            good[:] = True
        else:
            left -= 1
        x = x - x[good].mean(0)
        b = regression(x[good].T @ x[good])

    a = np.abs(x)
    a = filtfilt(box, 1, a / np.sqrt((a[good] ** 2).mean(0)), axis=0, padlen=3 * (width - 1))
    rows = np.flatnonzero(~good)
    worst = a[rows].argmax(1)
    x[rows, worst] = np.einsum("ij,ji->i", x[rows], b[:, worst])
    x = x - x.mean(0)
    return x * scale + mean


def smooth(x, width):
    """nt_smooth: causal boxcar, the width can be fractional."""
    k = int(width)
    f = width - k
    m = x[:k + 1].mean(0)
    x = x - m
    c = np.cumsum(x, 0)
    y = c.copy()
    y[k:] -= c[:-k]
    if f:
        y[k:] += f * x[:-k]
    return y / width + m


def dsample(x, factor):
    """nt_dsample: mean over consecutive blocks of `factor` samples."""
    n = len(x) // factor
    return x[:n * factor].reshape(n, factor, -1).mean(1)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or SUBJECTS)
