"""The start that the authors' figure scripts share, from the output of preprocess.py.

Fig_A.m, Fig_B.m, Fig_E.m and Fig_F.m all begin the same way. The audio power
is averaged down to the EEG rate. The EEG is high-passed and rebuilt from its
principal components. Both are then averaged down to 64 Hz. Two steps follow
the paper rather than the scripts:
- the envelope is raised to the power 1/3 (the scripts use 0.3, Fig_E.m nothing);
- the EEG is re-referenced to the mean over channels before any model sees it,
  so the PCAs of the models run on the 128 re-referenced channels.
"""
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter

import noisetools as nt
from preprocess import SRA, SRE, SUBJECTS, load_audio, load_eeg

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = HERE / "models"

RATE = SRE // 2
EXAMPLE = next(iter(SUBJECTS))  # subject EL
SHIFTS = np.unique(np.r_[np.arange(-192, 449, 30), np.arange(-100, 101, 5), np.arange(-40, 41, 2)])
HPF = 0.1

# CCA model 3: boxcars of 1 to 128 samples, unique(round(2.^(0:0.28:7))), whose
# differences are 21 bands with impulse responses of 2 to 128 samples
SMOOTH = np.unique(np.floor(2 ** (0.28 * np.arange(26)) + 0.5)).astype(int)


def load(subject, detrend=True):
    """Envelope and re-referenced EEG channels of every run, at 64 Hz.

    Fig_A.m and Fig_F.m detrend the EEG a second time, Fig_B.m and Fig_E.m do not.
    """
    yy, frompcs = load_eeg(subject)
    b, a = butter(2, HPF / (SRE / 2), "high")
    xx, eeg = [], []
    for x, y in zip(load_audio(), yy):
        x = nt.dsample(x[:, None] ** 2, SRA // SRE)
        if detrend:
            y = nt.detrend(y, 10)[0]
        # nt_demean(y, round(sre/HPF)) takes the scalar as a sample index: it
        # subtracts the sample at 10 s ("minimizes onset step")
        w = np.zeros(len(y))
        w[round(SRE / HPF) - 1] = 1
        y = lfilter(b, a, nt.demean(y, w), axis=0)
        y = nt.dsample(y @ frompcs[:y.shape[1]], 2)
        xx.append(nt.dsample(x, 2) ** (1 / 3))
        eeg.append(y - 0.999 * y.mean(1, keepdims=True))
    return xx, eeg


def bank(x):
    """CCA model 3's filter bank applied to each column: differences of boxcar
    smoothings, 21 bands per column."""
    return np.hstack([np.diff(nt.multismooth(c[:, None], SMOOTH), axis=1) for c in x.T])


def topography(yy, xx, eeg, a, b, shift):
    """Fig_A.m's scalp map: the correlation of each channel with the envelope
    component of a backward fit (a, b), with the envelope moved by `shift`.
    CCA leaves the sign of a component open; it is taken positive here, so the
    map is the correlation with the envelope itself."""
    c, sign, n = 0, 0, 0
    for x, y, e in zip(xx, yy, eeg):
        xs, ys = nt.relshift(x, y, -shift)
        _, es = nt.relshift(x, e, -shift)
        zy, zx = ys @ a, xs @ b
        sign = sign + (zy * zx).sum(0)
        c = c + nt.normcol(es).T @ nt.normcol(zx)
        n += len(zy)
    return (c * np.sign(sign) * np.sign(b))[:, 0] / n
