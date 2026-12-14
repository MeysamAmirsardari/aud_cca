"""The start that the authors' figure scripts share, from the output of preprocess.py.

Fig_A.m, Fig_B.m, Fig_E.m and Fig_F.m all begin the same way. The audio power
is averaged down to the EEG rate. The EEG is high-passed and rebuilt from its
principal components. Both are then averaged down to 64 Hz, and the envelope
is raised to the power 0.3 (Fig_E.m leaves it as it is). The models start from
the principal components; the channels, re-referenced to their mean, serve for
the scalp maps and the forward model.
"""
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter

import utils
from preprocess import SRA, SRE, SUBJECTS, load_audio, load_eeg

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = HERE / "models"

RATE = SRE // 2
EXAMPLE = next(iter(SUBJECTS))  # subject EL
SHIFTS = np.unique(np.r_[np.arange(-192, 449, 30), np.arange(-100, 101, 5), np.arange(-40, 41, 2)])
HPF = 0.1

# CCA model 3: boxcars of unique(round(2.^(0:0.25:7))) samples, 1 to 128, whose
# differences are 23 bands
SMOOTH = np.unique(np.floor(2 ** (0.25 * np.arange(29)) + 0.5)).astype(int)


def load(subject, detrend=True, power=0.3):
    """Envelope, principal components and re-referenced channels of every run,
    at 64 Hz.

    Fig_A.m and Fig_F.m detrend the EEG a second time, Fig_B.m and Fig_E.m do not.
    """
    pcs, frompcs = load_eeg(subject)
    b, a = butter(2, HPF / (SRE / 2), "high")
    xx, yy, eeg = [], [], []
    for x, y in zip(load_audio(), pcs):
        x = utils.dsample(x[:, None] ** 2, SRA // SRE)
        if detrend:
            y = utils.detrend(y, 10)[0]
        # the scripts' demean(y, round(sre/HPF)) takes the scalar as a sample index: it
        # subtracts the sample at 10 s ("minimizes onset step")
        w = np.zeros(len(y))
        w[round(SRE / HPF) - 1] = 1
        y = lfilter(b, a, utils.demean(y, w), axis=0)
        e = utils.dsample(y @ frompcs[:y.shape[1]], 2)
        xx.append(utils.dsample(x, 2) ** power)
        yy.append(utils.dsample(y, 2))
        eeg.append(e - 0.999 * e.mean(1, keepdims=True))
    return xx, yy, eeg


def bank(x):
    """CCA model 3's filter bank: every column smoothed with every boxcar, then
    differences along the whole row, so also between the last band of one
    column and the first of the next, as in Fig_E.m and Fig_F.m."""
    return np.diff(utils.multismooth(x, SMOOTH), axis=1)


def topography(yy, xx, eeg, a, b, shift):
    """Fig_A.m's scalp map: the correlation of each channel with the envelope
    component of a backward fit (a, b), with the envelope moved by `shift`.
    CCA leaves the sign of a component open; it is taken positive here, so the
    map is the correlation with the envelope itself."""
    c, sign, n = 0, 0, 0
    for x, y, e in zip(xx, yy, eeg):
        xs, ys = utils.relshift(x, y, -shift)
        _, es = utils.relshift(x, e, -shift)
        zy, zx = ys @ a, xs @ b
        sign = sign + (zy * zx).sum(0)
        c = c + utils.normcol(es).T @ utils.normcol(zx)
        n += len(zy)
    return (c * np.sign(sign) * np.sign(b))[:, 0] / n
