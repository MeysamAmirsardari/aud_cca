"""PP_TheOldManAndTheSea.m: preprocessing of the audio and of each subject's EEG.

    python replication/preprocess.py          # the eight subjects of the paper
    python replication/preprocess.py 4 9      # or others

Audio (the wav files of the OpenNeuro release, ds004408): first channel,
3-sample boxcar, spline resampling to 16384 Hz.

EEG (the time-locked 128 Hz files of the Dryad release): cut to the length of
the audio, 20 ms boxcar, robust detrending with a 10th order polynomial, bad
channels set aside, STAR on the others, bad channels interpolated from their
three nearest neighbours, then a PCA over all 20 runs that keeps 120
components. The authors' script reads 512 Hz recordings and averages blocks of
4 samples; the Dryad files are already at 128 Hz. Where the script removes
outliers with nt_outliers, the paper says STAR was used, and we use STAR.

The neighbours come from FieldTrip's biosemi128.lay (template/layout), which
is not included here: set BIOSEMI_LAYOUT to its path, or put it in data/.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat, wavfile

import noisetools as nt

HERE = Path(__file__).resolve().parent
EEG = Path(os.environ.get("NATURAL_SPEECH", HERE.parent / "data" / "Natural Speech")) / "EEG"
AUDIO = Path(os.environ.get("SPEECH_AUDIO", HERE.parent / "data" / "ds004408" / "stimuli"))
LAYOUT = Path(os.environ.get("BIOSEMI_LAYOUT", HERE.parent / "data" / "biosemi128.lay"))
OUT = HERE / "prepared"

# Dryad numbers of the eight subjects in the paper, and the names the paper
# uses for them (see the README for how they were matched)
SUBJECTS = {5: "EL", 1: "AC", 2: "BQ", 3: "ChW", 6: "JOS", 7: "MC", 8: "NM", 10: "TT"}
RUNS = range(1, 21)
SRA = 16384
SRE = 128


def main(subjects):
    OUT.mkdir(exist_ok=True)
    path = OUT / "audio.npz"
    if not path.exists():
        audio = [read_audio(run) for run in RUNS]
        np.savez(path, *audio)
    audio = load_audio()
    coordinates = layout()
    for s in subjects:
        yy = []
        for run, x in zip(RUNS, audio):
            y = loadmat(EEG / f"Subject{s}" / f"Subject{s}_Run{run}.mat")["eegData"].astype(float)
            y = y[:min(len(y), int(len(x) * SRE / SRA + 0.5))]  # MATLAB's round
            y, bad = preprocess(y, coordinates)
            yy.append(y)
            print(f"subject {s}, run {run}: {len(y)} samples, bad channels {(bad + 1).tolist()}", flush=True)
        topcs = nt.pcarot(nt.cov(yy))[0]
        np.savez(OUT / f"{s}.npz", *[y @ topcs[:, :120] for y in yy], frompcs=np.linalg.pinv(topcs))


def read_audio(run):
    sr, x = wavfile.read(AUDIO / f"audio{run:02d}.wav")
    x = x[:, 0] / 32768 if x.ndim > 1 else x / 32768
    x = nt.smooth(x[:, None], np.ceil(sr / SRA))[:, 0]
    t = np.arange(len(x)) * (sr / SRA)
    t = t[t <= len(x) - 1]
    return CubicSpline(np.arange(len(x)), x)(t)


def preprocess(y, coordinates):
    y = nt.smooth(y, SRE / 50)
    y, _ = nt.detrend(y, 10)
    bad = nt.find_bad_channels(y, 0.5, 3, 3000, 1.5)
    to_good, from_good = nt.interpolate_bad_channels(bad, coordinates)
    return nt.star(y @ to_good)[0] @ from_good, bad


def layout():
    """Positions of the 128 channels in biosemi128.lay; nt_proximity drops
    the last two rows (COMNT and SCALE)."""
    rows = [line.split() for line in LAYOUT.read_text().splitlines() if line.strip()]
    return np.array([[float(r[1]), float(r[2])] for r in rows[:-2]])


def load_audio():
    d = np.load(OUT / "audio.npz")
    return [d[f"arr_{i}"] for i in range(len(d.files))]


def load_eeg(subject):
    d = np.load(OUT / f"{subject}.npz")
    return [d[f"arr_{i}"] for i in range(len(d.files) - 1)], d["frompcs"]


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or list(SUBJECTS))
