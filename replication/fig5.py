"""Fig_F.m: Figure 5, the six models for the eight subjects.

    python replication/fig5.py          # every subject, then the figure
    python replication/fig5.py 5 1      # some subjects (Dryad numbers), no figure

Every model is fitted with nt_cca_crossvalidate at every shift, and its score
is the peak over shifts of the mean correlation over the left-out trials.
The models are those of the paper where it differs from the script:
- CCA 2: 60 PCs x 10 lags, PCA to 40 (the script lags 80 PCs);
- CCA 2+: 60 PCs x 10 lags, PCA to 80 (the script: 80 PCs x 20 lags);
- CCA 3: 21 bands on each of 60 PCs, PCA of the 1260 to 139 (the script: 23
  bands on 80 PCs, with differences across PCs, PCA to 160).

For each subject, results/fig5_<name>.npz holds the curves, and
models/fig5_<name>.npz the PCA matrices and the weights of every fold at each
model's best shift, which fig7.py uses.
"""
import sys

import numpy as np

import noisetools as nt
import plotting
from pipeline import MODELS, RATE, RESULTS, SHIFTS, SUBJECTS, bank, load, topography

NAMES = ["backward", "forward", "cca1", "cca2", "cca2plus", "cca3"]
LAGS = np.arange(80)


def main(subjects):
    for s in subjects:
        run(s)
    if subjects == list(SUBJECTS):
        draw()


def run(subject):
    name = SUBJECTS[subject]
    data, eeg, models = inputs(subject)
    results = {}
    for model in NAMES:
        if model == "forward":
            # the channel that the backward fit leaving out the first trial
            # finds best correlated with the envelope
            yy, xx = data["backward"]
            a, b = models["backward_a"][0], models["backward_b"][0]
            c = topography(yy, xx, eeg, a, b, models["backward_shift"])
            models["forward_channel"] = np.abs(c).argmax()
            data["forward"] = forward(xx, eeg, models["forward_channel"])
        aa, bb, rr = nt.cca_crossvalidate(*data[model], SHIFTS)
        curves = rr.mean(2).T
        best = curves[:, 0].argmax()
        results[model] = curves
        models[f"{model}_shift"] = SHIFTS[best]
        models[f"{model}_a"] = np.stack([a[best] for a in aa])
        models[f"{model}_b"] = np.stack([b[best] for b in bb])
        print(f"{name} {model}: {curves[best, 0]:.4f} at {SHIFTS[best] / RATE:+.3f} s", flush=True)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    np.savez(RESULTS / f"fig5_{name}.npz", shifts=SHIFTS, **results)
    np.savez_compressed(MODELS / f"fig5_{name}.npz", **models)


def inputs(subject, names=NAMES, saved=None):
    """EEG side and audio side of the models in `names` (the forward model
    comes later, from the backward fit), the EEG channels for the backward
    model's scalp map, and the PCA matrices. With `saved`, the content of a
    models/fig5_<name>.npz, the PCAs are the saved ones."""
    pcas = {}

    def pca(trials, n, key):
        if saved is None:
            trials, pcas[key] = nt.pca(trials, n)
            return trials
        pcas[key] = saved[key]
        return [t @ saved[key] for t in trials]

    xx0, eeg = load(subject)
    yy0 = pca(eeg, 80, "topcs")
    data = {"backward": trim(pca(yy0, 80, "backward_pca"), xx0)}
    eeg = [nt.demean(e[:len(x)]) for e, x in zip(eeg, data["backward"][1])]
    if "cca1" in names:
        data["cca1"] = trim(pca(yy0, 40, "cca1_pca"), [nt.multishift(x, range(40)) for x in xx0])

    y60 = pca(yy0, 60, "pcs60")
    if "cca2" in names or "cca2plus" in names:
        lagged = [nt.multishift(y, range(10)) for y in y60]
        # as many envelope lags as EEG components: 40 and 80
        for model, keep in [("cca2", 40), ("cca2plus", 80)]:
            if model in names:
                data[model] = trim(pca(lagged, keep, f"{model}_pca"), [nt.multishift(x, range(keep)) for x in xx0])
        del lagged
    if "cca3" in names:
        data["cca3"] = trim(pca([bank(y) for y in y60], 139, "cca3_pca"),
                            pca([bank(x) for x in xx0], 139, "cca3_envelope_pca"))
    return data, eeg, pcas


def forward(xx, eeg, channel):
    """The channel, predicted from 80 lags of the envelope."""
    xx = [nt.multishift(x, LAGS) for x in xx]
    return trim([e[:len(x), [channel]] for x, e in zip(xx, eeg)], xx)


def trim(yy, xx):
    """Each trial's EEG side and audio side cut to the same length and demeaned."""
    n = [min(len(x), len(y)) for x, y in zip(xx, yy)]
    return [nt.demean(y[:k]) for y, k in zip(yy, n)], [nt.demean(x[:k]) for x, k in zip(xx, n)]


def draw():
    """Peak correlation of each model for each subject, EL first."""
    peaks = []
    for name in SUBJECTS.values():
        r = np.load(RESULTS / f"fig5_{name}.npz")
        peaks.append([r[m][:, 0].max() for m in NAMES])
    fig = plotting.canvas(600, 450)
    ax = fig.add_axes([0.13, 0.11, 0.775, 0.815])
    x = np.arange(1, 7)
    for i, p in enumerate(peaks):
        color, width = ("b", 2) if i == 0 else (plotting.COLORS[(i - 1) % 7], 0.5)
        ax.plot(x, p, "o-", color=color, lw=width, ms=10, mfc="none", label=f"s{i + 1}")
    top = max(0.4, np.ceil(np.max(peaks) * 10) / 10)
    ax.set_xticks(x, ["backward", "forward", "CCA 1", "CCA 2", "CCA 2+", "CCA 3"])
    ax.set_yticks(np.arange(0, top + 0.01, 0.1))
    ax.set(xlim=(0.5, 6.5), ylim=(0, top), xlabel="model", ylabel="correlation")
    ax.legend(loc="upper left")
    plotting.save(fig, "Figure_5")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or list(SUBJECTS))
