"""Figure 7: match-versus-mismatch classification.

    python replication/fig7.py

Uses the models of fig5.py. Fig_H.m to Fig_H6.m and Fig_J.m score smoothed
squared distances on the trials the CCA was fitted on, with models of their
own. The paper describes another procedure, and that one is used here:
- correlation scores over non-overlapping segments of 1 to 64 s;
- each trial is classified with the CCA fit that leaves it out, by a linear
  discriminant trained on the segments of the other trials;
- d' is |difference of the means| / sqrt(mean of the two variances), as in nt_dprime;
- chance is the 95th percentile of the score over 1000 permutations of the labels.
Where the paper is silent, the scripts decide. The mismatched audio is the
concatenation of every trial's envelope components played backwards (flipud).
The joint discriminant uses the first 6 CCs. Panel (b) shows CCs up to 12, as
the paper says (Fig_J.m: 10), with the spectral centroid of the first trial's
envelope components, as Fig_J.m computes it.
"""
import numpy as np
from scipy.signal import welch
from scipy.signal.windows import hamming

import fig5
import noisetools as nt
import plotting
from pipeline import EXAMPLE, MODELS, RATE, RESULTS, SUBJECTS

DURATIONS = [1, 2, 4, 8, 16, 32, 64]
PERMUTATIONS = 1000


def main():
    out = {}
    scatter = []
    for subject, name in SUBJECTS.items():
        saved = np.load(MODELS / f"fig5_{name}.npz")
        data, eeg, _ = fig5.inputs(subject, ["cca3"], saved)
        if subject == EXAMPLE:
            data["forward"] = fig5.forward(data["backward"][1], eeg, int(saved["forward_channel"]))
            for model in ["backward", "forward"]:
                folds = held_out(*data[model], saved, model, 1)
                out[f"{model}_dprime"] = dprime_per_component(folds)[:, 0]
                out[f"{model}_correct"] = classify(folds, [0])[1]
        folds = held_out(*data["cca3"], saved, "cca3", 12)
        dp = dprime_per_component(folds)
        curves = np.load(RESULTS / f"fig5_{name}.npz")["cca3"]
        scatter.append(np.c_[curves[curves[:, 0].argmax(), :12], dp[-1],
                             centroid(data["cca3"][1][0] @ saved["cca3_b"][0][:, :12])])
        if subject == EXAMPLE:
            out["cca3_cc_dprime"] = dp[:, :6]
            out["cca3_first_dprime"] = dp[:, 0]
            out["cca3_first_correct"] = classify(folds, [0])[1]
            out["cca3_joint_dprime"], out["cca3_joint_correct"], out["cca3_joint_chance"] = \
                classify(folds, list(range(6)), PERMUTATIONS)
        print(name, "d' at 64 s, CC 1-12:", dp[-1].round(2), flush=True)
    out["scatter"] = np.stack(scatter)
    np.savez(RESULTS / "fig7.npz", durations=DURATIONS, **out)
    draw(out)


def held_out(yy, xx, saved, model, k):
    """For each trial, the scores of the segments of every trial under the
    fit that leaves that trial out: folds[i][d][j] is (match, mismatch) for
    trial j and duration number d, under fold i."""
    shift = saved[f"{model}_shift"]
    return [segments(yy, xx, a[:, :k], b[:, :k], shift) for a, b in zip(saved[f"{model}_a"], saved[f"{model}_b"])]


def segments(yy, xx, a, b, shift):
    """Correlation of each component pair over segments of each duration.

    The components of each trial are aligned and normalized, the trials are
    concatenated, and the mismatched envelope is the concatenation backwards,
    as in Fig_J.m. The segments do not cross the trials' boundaries."""
    eeg, env = [], []
    for y, x in zip(yy, xx):
        e, v = nt.relshift(y @ a, x @ b, shift)
        eeg.append(nt.normcol(e))
        env.append(nt.normcol(v))
    bounds = np.cumsum([0] + [len(e) for e in eeg])
    eeg, env = np.vstack(eeg), np.vstack(env)
    other = env[::-1]
    out = []
    for seconds in DURATIONS:
        n = seconds * RATE
        trials = []
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rows = slice(start, start + (stop - start) // n * n)
            trials.append((correlation(eeg[rows], env[rows], n), correlation(eeg[rows], other[rows], n)))
        out.append(trials)
    return out


def correlation(x, y, n):
    """Pearson correlation of each column over consecutive segments of n samples."""
    x = x.reshape(-1, n, x.shape[1])
    y = y.reshape(-1, n, y.shape[1])
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))


def split(folds, d, i):
    """Segments of duration number d under fold i: those of trial i, and those
    of the other trials stacked."""
    trials = folds[i][d]
    seen = [t for j, t in enumerate(trials) if j != i]
    return trials[i], tuple(np.vstack(c) for c in zip(*seen))


def dprime(x, y):
    return np.abs(x.mean(0) - y.mean(0)) / np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)


def dprime_per_component(folds):
    """d' of each component's correlation, over the segments of every trial
    under the fit that left it out."""
    out = []
    for d in range(len(DURATIONS)):
        held = [split(folds, d, i)[0] for i in range(len(folds))]
        out.append(dprime(*(np.vstack(c) for c in zip(*held))))
    return np.array(out)


def lda(match, other):
    """Fisher's linear discriminant and the threshold halfway between the classes."""
    s = np.atleast_2d(np.cov(match.T) + np.cov(other.T)) / 2
    w = np.linalg.solve(s, match.mean(0) - other.mean(0))
    return w, (match.mean(0) + other.mean(0)) / 2 @ w


def classify(folds, components, permutations=0):
    """Per duration: d' of the discriminant on the held-out segments, % correct,
    and with permutations the 95th percentile of % correct when the labels of
    the training and test segments are shuffled."""
    rng = np.random.default_rng(0)
    dp, correct, chance = [], [], []
    for d in range(len(DURATIONS)):
        tests, trains = zip(*[split(folds, d, i) for i in range(len(folds))])
        tests = [(m[:, components], o[:, components]) for m, o in tests]
        trains = [(m[:, components], o[:, components]) for m, o in trains]
        match, other = [], []
        for (tm, to), (sm, so) in zip(tests, trains):
            w, c = lda(sm, so)
            match.append(tm @ w - c)
            other.append(to @ w - c)
        match, other = np.concatenate(match), np.concatenate(other)
        dp.append(dprime(match, other))
        correct.append(100 * ((match > 0).sum() + (other <= 0).sum()) / (len(match) + len(other)))

        scores = []
        for _ in range(permutations):
            hits = total = 0
            for (tm, to), (sm, so) in zip(tests, trains):
                seen, test = np.vstack([sm, so]), np.vstack([tm, to])
                label = rng.permutation(len(seen)) < len(sm)
                w, c = lda(seen[label], seen[~label])
                label = rng.permutation(len(test)) < len(tm)
                hits += ((test @ w - c > 0) == label).sum()
                total += len(test)
            scores.append(100 * hits / total)
        chance.append(np.percentile(scores, 95) if scores else np.nan)
    return np.array(dp), np.array(correct), np.array(chance)


def centroid(x):
    """Spectral centroid of each column, from the power spectrum that
    nt_spect_plot2(x, 1024, [], [], sr) computes (pwelch)."""
    f, s = welch(x, RATE, window=hamming(1024), nperseg=1024, noverlap=512, nfft=1024, detrend=False, axis=0)
    return (s * f[:, None]).mean(0) / s.mean(0)


def draw(r):
    fig = plotting.canvas(800, 301)
    dot = dict(marker="o", ms=6, mew=0)
    colors = plotting.COLORS

    ax = fig.add_axes([0.0408, 0.1268, 0.1888, 0.8122])
    for c in range(6):
        ax.semilogx(DURATIONS, r["cca3_cc_dprime"][:, c], color="r" if c == 0 else colors[(c - 1) % 7],
                    lw=2 if c == 0 else 0.5, label=f"CC{c + 1}", **dot)
    duration_axis(ax, upto(4, r["cca3_cc_dprime"]), "d-prime", "(a)")
    ax.legend(loc="upper left")

    ax = fig.add_axes([0.2891, 0.3387, 0.1894, 0.5987])
    corr, dp, centroids = (r["scatter"][:, :, k].ravel() for k in range(3))
    dots = ax.scatter(corr, dp, s=60, c=np.log2(centroids), cmap="jet", edgecolors="k", linewidths=0.5)
    # the paper's limits, widened only where points would fall outside
    x1 = max(0.4, np.ceil(corr.max() * 10) / 10)
    y1 = max(3, np.ceil(dp.max()))
    ax.set_xticks(np.arange(0, x1 + 0.01, 0.1))
    ax.set_yticks(range(int(y1) + 1))
    ax.set(xlim=(min(0, np.floor(corr.min() * 20) / 20), x1), ylim=(0, y1), xlabel="correlation",
           ylabel="d-prime", title="(b)")
    low, high = np.log2(centroids.min()), np.log2(centroids.max())
    ticks = [t for t in range(-3, 5) if low <= t <= high]
    bar = fig.colorbar(dots, cax=fig.add_axes([0.2891, 0.114, 0.1894, 0.0433]), orientation="horizontal",
                       ticks=ticks)
    bar.ax.set_xticklabels([f"{2.0 ** t:g}" for t in ticks])
    bar.ax.invert_xaxis()
    bar.set_label("spectrum centroid (Hz)")

    lines = [("cca3_joint", "b", 2, "CCA, joint"), ("cca3_first", colors[0], 0.5, "CCA, best CC"),
             ("backward", colors[1], 0.5, "backward"), ("forward", colors[2], 0.5, "forward")]
    top = upto(4, [r[f"{m}_dprime"] for m, *_ in lines])
    for box, key, ticks, ylabel, title in [([0.5396, 0.1268, 0.1891, 0.8122], "dprime", top, "d-prime", "(c)"),
                                           ([0.8072, 0.1268, 0.1813, 0.8122], "correct", range(50, 101, 10),
                                            "% correct", "(d)")]:
        ax = fig.add_axes(box)
        for model, color, width, label in lines:
            ax.semilogx(DURATIONS, r[f"{model}_{key}"], color=color, lw=width, label=label, **dot)
        if key == "correct":
            ax.semilogx(DURATIONS, r["cca3_joint_chance"], "--k")
        else:
            ax.legend(loc="upper left")
        duration_axis(ax, ticks, ylabel, title)
    plotting.save(fig, "Figure_7")


def upto(top, values):
    """Integer ticks from 0 to `top`, or further if the values go higher."""
    return range(int(max(top, np.ceil(np.max(values)))) + 1)


def duration_axis(ax, ticks, ylabel, title):
    ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
    ax.set_yticks(ticks)
    ax.set(xlim=(1, 64), ylim=(ticks[0], ticks[-1]), xlabel="duration (s)", ylabel=ylabel, title=title)
    ax.minorticks_off()


if __name__ == "__main__":
    main()
