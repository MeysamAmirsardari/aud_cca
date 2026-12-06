"""Fit and score the models of de Cheveigne et al. (2018) for Figures 2 to 7.

    python replication/replicate.py        # the subjects of preprocess.SUBJECTS
    python replication/replicate.py 3 5    # some of them

For each subject, each model is fitted 20 times, every time without one of the
20 trials, at each of 93 shifts from -3 to 7 s, and scored on the trial left
out. All that is learned from data (the PCAs, the weights, the channel of the
forward model, the shift used for classification and the classifier) comes
from the training trials of the fold. The fits on all trials are only used to
draw Figures 2, 3 and 6, and are saved to models/ as the trained models.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cca_models import CCA, BackwardRegressionModel, ForwardRegressionModel
from preprocess import OUT as PREPARED, SUBJECTS

OUT = HERE / "results"
TRAINED = HERE / "models"
RATE = 64
MODELS = ["backward", "forward", "cca1", "cca2", "cca2plus", "cca3"]
# delay of the envelope relative to the EEG, in samples
SHIFTS = np.unique(np.r_[-192:449:30, -100:101:5, -40:41:2])
# CCA 3 filter bank: differences of causal boxcars of neighbouring lengths. The
# authors' scripts round 2 ** (0:0.25:7) to get the lengths, which gives 23
# bands; a step of 0.28 gives the 21 of the paper, with impulse responses from
# 2 to 128 samples.
WIDTHS = np.unique(np.round(2 ** np.linspace(0, 7, 26))).astype(int)
DURATIONS = [1, 2, 4, 8, 16, 32, 64]
PERMUTATIONS = 1000
RCOND = 1e-12


def run(subject):
    eeg, env = load(subject)
    out = {"shifts": SHIFTS}
    trained = {}
    for name in MODELS:
        test, train, tokens = crossvalidate(name, eeg, env)
        out[name] = test
        out[name + "_train"] = train
        shift = SHIFTS[test.mean(1)[:, 0].argmax()]
        model, maps = fit_all(name, eeg, env, shift)
        trained.update(weights(name, model, maps, shift))
        if tokens:
            out.update(classification(name, tokens))
        if name == "backward":
            out["topography"] = topography(eeg, [e[:, None] for e in env], shift)[:, 0]
        if name == "forward":
            out["fir"] = model.coef_[:, model.channel_]
            out["channel"] = model.channel_
        if name == "cca3":
            audio = [bank(e)[127:] @ model.y_weights_ for e in env]
            out["maps"] = topography([t[127:] for t in eeg], audio, shift)
            out["filters"] = bank(np.eye(128, 1)) @ model.y_weights_
            f, p = welch(np.vstack(audio), RATE, nperseg=1024, axis=0)
            out["centroid"] = f @ p / p.sum(0)
        print(f"subject {subject}, {name}: {test.mean(1)[:, 0].max():.3f} at {shift / RATE:+.2f} s", flush=True)
    np.savez(OUT / f"{subject}.npz", **out)
    np.savez(TRAINED / f"{subject}.npz", **trained)


def load(subject):
    d = np.load(PREPARED / f"{subject}.npz")
    cut = np.cumsum(d["lengths"])[:-1]
    eeg = [x - x.mean(0) for x in np.split(d["eeg"].astype(float), cut)]
    env = [e - e.mean() for e in np.split(d["env"], cut)]
    return eeg, env


def pca(trials, n):
    c = sum(t.T @ t for t in trials)
    return np.linalg.eigh(c)[1][:, ::-1][:, :n]


def lags(x, n):
    """x(t), x(t-1), ... x(t-n+1) side by side, where all of them exist."""
    x = x.reshape(len(x), -1)
    return np.hstack([x[n - 1 - k:len(x) - k] for k in range(n)])


def boxcar(x, n):
    """Causal moving average over n samples."""
    c = np.cumsum(np.r_[np.zeros((n,) + x.shape[1:]), x], 0)
    return (c[n:] - c[:-n]) / n


def bank(x):
    x = x.reshape(len(x), -1)
    y = np.stack([boxcar(x, w) for w in WIDTHS], 2)
    return np.diff(y, axis=2).reshape(len(x), -1)


def features(name, eeg, env, train):
    """The EEG and envelope sides of a model for all trials, with every PCA
    fitted on the trials in `train`. Both sides are cut to the samples where
    all lags or filter outputs are defined."""
    def train_pca(trials, n):
        return pca([trials[i] for i in train], n)

    if name == "backward":
        p = train_pca(eeg, 80)
        return [t @ p for t in eeg], [e[:, None] for e in env], [p]
    if name == "forward":
        return [t[79:] for t in eeg], [lags(e, 80) for e in env], []
    if name == "cca1":
        p = train_pca(eeg, 40)
        return [(t @ p)[39:] for t in eeg], [lags(e, 40) for e in env], [p]

    p = train_pca(eeg, 60)
    if name == "cca3":
        n = 139
        expand = lambda t: bank(t @ p)[127:]
        audio = [bank(e)[127:] for e in env]
    else:
        n = 40 if name == "cca2" else 80
        expand = lambda t: lags(t @ p, 10)[n - 10:]
        audio = [lags(e, n) for e in env]
    q = pca((expand(eeg[i]) for i in train), n)
    return [expand(t) @ q for t in eeg], audio, [p, q]


def at(shift, x, y):
    """Pair x(t + shift) with y(t) in every trial, and remove each trial's mean."""
    xs, ys = [], []
    for a, b in zip(x, y):
        a, b = (a[shift:], b[:len(b) - shift]) if shift >= 0 else (a[:shift], b[-shift:])
        xs.append(a - a.mean(0))
        ys.append(b - b.mean(0))
    return xs, ys


def fit(name, x, y):
    """Fit on lists of trials. Returns the model and its correlations on those trials."""
    if name.startswith("cca"):
        model = CCA(rcond=RCOND)
        model.fit(x, y)
        return model, model.canonical_correlations_
    if name == "backward":
        model = BackwardRegressionModel(rcond=RCOND)
        model.fit(x, y)
        return model, model.score(x, y)
    # all channels are predicted at once, and the one predicted best is kept
    model = ForwardRegressionModel(rcond=RCOND)
    model.fit(x, y)
    r = model.score(x, y)
    model.channel_ = r.argmax()
    return model, r[[model.channel_]]


def score(name, model, x, y):
    r = model.score(x, y)
    return r[[model.channel_]] if name == "forward" else r


def crossvalidate(name, eeg, env):
    """Scores on the trial left out and on the training trials, as arrays of
    shift x trial x component. For the models of Figure 7, also the segment
    correlations each fold gives the classifier."""
    n = len(eeg)
    test, train, tokens = [], [], []
    for i in range(n):
        rest = [k for k in range(n) if k != i]
        x, y, _ = features(name, eeg, env, rest)
        r, t = [], []
        for s in SHIFTS:
            xs, ys = at(s, x, y)
            model, seen = fit(name, [xs[k] for k in rest], [ys[k] for k in rest])
            r.append(score(name, model, xs[i], ys[i]))
            t.append(seen)
        test.append(r)
        train.append(t)
        if name in ("backward", "forward", "cca3"):
            # the shift is the one that fits the training trials best
            shift = SHIFTS[np.argmax([c[0] for c in t])]
            tokens.append(segment_scores(name, x, y, i, rest, shift))
    return np.array(test).transpose(1, 0, 2), np.array(train).transpose(1, 0, 2), tokens


def waves(name, model, x, y):
    """The EEG-side and audio-side signals that a model correlates."""
    if name == "backward":
        return (x - model.x_mean_) @ model.coef_, y
    if name == "forward":
        c = [model.channel_]
        return x[:, c], (y - model.x_mean_) @ model.coef_[:, c]
    return (x - model.x_mean_) @ model.x_weights_, (y - model.y_mean_) @ model.y_weights_


def segment_scores(name, x, y, i, rest, shift):
    """Correlations over segments of each duration, between the EEG side and
    the audio side of the same trial (match) or of another trial (mismatch),
    from the model of fold i. Trial i is paired with the next trial's audio,
    and the training trials with each other's, so the audio of trial i is never
    seen in training."""
    xs, ys = at(shift, x, y)
    model, _ = fit(name, [xs[k] for k in rest], [ys[k] for k in rest])
    e, a = zip(*[waves(name, model, p, q) for p, q in zip(xs, ys)])
    k = 12 if name == "cca3" else 1
    e = [t[:, :k] for t in e]
    a = [t[:, :k] for t in a]
    out = []
    for d in DURATIONS:
        held = segments(e[i], a[i], a[(i + 1) % len(e)], d)
        seen = [segments(e[j], a[j], a[m], d) for j, m in zip(rest, rest[1:] + rest[:1])]
        out.append((held, tuple(np.vstack(s) for s in zip(*seen))))
    return out


def segments(e, a, m, seconds):
    n = seconds * RATE
    k = min(len(e), len(m)) // n

    def unit(t):
        t = t[:k * n].reshape(k, n, t.shape[1])
        t = t - t.mean(1, keepdims=True)
        return t / np.sqrt((t ** 2).sum(1, keepdims=True))

    e, a, m = unit(e), unit(a), unit(m)
    return (e * a).sum(1), (e * m).sum(1)


def lda(match, other):
    """Fisher's discriminant, scaled to unit spread within the training classes."""
    s = np.atleast_2d(np.cov(match.T) + np.cov(other.T)) / 2
    w = np.linalg.solve(s, match.mean(0) - other.mean(0))
    w = w / np.sqrt(w @ s @ w)
    return w, (match.mean(0) + other.mean(0)) / 2 @ w


def dprime(match, other):
    return (match.mean(0) - other.mean(0)) / np.sqrt((match.var(0, ddof=1) + other.var(0, ddof=1)) / 2)


def classify(tokens, components, permutations=0):
    """d' of the held-out discriminant and % correct per duration, from an LDA
    trained in each fold on the training trials and tested on the trial left
    out. With permutations, also the 95th percentile of % correct when the
    match and mismatch labels are shuffled."""
    rng = np.random.default_rng(0)
    dp, correct, chance = [], [], []
    for j in range(len(DURATIONS)):
        folds = [((hm[:, components], ho[:, components]), (sm[:, components], so[:, components]))
                 for (hm, ho), (sm, so) in (t[j] for t in tokens)]
        match, other = [], []
        for (hm, ho), (sm, so) in folds:
            w, c = lda(sm, so)
            match.append(hm @ w - c)
            other.append(ho @ w - c)
        match, other = np.concatenate(match), np.concatenate(other)
        dp.append(dprime(match, other))
        correct.append(100 * ((match > 0).sum() + (other <= 0).sum()) / (len(match) + len(other)))

        pooled = [(np.vstack(seen), len(seen[0]), np.vstack(held), len(held[0])) for held, seen in folds]
        shuffled = []
        for _ in range(permutations):
            hits = total = 0
            for seen, n_seen, held, n_held in pooled:
                label = rng.permutation(len(seen)) < n_seen
                w, c = lda(seen[label], seen[~label])
                label = rng.permutation(len(held)) < n_held
                hits += ((held @ w - c > 0) == label).sum()
                total += len(held)
            shuffled.append(100 * hits / total)
        chance.append(np.percentile(shuffled, 95) if shuffled else np.nan)
    return np.array(dp), np.array(correct), np.array(chance)


def classification(name, tokens):
    """d' of each held-out correlation, and the scores of the classifiers of Figure 7."""
    held = [[t[j][0] for t in tokens] for j in range(len(DURATIONS))]
    dp = np.array([dprime(*(np.vstack(h) for h in zip(*d))) for d in held])
    correct = classify(tokens, [0])[1]
    if name != "cca3":
        return {f"{name}_dprime": dp[:, 0], f"{name}_correct": correct}
    joint = classify(tokens, list(range(6)), PERMUTATIONS)
    return {"cca3_cc_dprime": dp, "cca3_first_dprime": dp[:, 0], "cca3_first_correct": correct,
            "cca3_joint_dprime": joint[0], "cca3_joint_correct": joint[1], "cca3_joint_chance": joint[2]}


def fit_all(name, eeg, env, shift):
    """The model fitted on all trials at the best shift, for the figures."""
    x, y, maps = features(name, eeg, env, range(len(eeg)))
    model, _ = fit(name, *at(shift, x, y))
    return model, maps


def weights(name, model, maps, shift):
    out = {f"{name}_shift": shift}
    for k, p in enumerate(maps):
        out[f"{name}_pca{k + 1}"] = p
    fitted = ("x_weights_", "y_weights_") if name.startswith("cca") else ("coef_",)
    for a in fitted + ("x_mean_", "y_mean_"):
        out[f"{name}_{a.rstrip('_')}"] = getattr(model, a)
    if name == "forward":
        out["forward_channel"] = model.channel_
    return out


def topography(x, y, shift):
    """Correlation of each EEG channel with each signal in y, over all trials."""
    xs, ys = at(shift, x, y)
    unit = lambda t: t / np.sqrt((t ** 2).mean(0))
    return sum(unit(a).T @ unit(b) for a, b in zip(xs, ys)) / sum(len(a) for a in xs)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    TRAINED.mkdir(exist_ok=True)
    for s in [int(s) for s in sys.argv[1:]] or SUBJECTS:
        run(s)
