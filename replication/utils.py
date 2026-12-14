"""Signal processing and CCA utilities used by the figure scripts.

The covariances that CCA is fitted on are not demeaned, as in the code the
paper's figures were made with.

Trials are lists of 2-D arrays, time along the first axis.
"""
import numpy as np
from scipy.signal import lfilter

EPS = np.finfo(float).eps


def dsample(x, factor):
    """Mean over blocks of `factor` samples."""
    n = len(x) // factor
    return x[:n * factor].reshape(n, factor, *x.shape[1:]).mean(1)


def smooth(x, width):
    """Causal boxcar; a fractional width weights the last tap."""
    k = int(np.floor(width))
    frac = width - k
    if k >= len(x):
        return np.repeat(x.mean(0, keepdims=True), len(x), 0)
    m = x[:k + 1].mean(0)
    x = x - m
    if frac == 0:
        c = np.cumsum(x, 0)
        c[k:] = c[k:] - c[:-k]
        y = c / width
    else:
        y = lfilter(np.r_[np.ones(k), frac] / width, 1, x, axis=0)
    return y + m


def multismooth(x, widths):
    """Every channel smoothed with every width, the widths of
    each channel side by side."""
    x = x.reshape(len(x), -1)
    return np.stack([smooth(x, w) for w in widths], 2).reshape(len(x), -1)


def demean(x, w=None):
    """Remove the mean, with weights that are 0 or 1, per sample or per sample and channel."""
    if w is None:
        return x - x.mean(0)
    if w.ndim == 1 or w.shape[1] == 1:
        w = w.reshape(-1, 1)
    return x - (x * w).sum(0) / (w.sum(0) + EPS)


def normcol(x):
    """Unit mean square in every column."""
    n = (x ** 2).sum(0) / len(x)
    s = np.zeros_like(n)
    s[n != 0] = n[n != 0] ** -0.5
    return x * s


def cov(trials, w=None):
    """Covariance summed over trials."""
    if w is None:
        return sum(t.T @ t for t in trials)
    return sum((t * u).T @ (t * u) for t, u in zip(trials, w))


def pcarot(c):
    """Eigenvectors of a covariance, largest eigenvalue first, each with its
    largest element positive. The sign matters to CCA model 3, whose filter
    bank takes differences between neighbouring components."""
    e, v = np.linalg.eigh(c)
    order = np.argsort(-e, kind="stable")
    e, v = e[order], v[:, order]
    return v * np.sign(v[np.abs(v).argmax(0), range(v.shape[1])]), e


def pca(trials, n):
    """The first n principal components of all trials
    together, and the matrix that makes them."""
    p = pcarot(cov(trials))[0][:, :n]
    return [t @ p for t in trials], p


def multishift(x, shifts):
    """Row t holds x(t + s) for every s, each channel's shifts side by side."""
    x = x.reshape(len(x), -1)
    n = len(x) - max(shifts)
    return np.hstack([np.stack([x[s:s + n, c] for s in shifts], 1) for c in range(x.shape[1])])


def relshift(x, y, shift):
    """Pair x(t + shift) with y(t)."""
    m = min(len(x), len(y))
    x, y = x[:m], y[:m]
    if shift > 0:
        return x[shift:], y[:m - shift]
    return x[:m + shift], y[-shift:]


def regw(y, x, w=None):
    """The fitted values of the regression of y on x, for no weights or
    per-channel weights."""
    thresh = 1e-7
    if w is None:
        mn = y - demean(y)
        xx = demean(x)
        yy = demean(y)
        d, v = np.linalg.eigh(xx.T @ xx)
        # the eigenvalues are divided the diagonal matrix of eigenvalues by its column
        # maxima, a least squares solution that keeps d * max(d, 0) / sum(max(d, 0)^2)
        top = np.maximum(d, 0)
        v = v[:, d * top / (top ** 2).sum() > thresh]
        xxx = xx @ v
        b = np.linalg.solve(xxx.T @ xxx, xxx.T @ yy)
        return demean(x) @ v @ b + mn
    mn = y - demean(y, w)
    z = np.zeros(y.shape)
    for c in range(y.shape[1]):
        yy = demean(y[:, [c]], w[:, c]) * w[:, [c]]
        x = demean(x, w[:, c])
        xx = x * w[:, [c]]
        d, v = np.linalg.eigh(xx.T @ xx)
        v = v[:, d / d.max() > thresh]
        xxx = xx @ v
        b = np.linalg.solve(xxx.T @ xxx, xxx.T @ yy)
        z[:, c] = (x @ (v @ b))[:, 0] + mn[:, c]
    return z


def detrend(x, order, thresh=3, iterations=3):
    """Robust polynomial detrending. Returns the data and the weights."""
    lin = np.linspace(-1, 1, len(x))
    basis = np.stack([lin ** k for k in range(1, order + 1)], 1)
    w = None
    for _ in range(iterations):
        trend = regw(x, basis, w)
        d = x - trend
        if w is not None:
            d = d * w
        ww = np.ones(x.shape)
        ww[np.abs(d) > thresh * d.std(0, ddof=1)] = 0
        w = ww if w is None else np.minimum(w, ww)
    return x - trend, w


def outliers(x, w, thresh=2, iterations=4):
    """Outlier samples found and replaced by projection of each channel on the
    channels most similar to it. Returns the weights (0 for an outlier) and the
    cleaned data."""
    x0 = x
    nchan = x.shape[1]
    nclosest = min(10, nchan - 1)
    for _ in range(iterations):
        patterns, back = np.unique(w, axis=0, return_inverse=True)
        back = back.ravel()
        mean = (x0 * w).sum(0) / (w.sum(0) + EPS)
        x = x0 - mean
        amp = np.sqrt((x ** 2 * w).sum(0) / w.sum(0))
        x = x * np.where(amp == 0, 0, 1 / np.where(amp == 0, 1, amp))
        xw = x * w
        sims = np.abs((xw.T @ xw) / (w.T @ w)) + 10 * np.eye(nchan)
        y = x.copy()
        for c in range(nchan):
            sim = np.tile(sims[c], (len(patterns), 1))
            sim[patterns == 0] = 0
            closest = np.argsort(-np.abs(sim), axis=1, kind="stable") + 1
            closest[np.take_along_axis(sim, closest - 1, 1) == 0] = 0
            first = closest[:, 0] == c + 1
            closest[first, :-1] = closest[first, 1:]
            closest = closest[:, :-1]
            groups, inverse = np.unique(closest[:, :nclosest], axis=0, return_inverse=True)
            group = inverse.ravel()[back]
            counts = np.bincount(group, minlength=len(groups))
            valid = np.ones(len(x), bool)
            valid[counts[group] <= 4] = False
            for g in np.nonzero(counts > 4)[0]:
                others = groups[g][groups[g] != 0] - 1
                rows = np.nonzero(group == g)[0]
                both = w[:, np.r_[c, others]].all(1)
                xxx = x[both][:, np.r_[c, others]]
                if not len(xxx):
                    continue
                mn = xxx.mean(0)
                xxx = xxx - mn
                ccc = xxx.T @ xxx
                topcs, e = pcarot(ccc[1:, 1:])
                topcs = topcs[:, e / e.max() > 1e-15]
                b = ccc[0, 1:] @ topcs @ np.linalg.inv(topcs.T @ ccc[1:, 1:] @ topcs)
                y[rows, c] = (x[np.ix_(rows, others)] - mn[1:]) @ (topcs @ b) + mn[0]
            y[:, c] = fill_gaps(y[:, c], valid, 100)
        y = y * amp + mean
        v = min(x0[w != 0].std(ddof=1), y[w != 0].std(ddof=1))
        w = (np.abs(y - x0) / v < thresh).astype(float)
    return w, y


def fill_gaps(y, w, longest):
    """Samples where w is False filled in by linear interpolation between the
    valid samples around them, for gaps of up to `longest` samples."""
    y = y.copy()
    w = w.copy()
    if w.all():
        return y
    lone = 1 + np.nonzero(~w[1:-1] & w[:-2] & w[2:])[0]
    y[lone] = (y[lone - 1] + y[lone + 1]) / 2
    w[lone] = True
    start = np.nonzero(w[:-2] & ~w[1:-1])[0]
    stop = np.nonzero(~w[:-1] & w[1:])[0]
    if not len(start) or not len(stop):
        return y
    if stop[0] < start[0]:
        stop = stop[1:]
    start = start[:len(stop)]
    for size in range(2, longest + 1):
        i = start[stop - start == size]
        for k in range(1, size + 1):
            y[i + k] = (y[i] * (size - k + 1) + y[i + size + 1] * k) / (size + 1)
    return y


def sns0(c, nneighbors, skip=0, wc=None):
    """Each channel projected on the channels most correlated with it."""
    if wc is None:
        wc = c
    n = len(c)
    nneighbors = min(nneighbors, n - skip - 1)
    r = np.zeros(c.shape)
    d = np.sqrt(1 / (np.diag(c) + EPS))
    c = c * d[:, None] * d
    for i in range(n):
        idx = np.argsort(-c[:, i] ** 2, kind="stable")[skip + 1:skip + 1 + nneighbors]
        topcs, e = pcarot(wc[np.ix_(idx, idx)])
        with np.errstate(divide="ignore", invalid="ignore"):
            topcs = topcs / np.sqrt(e)
        topcs[~np.isfinite(topcs)] = 0
        r[idx, i] = wc[i, idx] @ topcs @ topcs.T
    return r


def sns(x, nneighbors):
    """Sensor noise suppression, without weights."""
    c = cov([x])
    return x @ sns0(c, nneighbors, 0, c)


def find_bad_channels(x, proportion=0.5, thresh1=3, thresh2=None, thresh3=None):
    """The channels where more than `proportion` of the
    samples exceed thresh1 times the median absolute value, or thresh2, or
    differ from their projection on 10 neighbours (sns) by more than thresh3
    times the median absolute value of that projection."""
    w = np.ones(x.shape)
    if thresh1 is not None:
        w[np.abs(x) > thresh1 * np.median(np.abs(x))] = 0
    if thresh2 is not None:
        w[np.abs(x) > thresh2] = 0
    if thresh3 is not None:
        xx = sns(x, 10)
        md = np.median(np.abs(xx))
        w[np.abs(xx - x) > thresh3 * md] = 0
    return np.flatnonzero((1 - w).mean(0) > proportion)


def interpolate_bad_channels(bad, coordinates, n=3):
    """A matrix that keeps the good channels, and one that rebuilds every
    channel from them, a bad channel from its n nearest good neighbours
    weighted by inverse distance."""
    nchans = len(coordinates)
    good = np.setdiff1d(np.arange(nchans), bad)
    from_good = np.eye(nchans)
    for i in bad:
        d = np.sqrt(((coordinates - coordinates[i]) ** 2).sum(1))
        closest = np.argsort(d, kind="stable")[1:]
        others = closest[~np.isin(closest, bad)][:n]
        w = 1 / (d[others] + EPS)
        from_good[others, i] = w / w.sum()
    return np.eye(nchans)[:, good], from_good[good]


def cov_lags(x, y, shifts):
    """One covariance, not demeaned, of [x y] per shift.

    The x and y blocks are the full-trial products minus the rows each shift
    drops, which is the same sum in a different order."""
    m = min(len(x), len(y))
    x, y = x[:m], y[:m]
    xx, yy = x.T @ x, y.T @ y
    out = np.empty((len(shifts), x.shape[1] + y.shape[1], x.shape[1] + y.shape[1]))
    k = x.shape[1]
    for i, s in enumerate(shifts):
        a, b = relshift(x, y, s)
        if s > 0:
            cx = xx - x[:s].T @ x[:s]
            cy = yy - y[m - s:].T @ y[m - s:]
        elif s < 0:
            cx = xx - x[m + s:].T @ x[m + s:]
            cy = yy - y[:-s].T @ y[:-s]
        else:
            cx, cy = xx, yy
        cxy = a.T @ b
        out[i, :k, :k] = cx
        out[i, k:, k:] = cy
        out[i, :k, k:] = cxy
        out[i, k:, :k] = cxy.T
    return out


def cca_cov(c, m, thresh=1e-12):
    """CCA from a covariance: weights A for the first m columns, B for the
    others, and the canonical correlations R."""
    def whitener(cc):
        e, v = np.linalg.eigh(cc)
        order = np.argsort(-e, kind="stable")
        e, v = e[order], v[:, order]
        keep = e / e.max() > thresh
        e = e[keep] ** (1 - 1e-12)
        return v[:, keep] / np.sqrt(e)

    a1 = whitener(c[:m, :m])
    a2 = whitener(c[m:, m:])
    aa = np.zeros((c.shape[0], a1.shape[1] + a2.shape[1]))
    aa[:m, :a1.shape[1]] = a1
    aa[m:, a1.shape[1]:] = a2
    e, v = np.linalg.eigh(aa.T @ c @ aa)
    order = np.argsort(-e, kind="stable")
    e, v = e[order], v[:, order]
    n = min(a1.shape[1], a2.shape[1])
    a = a1 @ v[:a1.shape[1], :n] * np.sqrt(2)
    b = a2 @ v[a1.shape[1]:, :n] * np.sqrt(2)
    return a, b, e[:n] - 1


def cca(xx, yy, shifts):
    """CCA on all trials, one fit per shift. A and B are shift x channel x
    component, R is shift x component."""
    c = sum(cov_lags(x, y, shifts) for x, y in zip(xx, yy))
    m = xx[0].shape[1]
    return stack([cca_cov(cs, m) for cs in c], min(m, yy[0].shape[1]))


def cca_crossvalidate(xx, yy, shifts):
    """For every trial, a fit on all the other trials at
    every shift, scored on that trial. A and B are lists over trials of
    shift x channel x component arrays, R is component x shift x trial."""
    c = [cov_lags(x, y, shifts) for x, y in zip(xx, yy)]
    total = sum(c)
    m = xx[0].shape[1]
    n = min(m, yy[0].shape[1])
    aa, bb = [], []
    for ci in c:
        a, b, _ = stack([cca_cov(cs, m) for cs in total - ci], n)
        aa.append(a)
        bb.append(b)
    rr = np.stack([score(xx, yy, aa, bb, k, s) for k, s in enumerate(shifts)], 1)
    return aa, bb, rr


def score(xx, yy, aa, bb, k, shift):
    """Correlation of every component pair on every trial, with that trial's
    weights for shift number k."""
    out = []
    for x, y, a, b in zip(xx, yy, aa, bb):
        x, y = relshift(x, y, shift)
        x = normcol(demean(x @ a[k]))
        y = normcol(demean(y @ b[k]))
        out.append((x * y).sum(0) / len(x))
    return np.stack(out, 1)


def stack(fits, n):
    """Fits that may keep fewer than n components, padded with zeros like
    for 3-D covariances."""
    a = np.zeros((len(fits), fits[0][0].shape[0], n))
    b = np.zeros((len(fits), fits[0][1].shape[0], n))
    r = np.zeros((len(fits), n))
    for i, (fa, fb, fr) in enumerate(fits):
        a[i, :, :fa.shape[1]] = fa
        b[i, :, :fb.shape[1]] = fb
        r[i, :len(fr)] = fr
    return a, b, r
