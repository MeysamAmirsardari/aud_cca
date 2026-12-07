"""The NoiseTools functions called by the authors' scripts, translated line by line.

NoiseTools (http://audition.ens.fr/adc/NoiseTools/), version of 29 April 2023,
with one difference: the covariances that CCA is fitted on are not demeaned.
The scripts were written for the 2017 version, which did not demean them, and
Fig_E.m relies on it ("+1 to force CCA to zero out DC").

Trials are lists of 2-D arrays, time along the first axis.
"""
import numpy as np
from scipy.signal import filtfilt, lfilter

EPS = np.finfo(float).eps


def dsample(x, factor):
    """nt_dsample: mean over blocks of `factor` samples."""
    n = len(x) // factor
    return x[:n * factor].reshape(n, factor, *x.shape[1:]).mean(1)


def smooth(x, width):
    """nt_smooth: causal boxcar; a fractional width weights the last tap."""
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
    """nt_multismooth: every channel smoothed with every width, the widths of
    each channel side by side."""
    x = x.reshape(len(x), -1)
    return np.stack([smooth(x, w) for w in widths], 2).reshape(len(x), -1)


def demean(x, w=None):
    """nt_demean, with weights that are 0 or 1, per sample or per sample and channel."""
    if w is None:
        return x - x.mean(0)
    if w.ndim == 1 or w.shape[1] == 1:
        w = w.reshape(-1, 1)
    return x - (x * w).sum(0) / (w.sum(0) + EPS)


def normcol(x):
    """nt_normcol: unit mean square in every column."""
    n = (x ** 2).sum(0) / len(x)
    s = np.zeros_like(n)
    s[n != 0] = n[n != 0] ** -0.5
    return x * s


def cov(trials, w=None):
    """nt_cov over trials, without shifts."""
    if w is None:
        return sum(t.T @ t for t in trials)
    return sum((t * u).T @ (t * u) for t, u in zip(trials, w))


def pcarot(c):
    """nt_pcarot: eigenvectors of a covariance, largest eigenvalue first."""
    e, v = np.linalg.eigh(c)
    order = np.argsort(-e, kind="stable")
    return v[:, order], e[order]


def pca(trials, n):
    """nt_pca without shifts: the first n principal components of all trials
    together, and the matrix that makes them."""
    p = pcarot(cov(trials))[0][:, :n]
    return [t @ p for t in trials], p


def multishift(x, shifts):
    """nt_multishift: row t holds x(t + s) for every s, each channel's shifts side by side."""
    x = x.reshape(len(x), -1)
    n = len(x) - max(shifts)
    return np.hstack([np.stack([x[s:s + n, c] for s in shifts], 1) for c in range(x.shape[1])])


def relshift(x, y, shift):
    """nt_relshift: pair x(t + shift) with y(t)."""
    m = min(len(x), len(y))
    x, y = x[:m], y[:m]
    if shift > 0:
        return x[shift:], y[:m - shift]
    return x[:m + shift], y[-shift:]


def regw(y, x, w=None):
    """The fitted values of nt_regw (regression of y on x), for no weights or
    per-channel weights."""
    thresh = 1e-7
    if w is None:
        mn = y - demean(y)
        xx = demean(x)
        yy = demean(y)
        d, v = np.linalg.eigh(xx.T @ xx)
        # here nt_regw divides the diagonal matrix of eigenvalues by its column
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
    """nt_detrend: robust polynomial detrending. Returns the data and the weights."""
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


def star(x, thresh=1.0):
    """nt_star with its defaults: all other channels, depth 1."""
    smoothing = 10
    minprop = 0.3
    box = np.ones(smoothing) / smoothing

    def boxcar(a):
        return filtfilt(box, 1, a, axis=0, padtype="odd", padlen=3 * (smoothing - 1))

    def projection(c0, i):
        """Weights that predict channel i from the others (0 for channel i)."""
        others = np.r_[:i, i + 1:len(c0)]
        topcs, e = pcarot(c0[np.ix_(others, others)])
        topcs = topcs[:, e / e.max() > 1e-15]
        m = topcs.T @ c0[np.ix_(others, others)] @ topcs
        b = np.linalg.solve(m.T, c0[i, others] @ topcs)
        p = np.zeros(len(c0))
        p[others] = topcs @ b
        return p

    n, nchan = x.shape
    mn = x.mean(0)
    x = demean(x)
    nn = np.sqrt((x ** 2).mean(0))
    x = normcol(x)
    if np.any(np.all(x == 0, 0)) or np.any(np.isnan(x)):
        raise ValueError("flat or NaN channel")
    x = demean(x)
    c0 = cov([x])

    left = iterations = 3
    while left > 0:
        w = np.ones(n)
        for i in range(nchan):
            dx = np.abs(x @ projection(c0, i) - x[:, i]) + EPS
            if w.any():
                # with no sample left the mean is NaN, and w stays 0
                d = boxcar(dx / dx[w != 0].mean()) / thresh
                w = np.minimum(w, d < 1)
        if left == iterations and w.mean() < minprop:
            thresh = thresh * 1.1
            w = np.ones(n)
        else:
            left -= 1
        x = demean(x, w)
        c0 = cov([x], [w[:, None]])

    xx = np.abs(x)
    xx = xx / np.sqrt((xx[w != 0] ** 2).mean(0))
    xx = boxcar(xx)
    worst = xx.argmax(1)
    worst[w != 0] = -1
    ww = np.ones(x.shape)
    for i in range(nchan):
        bad = np.flatnonzero(worst == i)
        if not len(bad):
            continue
        ww[bad, i] = 0
        x[bad, i] = x[bad] @ projection(c0, i)

    x = demean(x)
    return x * nn + mn, w, ww


def sns0(c, nneighbors, skip=0, wc=None):
    """nt_sns0: each channel projected on the channels most correlated with it."""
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
    """nt_sns without weights."""
    c = cov([x])
    return x @ sns0(c, nneighbors, 0, c)


def find_bad_channels(x, proportion=0.5, thresh1=3, thresh2=None, thresh3=None):
    """nt_find_bad_channels: the channels where more than `proportion` of the
    samples exceed thresh1 times the median absolute value, or thresh2, or
    differ from their projection on 10 neighbours (nt_sns) by more than thresh3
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
    """nt_interpolate_bad_channels: a matrix that keeps the good channels, and
    one that rebuilds every channel from them, a bad channel from its n
    nearest good neighbours weighted by inverse distance."""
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
    """nt_cov_lags for one trial, not demeaned: one covariance of [x y] per shift.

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
    """nt_cca from a covariance: weights A for the first m columns, B for the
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
    """nt_cca on all trials, one fit per shift. A and B are shift x channel x
    component, R is shift x component."""
    c = sum(cov_lags(x, y, shifts) for x, y in zip(xx, yy))
    m = xx[0].shape[1]
    return stack([cca_cov(cs, m) for cs in c], min(m, yy[0].shape[1]))


def cca_crossvalidate(xx, yy, shifts):
    """nt_cca_crossvalidate: for every trial, a fit on all the other trials at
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
    nt_cca does for 3-D covariances."""
    a = np.zeros((len(fits), fits[0][0].shape[0], n))
    b = np.zeros((len(fits), fits[0][1].shape[0], n))
    r = np.zeros((len(fits), n))
    for i, (fa, fb, fr) in enumerate(fits):
        a[i, :, :fa.shape[1]] = fa
        b[i, :, :fb.shape[1]] = fb
        r[i, :len(fr)] = fr
    return a, b, r
