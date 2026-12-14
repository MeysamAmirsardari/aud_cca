"""Fig_A.m: Figure 2, the backward model for subject EL.

    python replication/fig2.py

Writes results/fig2.npz, which fig3.py reads for the channel and the shift.
"""
import numpy as np

import utils
import pipeline
import plotting
from pipeline import EXAMPLE, MODELS, RATE, RESULTS, SHIFTS, load


def main():
    xx, pcs, eeg = load(EXAMPLE)
    topcs = utils.pcarot(utils.cov(pcs))[0][:, :80]
    yy = [y @ topcs for y in pcs]
    n = [min(len(x), len(y)) for x, y in zip(xx, yy)]
    xx = [utils.demean(x[:k]) for x, k in zip(xx, n)]
    yy = [utils.demean(y[:k]) for y, k in zip(yy, n)]
    eeg = [y[:k] for y, k in zip(eeg, n)]

    _, _, train = utils.cca(yy, xx, SHIFTS)
    aa, bb, rr = utils.cca_crossvalidate(yy, xx, SHIFTS)
    test = rr.mean(2)[0]
    best = test.argmax()

    # map from the fit that leaves the first trial out
    topography = pipeline.topography(yy, xx, eeg, aa[0][best], bb[0][best], SHIFTS[best])
    channel = np.abs(topography).argmax()
    print(f"maximum correlation for optimal component: {train[:, 0].max():.4f}")
    print(f"maximum correlation for best channel: {np.abs(topography).max():.4f}")

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    np.savez(RESULTS / "fig2.npz", train=train[:, 0], test=test, topography=topography, shift=best,
             channel=channel)
    np.savez(MODELS / "fig2.npz", topcs=topcs, a=np.stack([a[best] for a in aa]),
             b=np.stack([b[best] for b in bb]), shift=SHIFTS[best])
    draw(train[:, 0], test, topography)


def draw(train, test, topography):
    fig = plotting.canvas(600, 300)
    ax = fig.add_axes([0.13, 0.11, 0.33466, 0.815])
    ax.plot(SHIFTS / RATE, train, ":r", label="train")
    ax.plot(SHIFTS / RATE, test, "r", lw=1, label="test")
    plotting.shift_axis(ax, SHIFTS)
    ax.legend(loc="upper right")
    im = plotting.scalp(fig.add_axes([0.5674, 0.2346, 0.254, 0.508]), topography, np.abs(topography).max())
    plotting.colorbar(fig, im, [0.8416, 0.2129, 0.034, 0.6098]).set_label("correlation")
    plotting.save(fig, "Figure_2")


if __name__ == "__main__":
    main()
