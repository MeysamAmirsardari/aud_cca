"""Fig_B.m: Figure 3, the forward model for subject EL.

    python replication/fig3.py

Like Fig_B.m, it takes the channel and the shift from Figure 2 (run fig2.py
first), does not detrend the EEG a second time, and does not demean the
envelope. The filter is the one fitted without the first trial. Its sign is
arbitrary in CCA; it is drawn with a positive weight on the EEG channel.
"""
import numpy as np
from scipy.signal import freqz

import noisetools as nt
import plotting
from pipeline import EXAMPLE, MODELS, RATE, RESULTS, SHIFTS, load

LAGS = np.arange(80)


def main():
    fig2 = np.load(RESULTS / "fig2.npz")
    channel, best = int(fig2["channel"]), int(fig2["shift"])
    xx, eeg = load(EXAMPLE, detrend=False)
    n = [min(len(x), len(y)) for x, y in zip(xx, eeg)]
    xx = [nt.multishift(x[:k], LAGS) for x, k in zip(xx, n)]
    yy = [y[:len(x), [channel]] for x, y in zip(xx, eeg)]

    aa, bb, rr = nt.cca_crossvalidate(yy, xx, SHIFTS)
    test = rr.mean(2)[0]
    fir = bb[0][best][:, 0] * np.sign(aa[0][best][0, 0])
    print(f"peak correlation: {test.max():.4f} at {SHIFTS[test.argmax()] / RATE:+.3f} s")

    np.savez(RESULTS / "fig3.npz", test=test, fir=fir)
    np.savez(MODELS / "fig3.npz", channel=channel, a=np.stack([a[best] for a in aa]),
             b=np.stack([b[best] for b in bb]), shift=SHIFTS[best])
    draw(test, fir)


def draw(test, fir):
    fig = plotting.canvas(600, 300)
    ax = fig.add_axes([0.13, 0.11, 0.33466, 0.815])
    ax.plot(SHIFTS / RATE, test, "r", lw=1)
    plotting.shift_axis(ax, SHIFTS)

    lag = LAGS / RATE
    ax = fig.add_axes([0.57034, 0.58384, 0.33466, 0.34116])
    ax.plot(lag, fir, ".-b", ms=20 / 3)
    ax.plot([0, lag[-1]], [0, 0], "k", lw=0.1)
    ax.set(xlim=(0, lag[-1]), xticks=[0, 0.5, 1], yticks=[], xlabel="s")

    ax = fig.add_axes([0.57034, 0.11, 0.33466, 0.34116])
    f, h = freqz(fir, 1, 512, fs=RATE)
    ax.plot(f, np.abs(h) / np.abs(h).max())
    ax.set(xlim=(0, f[-1]), ylim=(0, 1.1), yticks=[0, 1], xlabel="Hz")
    plotting.save(fig, "Figure_3")


if __name__ == "__main__":
    main()
