"""Fig_D.m: Figure 4, the four CCA models for subject EL.

    python replication/fig4.py

Draws the curves that fig5.py computed for EL.
"""
import numpy as np

import plotting
from pipeline import EXAMPLE, RESULTS, SHIFTS, SUBJECTS

TITLES = {"cca1": "CCA model 1", "cca2": "CCA model 2", "cca2plus": "CCA model 2+", "cca3": "CCA model 3"}


def main():
    r = np.load(RESULTS / f"fig5_{SUBJECTS[EXAMPLE]}.npz")
    fig = plotting.canvas(600, 300)
    for k, (model, title) in enumerate(TITLES.items()):
        ax = fig.add_axes([0.13 + k * 0.20612, 0.11, 0.15665, 0.815])
        plotting.cc_curves(ax, r[model], SHIFTS)
        plotting.shift_axis(ax, SHIFTS, ylabel=k == 0, zero=False)
        ax.set_title(title)
    plotting.save(fig, "Figure_4")


if __name__ == "__main__":
    main()
