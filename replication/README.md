# Figures 2–7 of de Cheveigné et al. (2018)

A replication of Figures 2 to 7 of

> A. de Cheveigné, D. D. E. Wong, G. M. Di Liberto, J. Hjortkjær, M. Slaney and E. Lalor.
> Decoding the auditory brain with canonical component analysis. *NeuroImage* 172 (2018) 206–216.

The models are fitted and scored with `cca_models` as it is on main.

    python replication/replicate.py        # all eight subjects
    python replication/replicate.py EL     # one subject
    python replication/figures.py          # redraw from saved results

Each subject needs about 7 GB of memory. Subjects can run in separate shells,
after which `figures.py` redraws the figures that pool them.

## Inputs

Not in the repository:

    PREPARED_DATA    folder with one .mat per subject: 20 trials of 80 EEG PCs,
                     the compressed envelope and the 128 referenced sensors,
                     at 64 Hz; the SHA-256 sums stored with them are checked
    BIOSEMI_LAYOUT   biosemi128.lay from FieldTrip, for the scalp maps

## Outputs

`replication/results/` holds `<subject>.npz` (every held-out score by shift,
trial and component, and what the figures need), `<subject>_models.pkl` (each
model refitted on all trials at its best shift) and `Figure_2` to
`Figure_7` as PNG and PDF.

## Settings

- Model sizes: 80 PCs (backward); 80 lags (forward); 40 PCs and 40 lags
  (CCA 1); 60 PCs with 10 lags reduced to 40 PCs, with 40 lags (CCA 2), or to
  80 PCs with 80 lags (CCA 2+); 60 PCs through the filter bank reduced to 139
  PCs, with the filter bank on the envelope (CCA 3).
- Filter bank: differences of boxcar smoothers 1 to 128 samples wide, spaced
  by quarter octaves, 23 bands (`WIDTHS` in `replicate.py`).
- Shifts: -192:30:448, -100:5:100 and -40:2:40 samples.
- Forward model: the sensor that correlates best with the envelope at the
  backward model's best shift.
- Figure 6: CCA 3 refitted on all trials at its best shift.
- Figure 7: a linear discriminant on segment correlations, one trial left
  out; the mismatched audio is the next trial's, and 1000 label permutations
  give the chance level.

Only fitting and scoring use the package. Lags, filter-bank features and PCAs
are computed in `replicate.py`, trial by trial, so that they never cross trial
boundaries; `pre_pca` on main does not accept a list of trials.
