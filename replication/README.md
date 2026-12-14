# Replication of de Cheveigné et al. (2018)

Figures 2 to 7 of

> A. de Cheveigné, D. D. E. Wong, G. M. Di Liberto, J. Hjortkjær, M. Slaney and E. Lalor.
> Decoding the auditory brain with canonical component analysis. *NeuroImage* 172 (2018) 206–216.
> https://doi.org/10.1016/j.neuroimage.2018.01.033

The code follows the authors' MATLAB scripts step by step. Where the text of the paper
describes something different from what the scripts do, we kept the scripts, since they
are what made the published figures (see "Scripts and paper" below). The one exception is
Figure 7, where we use the classification procedure that the paper describes.

| script | figure | here |
| --- | --- | --- |
| `PP_TheOldManAndTheSea.m` | preprocessing | `preprocess.py` |
| `Fig_A.m` | 2, backward model | `fig2.py` |
| `Fig_B.m` | 3, forward model | `fig3.py` |
| `Fig_D.m` | 4, CCA models 1 to 3 | `fig4.py` |
| `Fig_F.m` | 5, all models and subjects | `fig5.py` |
| `Fig_E.m` | 6, filters and maps of CCA model 3 | `fig6.py` |
| `Fig_H*.m`, `Fig_J.m` | 7, classification | `fig7.py` |

`pipeline.py` is the start the figure scripts share, `utils.py` holds the signal
processing and CCA utilities, and `plotting.py` the figure style.

## Data

- EEG: the Natural Speech folder of the Dryad release
  (https://datadryad.org/dataset/doi:10.5061/dryad.070jc), 20 runs per subject at 128 Hz.
- Audio: `stimuli/audio01.wav` to `audio20.wav` of OpenNeuro ds004408.
- Electrode layout: `template/layout/biosemi128.lay` from FieldTrip, used to find the
  neighbours of bad channels. Not included here.

```bash
export NATURAL_SPEECH="/path/to/Natural Speech"
export SPEECH_AUDIO=/path/to/ds004408/stimuli
export BIOSEMI_LAYOUT=/path/to/biosemi128.lay
```

Without these, the scripts look in `data/` at the top of the repository.

The Dryad files carry subject numbers, not names. We matched the eight names of the paper
to Dryad subjects 1, 2, 3, 5, 6, 7, 8 and 10 (AC, BQ, ChW, EL, JOS, MC, NM, TT), leaving out
4 and 9, which were exported differently. The authors have not confirmed this.

## Running

```bash
python replication/preprocess.py
python replication/fig2.py
python replication/fig3.py
python replication/fig5.py
python replication/fig4.py
python replication/fig6.py
python replication/fig7.py
python -m unittest replication/test_utils.py
```

`fig3.py` needs `fig2.py`, and `fig4.py` and `fig7.py` need `fig5.py`. `preprocess.py`
and `fig5.py` also take Dryad subject numbers, so subjects can run in parallel. Each
`fig5.py` process needs up to about 7 GB of memory for CCA model 3.

Outputs go to `prepared/` (preprocessed EEG, not in the repository), `results/` (the
numbers behind each figure, not in the repository), `models/` (the fitted models) and
`figures/`. `published/` holds values read off the published Figures 5 and 6, which the
comparison below and the dashed curves of Figure 6 use.

## Scripts and paper

Where the two disagree, we followed the scripts:

- The envelope is raised to the power 0.3 (the paper says 1/3; `Fig_E.m` uses no power).
- Outlier samples are removed with `nt_outliers`, after bad channels are set aside, as in
  the preprocessing script. The paper mentions STAR.
- The models are fitted on principal components of the EEG. Only the channels used for the
  scalp maps and the forward model are re-referenced.
- CCA model 2+ lags 80 components by 20 samples (paper: 60 by 10), and CCA model 3 uses 23
  bands on 80 components with a PCA to 160 (paper: 21 bands on 60 components, PCA to 139).
  With the paper's sizes, the scores move away from the published Figure 5.
- Figure 6 uses the model of `Fig_E.m` (40 components, 23 bands, PCA to 160). Fitting the
  published curves with candidate filter banks shows that they were made with this
  23-band bank, not the 21-band one the text describes. The curves are drawn as
  `sqrt(|H|)`, as in `Fig_E.m`.

Two things we changed in the scripts:

- `Fig_E.m` picks the shift with `max(R(:,1))`, which with current NoiseTools compares
  components rather than shifts. We use the shift where the first CC is best, which is
  what the comment on that line says.
- `nt_proximity` drops the last channel from its distance table, so the bad-channel
  interpolation fails when channel 128 is a neighbour. We keep the full table.

Figure 7 follows the paper: correlations over non-overlapping segments of 1 to 64 s, a
linear discriminant trained on the other trials, and chance from 1000 label permutations.
The scripts `Fig_H*.m` score smoothed distances on the training trials instead.

The PCAs that start each model are fitted on all trials, as in the scripts. The test trial
is otherwise left out of every fit.

## Results

Figure 5 against the values read off the published figure (48 points, 8 subjects by 6
models): RMSE 0.014, r 0.983, mean difference +0.003. Mean correlation per model:

| | backward | forward | CCA 1 | CCA 2 | CCA 2+ | CCA 3 |
| --- | --- | --- | --- | --- | --- | --- |
| paper | 0.087 | 0.097 | 0.122 | 0.155 | 0.178 | 0.230 |
| here | 0.084 | 0.105 | 0.121 | 0.158 | 0.178 | 0.240 |

In Figure 6 the transfer functions of CCs 1 to 4 and 12 match the published ones (dashed),
peaks included. CCs 5 to 11 have similar shapes, partly in a different order.

Each step was also run with the authors' MATLAB scripts on the same data. Preprocessing
and Figures 2, 3, 5 and 6 agree with them to about 1e-11 (Figure 6 to 1e-6), with the same
best shifts and channels. Eigenvector signs are fixed (largest element
positive) on both sides, since CCA model 3 differences neighbouring components and
otherwise depends on the arbitrary signs the eigensolver returns.
