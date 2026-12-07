# Replication of de Cheveigne et al. (2018)

This folder reproduces Figures 2 to 7 of

A. de Cheveigne, D. D. E. Wong, G. M. Di Liberto, J. Hjortkjaer, M. Slaney and E. Lalor.
Decoding the auditory brain with canonical component analysis. NeuroImage 172 (2018) 206-216.
https://doi.org/10.1016/j.neuroimage.2018.01.033

The code is a line-by-line translation of the authors' MATLAB scripts: the preprocessing
script `PP_TheOldManAndTheSea.m`, the figure scripts `Fig_A.m`, `Fig_B.m`, `Fig_D.m`,
`Fig_E.m` and `Fig_F.m`, and the NoiseTools functions they call (`noisetools.py`). Where a
script and the paper disagree, the paper wins, and where the paper contradicts itself, the
script decides; every such case is listed below.
Each step was also run in MATLAB on the same data, and the two agree to rounding error (see
"Agreement with MATLAB").

| script | paper | here |
| --- | --- | --- |
| `PP_TheOldManAndTheSea.m` | preprocessing | `preprocess.py` |
| `Fig_A.m` | Figure 2, backward model | `fig2.py` |
| `Fig_B.m` | Figure 3, forward model | `fig3.py` |
| `Fig_D.m` | Figure 4, CCA models 1 to 3 | `fig4.py` |
| `Fig_F.m` | Figure 5, all models and subjects | `fig5.py` |
| `Fig_E.m` | Figure 6, filters and maps of CCA model 3 | `fig6.py` |
| `Fig_H.m` to `Fig_H6.m`, `Fig_J.m` | Figure 7, classification | `fig7.py` |

`pipeline.py` holds the start that the figure scripts share, and `plotting.py` the figure
style of the MATLAB figures.

## Data

- EEG: the Natural Speech folder of the Dryad release,
  https://datadryad.org/dataset/doi:10.5061/dryad.070jc, subjects 1 to 10, 20 runs each,
  128 Hz, cut at the start of the audio.
- Audio: `stimuli/audio01.wav` to `audio20.wav` of OpenNeuro ds004408,
  https://openneuro.org/datasets/ds004408, the 20 segments of the Dryad runs.
- Electrode layout: `template/layout/biosemi128.lay` of FieldTrip
  (https://github.com/fieldtrip/fieldtrip), which the preprocessing script uses to find the
  neighbours of bad channels. It is not included here.

Three environment variables point to them; without them the scripts look in `data/` at the
top of the repository.

    export NATURAL_SPEECH="/path/to/Natural Speech"
    export SPEECH_AUDIO=/path/to/ds004408/stimuli
    export BIOSEMI_LAYOUT=/path/to/fieldtrip/template/layout/biosemi128.lay

These are not exactly the data of the paper:

- The script reads 32 excerpts per subject (trials 1 to 29 and 36 to 38); the Dryad release
  has 20 runs. Cross-validation leaves out one of 20.
- The script reads 512 Hz recordings, cuts them at the audio onset given by the triggers and
  averages blocks of 4 samples. The Dryad files are already at 128 Hz and start at the audio
  onset; we cut them to the length of the audio. OpenNeuro ds004408 also has the EEG at
  512 Hz, but we could not match its subjects to the Dryad subjects reliably (the recording
  we first took for EL matches none of them), so it is not used.
- The Dryad files number the subjects 1 to 10 and give no names. Subjects 4 and 9 were
  exported differently from the others (each run stops 0.1 s before the end of the audio),
  and we take them to be the two that the paper left out. The names of the script, in
  alphabetical order, then fall on the other eight: AC 1, BQ 2, ChW 3, EL 5, JOS 6, MC 7,
  NM 8, TT 10. The authors have not confirmed this. EL, the example subject of the paper,
  also has the highest scores here.

## Running

    python replication/preprocess.py
    python replication/fig2.py
    python replication/fig3.py
    python replication/fig5.py
    python replication/fig4.py
    python replication/fig6.py
    python replication/fig7.py
    python -m unittest replication/test_noisetools.py

`fig3.py` needs the output of `fig2.py`, and `fig4.py` and `fig7.py` that of `fig5.py`.
`preprocess.py` and `fig5.py` also take Dryad subject numbers, so subjects can run side by
side. The first call of `preprocess.py` prepares the audio too, so it runs alone:

    python replication/preprocess.py 5
    for s in 1 2 3 6 7 8 10; do python replication/preprocess.py $s & done; wait
    for s in 5 1 2 3 6 7 8 10; do OMP_NUM_THREADS=2 python replication/fig5.py $s & done; wait
    python -c "import sys; sys.path.insert(0, 'replication'); import fig5; fig5.draw()"

With the subjects side by side on a 15-core laptop, the preprocessing takes about 3 minutes
and `fig5.py` about 4; `fig7.py` takes about 4 minutes and the other scripts a minute or two
each.

Besides numpy, scipy and matplotlib, the scripts need mne for the scalp maps.

Outputs:

- `prepared/`: 120 principal components of each run and the matrix back to the 128
  channels, as the preprocessing script saves them. Not in the repository.
- `results/`: the curves, maps and scores behind each figure. Not in the repository.
- `models/`: the fitted models, in the repository. `fig2.npz` and `fig3.npz` (the backward
  and forward models of Figures 2 and 3: the weights of all 20 folds at the best shift),
  `fig5_<name>.npz` (for each subject and model, the PCA matrices, the best shift, and the
  weights of all 20 folds at that shift) and `fig6.npz` (CCA model 3 fitted on all trials).
- `figures/`: the six figures.

## Where the scripts and the paper differ

- Envelope. The scripts take the power 0.3 of the envelope (`Fig_E.m` none); the paper
  says 1/3. We use 1/3.
- Order of the preprocessing. The paper lists downsampling to 64 Hz, detrending, STAR and
  the 20 ms boxcar, but the boxcar is there to suppress 50 Hz and its harmonics, which a
  64 Hz rate cannot hold, so the list is not the order the steps ran in. We keep the order
  of the scripts: boxcar at 128 Hz, detrending, bad channels and STAR in the preprocessing,
  then high-pass, reference and 64 Hz at the start of each figure script.
- Outliers. The preprocessing script finds bad channels with `nt_find_bad_channels`,
  removes them, interpolates outlier samples of the other channels with `nt_outliers`, and
  rebuilds each bad channel from its three nearest good neighbours, weighted by inverse
  distance. The paper says that outliers were removed with STAR, and does not mention bad
  channels. We use STAR (`nt_star`, default settings) where the script calls
  `nt_outliers`, and keep the bad-channel step with the script's thresholds. The script
  calls the interpolation `nt_interp_bad_channels`; NoiseTools has it as
  `nt_interpolate_bad_channels`.
- Reference. The scripts subtract the mean over channels (times 0.999) only from the
  channels used for the topographies and the forward model; the models are fitted on
  principal components of the unreferenced EEG. The paper re-references the EEG before any
  analysis. We subtract 0.999 times the mean from every run first, so every PCA works on the
  128 re-referenced channels.
- Forward model. The Methods say that it predicts the combination of channels found by the
  backward model; the Results and the caption of Figure 3 say that it predicts the best EEG
  channel. Where the paper contradicts itself the scripts decide, and `Fig_F.m` predicts
  one channel: the one most correlated with the envelope in the backward model's
  topography.
- CCA model 2. Script: 80 PCs with 10 lags, then a PCA to 40. Paper: 60 PCs with 10 lags,
  then 40. The envelope has 40 lags in both.
- CCA model 2+. Script: 80 PCs with 20 lags, then a PCA to 80. Paper: 60 PCs with 10 lags,
  then 80. The envelope has 80 lags in both.
- CCA model 3. Script: 80 PCs, boxcars of `unique(round(2.^(0:0.25:7)))` samples, differences
  taken along the whole row of the filter bank (so also between the last band of a PC and the
  first band of the next), then a PCA to 160 on both sides. Paper: 60 PCs, 21 bands per PC
  (impulse responses of 2 to 128 samples), a PCA of the 1260 to 139, and the 21 bands of the
  envelope. The 21 bands come from the same formula with a step of 0.28. As in `Fig_F.m`,
  the bands of the envelope also go through `nt_pca`, which keeps all 21.
- Figure 6, model. `Fig_E.m` has its own version of CCA model 3: 40 PCs, the 23 bands of
  `Fig_F.m`, and a PCA to 160 of the EEG side only. We use the paper's CCA model 3, as in
  Figure 5.
- Figure 6, filters. `Fig_E.m` plots the square root of the normalized amplitude of each
  filter, and so does the published figure: the floors of its curves are the square roots of
  those of the amplitude. The caption and the text call the curves the amplitude. Where the
  paper contradicts itself the scripts decide, so we plot the square root too.
- Figure 6, shift. `Fig_E.m` picks the shift with `max(R(:,1))`. With the NoiseTools of 2023,
  where `R` has a row per component, this compares the components at the first shift. The
  comment on that line ("best correlation for first CC") and the paper mean the shift where
  the first CC correlates best, and that is the shift we use.
- Figure 6, maps. The Results compute them from the filtered envelope, the caption from the
  EEG component. `Fig_E.m` correlates each channel with the filtered envelope, and so do we.
- Figure 7. `Fig_H.m` to `Fig_H6.m` and `Fig_J.m` apply the CCA fit that leaves out the
  first trial to every trial, smooth the squared distance between the normalized components
  over windows that overlap, and compute d' and the error of a nearest-mean classifier
  (`nt_dprime`) on those same data. Their models are not those of Figure 5 either: `Fig_H.m`
  has its own CCA model 3 (40 PCs, 23 bands, a PCA to 120), `Fig_H3.m` relates 40 PCs to the
  envelope, and `Fig_H4.m` predicts the first PC of the EEG from 160 lags of the envelope.
  The paper describes another procedure, which we follow with the models of Figure 5:
  correlations over segments of 1 to 64 s that do not overlap, a linear discriminant trained
  on the segments of the other trials and tested on the segments of the trial left out, with
  the CCA fit that leaves that trial out, and chance given by the 95th percentile over 1000
  permutations of the labels. Panel (b) shows CCs up to 12, as the paper says (`Fig_J.m`:
  10). Where the paper says nothing, the scripts decide: the mismatched audio is the envelope
  side of all trials played backwards (`flipud`), the joint discriminant uses the first 6
  CCs, and the spectral centroid is computed as in `Fig_J.m`.

## Details kept from the scripts

- Lags. `nt_multishift` adds future samples (t to t + 79), and `nt_relshift` pairs x(t +
  shift) with y(t). A model with lags of the envelope therefore needs a positive shift as
  long as its lags to look back in time: the forward model, with 80 lags, needs at least 79
  samples (1.23 s), and its curve in Figure 3 peaks at +1.25 s.
- `Fig_A.m` and `Fig_F.m` detrend the EEG a second time (10th order polynomial); `Fig_B.m`
  and `Fig_E.m` do not.
- The high-pass filter (Butterworth, order 2, 0.1 Hz) runs after
  `nt_demean(y, round(sre/HPF))`, which takes the scalar as a sample index and subtracts the
  sample at 10 s.
- The topographies (Figure 2, and the channel of the forward model) come from the fit that
  leaves out the first trial. The forward model predicts the channel with the largest
  correlation in that topography.
- Figure 3 takes the channel and the shift from Figure 2, does not detrend a second time,
  does not demean the envelope, and draws the filter fitted without the first trial.
- Figure 6 is one fit on all trials (`nt_cca`), on the shifts
  `unique([-100:5:100, -40:2:40])`, with 1 added to the bands of the envelope "to force CCA
  to zero out DC".
- NoiseTools of 29 April 2023, except that the covariances CCA is fitted on are not demeaned:
  the scripts were written for the version of 2017, which did not demean them, and `Fig_E.m`
  relies on that.
- `nt_proximity` of 2023 keeps the distances to the first 127 channels only, so the
  interpolation of bad channels stops with an error when channel 128 is among the nearest
  good neighbours (subject ChW, run 2). We use the whole table of distances, as the help of
  `nt_proximity` describes it.
- CCA leaves the sign of each component open. The map of Figure 2 is drawn as the
  correlation with the envelope, the filter of Figure 3 with a positive weight on the EEG
  channel, and each map of Figure 6 with its largest value positive.

## Where the test trial is seen

Cross-validation (`nt_cca_crossvalidate`) fits every fold without its trial, and
`test_noisetools.py` checks that. Other steps of the scripts look at all trials, and we keep
them, since they are part of the method that produced the published figures:

- the PCA of the preprocessing (120 components) and the PCAs that start each model are
  fitted on all trials, the trial left out included;
- the channel of the forward model is chosen with the backward model's best shift, which
  is picked on the scores of the trials left out;
- the score of a model in Figures 4 and 5 is the peak, over shifts, of its mean correlation
  on the trials left out;
- in Figure 7, the audio played backwards comes from all trials, so a training segment can be
  paired with audio of the trial left out.

## Agreement with MATLAB

Every step was also run in MATLAB R2025b on the same files: the authors' scripts, changed
only where this README says the paper decides, with the NoiseTools of 29 April 2023 and the
two changes above (covariances of CCA not demeaned, the whole table of distances in
`nt_proximity`). A few gaps had to be filled. `nt_resample_interp`, which the preprocessing
script calls and NoiseTools no longer has, was rebuilt from its documentation (spline
interpolation with `interp1`), and the layout file was read directly rather than with
FieldTrip's `ft_prepare_layout`. For R2025b, `nt_whoss`, which prints memory use, does
nothing, and `nt_star` does not smooth its distances when they are NaN, which older versions
of `filtfilt` let through. The largest differences, relative to the largest value of each
quantity:

| step | compared on | difference |
| --- | --- | --- |
| audio at 16384 Hz | 20 runs | 2e-16 |
| bad channels | 160 runs | none |
| interpolation of the bad channels | 160 runs | none |
| preprocessed EEG, rebuilt from the 120 PCs | 8 subjects | 1.6e-11 |
| Figure 2: train and test curves, map | EL | 1.6e-13 |
| Figure 3: curve, filter | EL | 2.2e-12 |
| Figures 4 and 5: curves of every CC of the six models | 8 subjects | 1.1e-10 |
| Figure 6: correlations, filter amplitudes, maps | EL | 8e-9 |

The choices made on the way are the same too: the best shift of every model and subject,
the channel of every forward model and the shift of Figure 6. Figure 7 follows the paper
rather than the scripts, so it has no MATLAB counterpart; it starts from the fold weights of
Figure 5.

## Results

Figure 5, the peak correlation of each model, here and (in brackets) read off the published
figure:

| subject | backward | forward | CCA 1 | CCA 2 | CCA 2+ | CCA 3 |
| --- | --- | --- | --- | --- | --- | --- |
| EL | 0.134 (0.141) | 0.150 (0.152) | 0.165 (0.182) | 0.240 (0.250) | 0.282 (0.308) | 0.386 (0.367) |
| AC | 0.078 (0.059) | 0.064 (0.047) | 0.084 (0.106) | 0.089 (0.103) | 0.118 (0.113) | 0.215 (0.167) |
| BQ | 0.064 (0.073) | 0.076 (0.066) | 0.095 (0.095) | 0.130 (0.136) | 0.131 (0.160) | 0.236 (0.193) |
| ChW | 0.091 (0.074) | 0.095 (0.078) | 0.098 (0.083) | 0.114 (0.108) | 0.120 (0.104) | 0.195 (0.159) |
| JOS | 0.105 (0.116) | 0.108 (0.112) | 0.141 (0.143) | 0.170 (0.171) | 0.176 (0.180) | 0.271 (0.267) |
| MC | 0.049 (0.046) | 0.048 (0.053) | 0.055 (0.050) | 0.079 (0.100) | 0.087 (0.113) | 0.156 (0.132) |
| NM | 0.125 (0.094) | 0.110 (0.092) | 0.162 (0.145) | 0.198 (0.173) | 0.230 (0.204) | 0.315 (0.218) |
| TT | 0.106 (0.095) | 0.184 (0.179) | 0.169 (0.172) | 0.196 (0.198) | 0.261 (0.243) | 0.349 (0.337) |
| mean | 0.094 (0.087) | 0.104 (0.097) | 0.121 (0.122) | 0.152 (0.155) | 0.176 (0.178) | 0.265 (0.230) |

For each model, the scores here and in the paper put the subjects in nearly the same order
(Spearman correlation 0.88 to 0.98). From the backward model to CCA models 1, 2, 2+ and 3,
each model scores above the one before it for every subject here, and for 7 or 8 of the 8 in
the paper. The means differ from the paper's by less than 0.01, except for CCA model 3
(0.265 against 0.230).

For EL, the paper gives about 0.09 for single channels (here 0.105), about 0.13 for the
backward model (0.134) and nearly 0.4 for the first CC of CCA model 3 (0.386). The paper also
reports Wilcoxon rank-sum tests between models; the scripts do not compute them and the
paper does not say what the samples were, so they are not reproduced.

Figure 7, subject EL, here and (in brackets) read off the published figure:

| | d' at 1 s | d' at 64 s | % correct at 1 s | % correct at 64 s |
| --- | --- | --- | --- | --- |
| CCA, joint | 0.84 (0.55) | 5.75 (3.6) | 67.9 (64) | 97.6 (96.5) |
| CCA, first CC | 0.42 (0.45) | 3.76 (2.7) | 58.2 (60) | 97.6 (90.5) |
| backward | 0.34 (0.1) | 2.04 (1.05) | 56.1 (52) | 85.7 (70.5) |
| forward | 0.38 (0.08) | 2.79 (0.55) | 58.1 (51.5) | 92.7 (65) |
| chance | | | 51.0 (50.5) | 59.5 (56) |

As in the paper, the joint discriminant does best and CCA does better than the backward and
forward models, but the values are higher here, most of all for the backward and forward
models, and the forward model comes out above the backward model. Scored the way the scripts
score them (smoothed squared distances, the fit without trial 1 applied to every trial),
these data give about the same values (at 64 s, 3.4 for the first CC and 2.1 for the
backward model), so the gap comes with the data more than with the procedure. The forward
model of the published panels is also another model (`Fig_H4.m`).

Other differences that remain:

- Figure 2: the test curve has its two peaks where the paper's has them, near 0 s and near
  +1 s, but here the one near 0 s is the higher. The train curve stays near 0.08 away from
  the peaks, against 0.06.
- Figure 3: the curve has the paper's shape and peaks at +1.25 s, the paper's near +1.1 s
  (0.145 against about 0.165), but the filter has large first and last weights that the
  published one does not have.
- Figure 4: the first CC falls faster after its peak near 0 s, where the paper's stays high
  up to about +1.5 s.
- Figure 6: the filters of the first CCs have the paper's shapes, peaking at higher
  frequencies from one CC to the next, but from CC 3 on they differ in detail, and the maps of
  CCs 3 to 12 are about five times stronger than in the paper.

Since each step agrees with MATLAB, these differences come with the data: 20 runs of the
Dryad release at 128 Hz rather than the 32 excerpts at 512 Hz, and possibly subjects matched
to the wrong names. The original recordings of the 32 excerpts, or the files that the
scripts save (`eeg_PP2/`, `audio_PP.mat`), would allow comparing with the published numbers
directly rather than only with MATLAB on the Dryad data.
