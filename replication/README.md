# Replication of de Cheveigne et al. (2018)

This folder redoes Figures 2 to 7 of

A. de Cheveigne, D. D. E. Wong, G. M. Di Liberto, J. Hjortkjaer, M. Slaney and E. Lalor.
Decoding the auditory brain with canonical component analysis. NeuroImage 172 (2018) 206-216.
https://doi.org/10.1016/j.neuroimage.2018.01.033

with the models of `cca_models.py` as they are on main. The package fits and scores every
model; the scripts here prepare the data, build the inputs of each model and run the
cross-validation.

## Data

The paper used the EEG of Di Liberto et al. (2015), recorded while subjects listened to an
audiobook. The data are public in two places, and we take one part from each:

- the EEG from the Natural Speech folder of the Dryad release,
  https://datadryad.org/dataset/doi:10.5061/dryad.070jc. Subjects 1 to 10 are the subjects
  of Di Liberto et al. (2015); each has 20 runs at 128 Hz, cut at the start of the audio.
- the audio from `stimuli/audio01.wav` to `audio20.wav` of OpenNeuro ds004408,
  https://openneuro.org/datasets/ds004408, at 44.1 kHz. These are the 20 segments of the
  Dryad runs: the durations agree, and their envelopes correlate at 0.97 with the envelopes
  that come with the Dryad files.

Two environment variables point to them. Without them the scripts look in `data/` at the top
of the repository.

    export NATURAL_SPEECH="/path/to/Natural Speech"
    export SPEECH_AUDIO=/path/to/ds004408/stimuli

## Running

    python replication/preprocess.py
    python replication/replicate.py
    python replication/figures.py
    python -m unittest replication/test_leakage.py

`preprocess.py` writes `prepared/` in a few minutes. `replicate.py` writes `results/` and
`models/`. Both take subject numbers, so subjects can run side by side; with two threads each,
the eight subjects took an hour and a half on a 15-core machine:

    for s in 1 2 3 5 6 7 8 10; do OMP_NUM_THREADS=2 python replication/replicate.py $s & done

`figures.py` writes the figures and `stats.txt` to `figures/`. Besides numpy, scipy and
matplotlib, the scripts need mne, for the electrode positions and the scalp maps.

`results/<subject>.npz` holds every score, by shift, trial and component, for the trial left
out and for the training trials, and what the figures need. `models/<subject>.npz` holds the
six models fitted on all trials at their best shift, and is kept in the repository. For each
model there is the shift (`backward_shift`, in samples at 64 Hz), the PCA matrices of the EEG
side (`cca3_pca1`, `cca3_pca2`), the weights (`cca3_x_weights` and `cca3_y_weights`, or
`backward_coef`) and the means they apply to (`cca3_x_mean`, `cca3_y_mean`), plus the channel
of the forward model (`forward_channel`). The features they apply to are built as in
`replicate.features`.

## Following the paper

The method is the one in the text of the paper. Where the text says nothing, we did what the
authors' MATLAB scripts do, and where the two disagree, we kept the text. Nothing was chosen
by comparing results with the published figures.

Subjects. The paper used 8 of the 10 subjects and left out two recorded with a 160-channel
system. The Dryad files do not say which these are, but subjects 4 and 9 were exported
differently from the others: each of their runs stops 0.1 s before the end of the audio, with
the same length for both subjects, whereas the runs of the other eight go on for 1 to 5 s
after it. We take 4 and 9 to be the two the paper left out. Passing `4 9` to the scripts runs
them too.

Trials. The Dryad release has 20 runs of about 3 minutes per subject, where the paper had 32
excerpts of about 155 s. Cross-validation leaves out one of the 20.

Preprocessing, run by run: robust detrending with a 10th order polynomial, STAR with the
default settings of NoiseTools, a 20 ms boxcar, a high-pass at 0.1 Hz (Butterworth, order 2),
the mean over channels as reference, and 64 Hz. The text gives 64 Hz first, but the boxcar is
there to remove 50 Hz, which a 64 Hz rate cannot hold, so as in the scripts we stay at 128 Hz
until the end. The high-pass filter starts in the steady state of the first sample, so that
the onset of a run makes no step; the scripts remove an offset before filtering for the same
reason. The envelope is the squared audio averaged over 1/64 s, to the power 1/3 (the scripts
use 0.3).

Broken electrodes. Some runs have electrodes that are bad for the whole run. STAR cannot
repair those, as it only replaces short stretches of a channel, and the average reference
then spreads them to every channel. The text does not say how they were handled. The authors'
preprocessing script finds them right after detrending with `nt_find_bad_channels`, cleans
the other channels, and replaces each bad one by the mean of its three nearest good
neighbours, weighted by inverse distance. We do the same, with the thresholds of the script
(see `bad_channels` in `preprocess.py`), with STAR as the cleaning step, and with the
electrode positions of the standard BioSemi cap in MNE where the script used a 2D layout.
Depending on the subject, this finds 2 to 13 bad channels per run on average;
`prepared/<subject>.npz` lists them. Every step works on one run at a time, so preprocessing
carries nothing from one trial to another.

Shifts. 93 shifts from -3 to 7 s, the grid of the scripts. A positive shift delays the
envelope relative to the EEG, as in the caption of Figure 2.

Models, with every PCA fitted on the training trials of the fold:

    backward   EEG: 80 PCs                           envelope
    forward    EEG: the best channel                 envelope: 80 lags
    CCA 1      EEG: 40 PCs                           envelope: 40 lags
    CCA 2      EEG: 60 PCs x 10 lags, then 40 PCs    envelope: 40 lags
    CCA 2+     EEG: 60 PCs x 10 lags, then 80 PCs    envelope: 80 lags
    CCA 3      EEG: 60 PCs x 21 bands, then 139 PCs  envelope: 21 bands

Lags look back, as in Eqs. 9 to 12, and the first samples of each trial, where some lags are
missing, are dropped rather than padded with zeros. The scripts use 80 PCs before the lags
of CCA 2, and 160 PCs after the filter bank of CCA 3; we use the numbers in the text.

Forward model. The Methods say it predicts the best combination of channels found by the
backward model; the Results and the caption of Figure 3 say it predicts the best EEG
channel. We follow the Results and Figure 3: all 128 channels are predicted, and the channel
predicted best on the training trials is the one scored, separately in each fold and at each
shift.

CCA 3 filter bank. Differences between causal boxcars of neighbouring lengths. The scripts
take the lengths from `unique(round(2.^(0:0.25:7)))`, which gives 23 bands. The text has 21
bands with impulse responses from 2 to 128 samples, which is what the same formula gives
with a step of 0.28.

Scores. At each shift, the correlation on the trial left out, averaged over the 20 folds.
As in the paper, the score of a model (Figure 5) is the peak of this curve over shifts.
Picking the peak looks at the test trials, so `stats.txt` also gives the score when each
fold takes the shift that fits its own training trials best.

Figure 7 follows the text, not the scripts, which classify their training data with
overlapping windows and a distance instead of the correlation. Each trial is cut into
segments of 1 to 64 s that do not overlap. For each segment, the EEG side of a model is
correlated with the audio side of the same trial (match) and of another trial (mismatch).
In each fold, an LDA is trained on the segments of the 19 training trials and tested on the
segments of the trial left out. The model of the fold is the one fitted without that trial,
at the shift that fits its training trials best, and the mismatched audio of the training
segments comes from other training trials, so nothing of the test trial reaches the model,
the shift or the classifier. The joint classifier uses the first 6 CC pairs of CCA 3, as
the scripts do. The d' of a single CC or model is that of its correlations on the segments
left out, pooled over the folds, and the d' of the joint classifier is that of its output. The
dashed line is the 95th percentile of 1000 runs with the match and mismatch labels shuffled.

Figures 2, 3 and 6 show models fitted on all trials at the best shift, as in the scripts.
The curves at the top of Figure 6 are the square root of the normalized amplitude, as in the
published figure, although its caption says amplitude. The maps below are correlations of
each EEG channel with the audio side of each CC pair, as the text says (the caption says the
EEG side). Where values fall outside the axes of the published figures, the axes are widened
(Figure 7 (b) and (c)).

The example subject, s1, is the subject with the best mean score over the six models, as
subject EL is in the paper. `stats.txt` gives the Dryad number of every subject.

`test_leakage.py` replaces the trial left out by other data and checks that the PCAs, the
weights, the forward model's channel and the classifier's training data of the fold do not
change.

## Results

`figures/` has the six figures, and `figures/stats.txt` the numbers behind Figure 5, the tests
and the classification scores of s1.

Mean score over the eight subjects, with the values of the paper read off its Figure 5:

    model      paper   here    here, with each fold's shift chosen on its training trials
    backward   0.087   0.093   0.090
    forward    0.097   0.106   0.102
    CCA 1      0.122   0.128   0.120
    CCA 2      0.155   0.159   0.155
    CCA 2+     0.178   0.179   0.170
    CCA 3      0.230   0.272   0.265

The models rank as in the paper, and CCA 3 is the best model for every subject. Only CCA 3 is
clearly higher than in the paper. The example subject, s1 (Dryad subject 5), scores 0.135,
0.147, 0.170, 0.242, 0.282 and 0.395, where EL scores 0.141, 0.152, 0.182, 0.250, 0.308 and
0.367. The Dryad release does not say which subject is which, so s2 to s8 need not be the s2
to s8 of the paper. In the paper, the rank-sum tests of the CCA models against the backward and
forward models, and of CCA 3 against every other model, all give p < 0.002. Here, the four CCA
models together give p = 0.0004 against the backward model and p = 0.006 against the forward
model, and CCA 3 gives p = 0.0002 to 0.001 against the backward, forward and CCA 1 models,
0.01 against CCA 2 and 0.03 against CCA 2+.

The curves peak at other shifts than in the paper. Here the best shifts lie between -0.7 and
+0.5 s, about where the EEG follows the envelope; the forward model peaks mostly at negative
shifts, as its 80 lags reach 1.25 s into the past of the envelope. In Figures 2 to 4 of the
paper, every curve peaks near +1 s. The Dryad EEG starts at the onset of the audio, so this
points to an offset of about 1 s between EEG and audio in the recordings used for the paper,
not to a difference in the method. The data were not shifted to match.

In Figure 7, the CCA classifiers of s1 are close to those of the paper: at 64 s, 98.8% correct
for the joint classifier and 95.0% for the first CC, against about 97% and 91%. The backward
and forward models do better than in the paper, with d' of 2.3 and 2.5 at 64 s (about 1.0 and
0.5 in the paper) and 87.5% and 88.8% correct (about 70% and 65%). On 64 s segments their
correlations average 0.14, close to the scores of EL in Figure 5, and vary by about 0.06 from
segment to segment, which gives these d'. The published d' would need twice that spread.
