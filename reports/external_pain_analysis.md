# External pain challenge analysis

Generated: 2026-12-10

No audio was played. This report focuses on the two external 10 dB pain
mixtures, which use different backgrounds but the same Donate-a-Cry source
recording.

## Current behavior

The production noise model predicts all five source segments as `hungry`.
The mean pain probability is effectively zero for segments 1--4 and 0.006
for segment 0. Both ceiling-fan and washing-machine mixtures remain `hungry`.

This is not a threshold artifact. The nearest 20 clean segments from the
expanded training set contain 10 `hungry`, 5 `pain`, and 5 other causes. The
source is genuinely on an overlapping acoustic boundary rather than sitting
just below a pain threshold.

## Donate-source specialists

Five grouped folds hold out complete source files and validate on fold-3
background mixtures from Donate recordings.

| Model | Scope | ROC AUC | Pain recall at >=95% specificity | External pain score |
|---|---|---:|---:|---:|
| All-other causes, RBF SVM | all Donate | 0.6564 | 20.0% | not used |
| Pain vs hungry, RBF SVM | pain/hungry | 0.6705 | 20.0% | not used |
| Pain vs hungry, HistGB | pain/hungry | 0.6733 | 20.0% | 0.0008 |

A separately fitted Donate pain-versus-hungry specialist produced 0.0008
and 0.0061 mean pain scores for the two external mixtures, below its
fold-3 threshold. It was not connected to production.

Nearest-neighbor variants were also rejected: Donate pain-versus-hungry AUC
ranged from 0.432 to 0.536 across k=3--40, and every variant assigned the
two external pain mixtures below 0.03. File-centered features reduced AUC to
0.42.

## Multiclass regularization

With expanded data and 2x core-pain weighting, lower SVM C improves low-SNR
pain recall but also increases false pain predictions.

| C | Low-SNR pain | Validation pain recall | Non-pain predicted as pain |
|---:|---:|---:|---:|
| 0.25 | 47.7% | 50.0% | 7.6% |
| 0.5 | 46.3% | 48.4% | 6.1% |
| 1.0 | 45.1% | 47.8% | 4.7% |
| 2.0 | 42.6% | 45.6% | 4.0% |

The selection rule required balanced accuracy and false-pain rate within one
point of C=1. It retained C=1. Neither external pain mixture changed class.

## Why the label is difficult

The external source belongs to a recording ID that also has training
recordings labeled `hungry` (20 segments), `discomfort` (15), `sleepy` (15),
and `pain` (15). This suggests either weak parent-assigned labels, strong
within-subject overlap, or both. The available acoustic representation does
not establish a separable pain signature.

The safe conclusion is to leave production unchanged until there are more
same-device, parent-verified pain recordings recorded close to the original
event. Forcing these two challenge mixtures to `pain` would require tuning
on the external regression set and would increase false pain predictions in
independent validation.
