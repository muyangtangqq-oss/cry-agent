# Noise-robust recording-level cause experiment

Generated: 2026-12-10

No audio was played. This experiment uses the independent fold-3
background bank with up to three deterministic noise variants per source
recording. Source recordings are grouped during five-fold validation.

| Path | Accuracy | Balanced accuracy |
|---|---:|---:|
| Segment probabilities | 71.5% | 28.9% |
| Recording feature summary | 89.5% | 85.6% |

The recording model summarizes each file with feature means, standard
deviations, minima and maxima before training a class-balanced RBF SVM.
It substantially improves the independent noisy validation set, including
minority classes, but it scores 4/12 on the external fold-1 mixture
regression. The existing segment model scores 5/12 and therefore remains
the production path.

Reproduce the validation bank without playback:

```sh
.venv/bin/python build_noise_validation.py
```

The current decision is to keep recording-level inference as an
experiment. A new source/domain with independent cause labels is needed
before promoting it; optimizing further against the 12 external mixtures
would leak the regression set into model selection.
