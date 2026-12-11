# Clinical pain generalization

> **Superseded research baseline.** This run uses the uncapped v3 cache,
> where newly added recordings contribute far more segments than the
> existing corpora. It is retained to show that source imbalance produces
> poor case-level pain generalization. Later recording-grouped capped4 and
> source-balanced experiments supersede it. Those later experiments still
> reject the two-model pain ensemble for production because its background
> false-pain increase is above the two-point limit.

No audio was played. IFPaLVD recordings labeled Moderate/Severe
Pain and Cry are evaluated with whole-infant case holdouts.
Every variant uses the production `noise_aug_clean2` training mode.
Cross-validation uses uncalibrated SVC class scores for ranking.
The safety bank holds out noise backgrounds but is not claimed to
be source-recording-disjoint outside IFPaLVD.
The external household challenge was not used to choose a model.

| Variant | Clean recording recall | Noisy recording recall | Combined recording recall | False pain | Validation balanced |
|---|---:|---:|---:|---:|---:|
| `base` | 0.0% | 0.0% | 0.0% | 4.9% | 52.3% |
| `aux` | 0.0% | 4.8% | 4.8% | 3.0% | 60.2% |
| `clinical` | 14.3% | 14.3% | 9.5% | 3.6% | 59.3% |
| `clinical_2x` | 14.3% | 14.3% | 4.8% | 3.9% | 59.4% |

Selected variant: `clinical`.

The selection constraint allows at most a two-point increase in
non-pain-to-pain predictions and a one-point drop in held-out noisy
balanced accuracy. These data can validate acoustic generalization
but do not diagnose the reason for an individual cry.
