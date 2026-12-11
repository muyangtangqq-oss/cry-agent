# Pain binary specialist experiment

Generated: 2026-12-10

No audio was played. This experiment tests an independent `pain vs rest`
classifier on the fold-3 background bank and excludes source recordings from
each grouped training fold. Core-origin pain rows receive a 2x train weight.

| Model | ROC AUC | Average precision |
|---|---:|---:|
| RBF SVM, C=0.5 | 0.8225 | 0.3903 |
| RBF SVM, C=1 | 0.8308 | 0.4117 |
| RBF SVM, C=2 | 0.8385 | 0.4324 |
| Histogram gradient boosting | 0.8490 | 0.5015 |

At 95% specificity, the best SVM operating point recalls 42.9% of pain
segments. The validation set is heavily imbalanced, so this still produces
about 98 false positives versus 78 true positives among these noise rows.

The final SVM was then evaluated once on the external fold-1 challenge. Its
mean pain probability was 0.000 for the ceiling-fan pain mixture and 0.007
for the washing-machine pain mixture, below any operating threshold chosen
from fold 3. The specialist therefore does not transfer to the external
recording domain and is not connected to production routing.

The production improvement remains the augmented pain model with core-origin
pain rows repeated in the final fit. See
[`low_snr_pain.md`](low_snr_pain.md) and
[`noise_robust_cause_tier2_pain2.md`](noise_robust_cause_tier2_pain2.md).
