# Low-SNR pain validation

No audio was played. Models are retrained in five grouped folds; source recordings used for validation are excluded from each fold.

| Model | 3 dB | 5 dB | 8 dB | 10 dB | Overall |
|---|---:|---:|---:|---:|---:|
| base | 27.5% | 30.2% | 34.1% | 33.5% | 31.3% |
| expanded | 31.3% | 40.7% | 42.3% | 41.2% | 38.9% |
| without_tier2_pain | 19.2% | 22.5% | 28.0% | 25.3% | 23.8% |
| core_pain_2x | 37.4% | 44.5% | 46.2% | 45.6% | 43.4% |
| dynamic_pain_2x | 35.2% | 43.4% | 44.5% | 42.3% | 41.3% |

Tier-2 labels are unconfirmed auxiliary data. They are used to improve acoustic coverage, not treated as verified causes.
