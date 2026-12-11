# ENESBabyCries independent cause audit

No audio was played. Files were decoded only for hashes, acoustic
features, and model inference.

## Source and label semantics

- Paper: https://doi.org/10.1038/s44271-023-00022-z
- OSF: https://doi.org/10.17605/OSF.IO/RU7NA
- Primary causes use `cause_stop_engl`, following the authors'
  analysis script: loneliness -> lonely, hunger -> hungry, and
  discomfort -> discomfort.
- The OSF project does not declare a node license. The article is
  CC BY 4.0; this audit does not treat that as an automatic raw-audio
  redistribution or production-training grant.

## Inventory

| Item | Count |
|---|---:|
| All metadata events | 44,605 |
| Infants | 24 |
| Sessions | 674 |
| Primary three-cause clips | 39,201 |
| Primary infants | 24 |
| Primary sessions | 612 |

| Primary cause | Clips |
|---|---:|
| discomfort | 10,497 |
| hunger | 13,095 |
| loneliness | 15,609 |

Every primary session has exactly one stopping-action cause. The
parent and stopping-action labels agree on 74.03% of all events and 71.44% of the primary set.

## Duplicate and overlap audit

| Check | Count |
|---|---:|
| Byte duplicate groups | 0 |
| Decoded-PCM duplicate groups | 0 |
| Exact byte overlap with training | 0 |
| Exact decoded-PCM overlap with training | 0 |
| Same-session feature similarity >= 0.999 | 4 |
| Same-session feature similarity >= 0.995 | 36 |
| Same-session feature similarity >= 0.99 | 74 |
| Same-session feature similarity >= 0.98 | 156 |
| Same-session feature similarity >= 0.95 | 364 |

## Frozen candidate evaluation

| Frozen model | Accuracy | Balanced accuracy |
|---|---:|---:|
| Candidate v2 ensemble | 7.59% | 8.03% |
| Existing production SVC | 25.57% | 25.61% |

Accuracy: **7.59%**

Balanced accuracy: **8.03%**

Majority-label baseline: **39.82%** (`lonely`)

Baby-grouped 95% CI for accuracy: [0.059783, 0.09478]

| Cause | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| discomfort | 30.24% | 6.83% | 11.14% | 10,497 |
| hungry | 35.09% | 17.25% | 23.13% | 13,095 |
| lonely | 0.00% | 0.00% | 0.00% | 15,609 |

Existing production SVC grouped 95% CI for accuracy: [0.198408, 0.317263]

| Production cause | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| discomfort | 34.18% | 1.53% | 2.94% | 10,497 |
| hungry | 33.93% | 75.29% | 46.78% | 13,095 |
| lonely | 20.00% | 0.01% | 0.03% | 15,609 |

This is a fixed-model external validation. No weights, thresholds, class balances, or mixture parameters were selected on ENES.

## Decision

Use ENES as an independent benchmark, not as evidence that either frozen model generalizes to everyday causes. Candidate v2 and the existing production SVC both fall below the majority-class baseline. The metadata and grouping are suitable for future grouped research, but raw-audio reuse still needs an explicit rights decision before training or redistribution.

Production models and false-pain operating thresholds were not
changed. No raw audio was written to this repository.
