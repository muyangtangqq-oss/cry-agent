# Warlaumont home vocalization source audit

No audio was played. WAV files were decoded only for hashes and
acoustic fingerprints.

- Dataset: https://doi.org/10.6084/m9.figshare.6108392
- License: CC BY 4.0
- Labels: infant vocalization type and adult utterance direction

## Inventory

| Item | Count |
|---|---:|
| Five-minute WAV sections | 10 |
| Anonymized subjects | 4 |
| ELAN annotations | 10 |
| Tabular annotation exports | 10 |
| Infant vocalization events | 476 |
| Adult utterance events | 783 |
| Blank ELAN annotations ignored | 2 |
| Invalid event ranges excluded from durations | 16 |
| Audio duration (hours) | 0.833 |

Archive size matches the Figshare metadata, all ZIP CRCs pass, and
the downloaded SHA-256 is `be7e92bc9684cd3c280a75c4ed2f2468ded3ab0e934c12822d5987d152be4f21`.

### Infant vocalization labels

| Code | Meaning | Events | Valid labeled seconds |
|---|---|---:|---:|
| C | canonical | 110 | 120.211 |
| X | non-canonical non-reflexive | 322 | 374.590 |
| R | reflexive | 40 | 52.079 |
| V | vegetative | 4 | 2.480 |

### Adult utterance labels

| Code | Meaning | Events | Valid labeled seconds |
|---|---|---:|---:|
| T | infant-directed | 537 | 511.989 |
| N | other-directed | 226 | 299.684 |
| U | unknown direction | 20 | 14.485 |

## Duplicate and overlap audit

| Check | Count |
|---|---:|
| Exact training byte matches | 0 |
| Exact training PCM matches | 0 |
| Filename matches to training | 0 |

| Feature similarity | All candidate segments | Cross-subject nearest | Against training |
|---:|---:|---:|---:|
| at least 0.999 | 0 | 0 | 0 |
| at least 0.995 | 0 | 0 | 0 |
| at least 0.99 | 0 | 0 | 0 |
| at least 0.98 | 30 | 0 | 0 |
| at least 0.95 | 74 | 0 | 0 |

## Decision

This public slice is accepted only as an independent, subject-grouped
non-cause stress set. It provides event-level labels for canonical,
non-canonical, reflexive, and vegetative infant vocalizations, but it
does not identify why an infant is crying or whether a cry indicates
clinical pain. `R` is a reflexive-vocalization class; it must not be
treated as a validated cry or pain label.

16 event ranges have malformed non-positive durations. Their label codes
remain in the event inventory, but their invalid durations are excluded
from the valid-seconds columns.

Any experiment must split by `WW` subject and select detached
five-minute sections before feature extraction. The source cannot
measure cause-class accuracy or clinical-pain specificity.

The production cause models and false-pain threshold were not
changed. No raw audio was written to this repository.
