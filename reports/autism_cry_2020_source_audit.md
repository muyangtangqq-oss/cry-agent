# Early autism screening cry corpus source audit

No audio was played. Files were decoded only for hashes and acoustic
fingerprints.

- DOI: https://doi.org/10.7910/DVN/LSTBQW
- Paper: https://doi.org/10.1371/journal.pone.0241690
- License: CC0 1.0
- Labels: clinically confirmed ASD versus typically developing (TD)

## Inventory

| Item | Count |
|---|---:|
| WAV files | 550 |
| Original session recordings | 191 |
| Cleaned clips | 359 |
| Subjects | 62 |
| ASD subjects | 31 |
| TD subjects | 31 |
| ASD files | 348 |
| TD files | 202 |

Archive MD5 matches Dataverse: `70f4cd8813f71ea80bfaa0d0d8948e32`.

## Duplicate and overlap audit

| Check | Count |
|---|---:|
| Internal byte duplicate groups | 15 |
| Internal byte duplicate files | 30 |
| Internal decoded-PCM duplicate groups | 15 |
| Internal decoded-PCM duplicate files | 30 |
| Within-version byte duplicate groups | 1 |
| Within-version byte duplicate files | 2 |
| Original/cleaned byte duplicate groups | 14 |
| Original/cleaned byte duplicate files | 28 |
| Cross-subject exact byte duplicate groups | 0 |
| Cross-subject exact byte duplicate files | 0 |
| Exact training byte matches | 0 |
| Exact training PCM matches | 0 |
| Filename matches to training | 0 |

| Feature similarity | All candidate segments | Cross-subject nearest | Against training |
|---:|---:|---:|---:|
| at least 0.999 | 40 | 0 | 0 |
| at least 0.995 | 42 | 0 | 0 |
| at least 0.99 | 44 | 0 | 0 |
| at least 0.98 | 50 | 0 | 0 |
| at least 0.95 | 76 | 0 | 0 |

## Decision

This corpus is accepted only as an independent, subject-grouped
non-cause domain stress set. It has confirmed ASD/TD child labels and
stable ASD/TD folder IDs, but no cry-cause, non-cry, or pain-event
labels. It cannot measure cause-class accuracy or clinical pain
specificity.

The archive mixes long original sessions with short cleaned clips.
Any experiment must hold out subject IDs and choose one version before
feature extraction. The 15 exact internal pairs stay within the same
subject: 14 are original/cleaned copies and one is a within-version
duplicate. They must not be counted as independent events, while the
zero cross-subject exact matches mean record-level deduplication is
not hiding additional subject leakage.

The production cause models and false-pain threshold were not
changed. No raw audio was written to this repository.
