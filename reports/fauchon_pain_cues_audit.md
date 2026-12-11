# Fauchon baby-cry pain cue audit

No audio was played. This audit reads audio samples and computes
metadata, hashes, and acoustic fingerprints only.

Source: `Fauchon_BabyCriesIRMpain` (DOI 10.5281/zenodo.12517397, CC-BY-4.0).

The package contains 80 labelled stimuli from 40 infant-context
groups. Each group has a 360 Hz and 500 Hz resynthesized version.
There are 6,400 behavioral rows from 80 adults, so rows are repeated ratings,
not independent recordings.

| Item | Count |
|---|---:|
| Infants | 20 |
| Infant-context groups | 40 |
| Labelled stimuli | 80 |
| Adult rating rows | 6,400 |
| Bath stimuli | 40 |
| Vaccine stimuli | 40 |
| Exact training-cache byte matches | 0 |
| Exact training-cache PCM matches | 0 |

## Label semantics

`rating=1/2/3` means adult judgment of no, moderate, or extreme
pain expression. It is not a clinical pain diagnosis. The bath and
vaccine conditions are contextual categories, and do not guarantee
that an individual cry was pain-free or painful.

| Adult rating | Rows |
|---|---:|
| 1 | 2,139 |
| 2 | 2,171 |
| 3 | 1,980 |

## Overlap controls

The candidate was compared with 2,993 recordings in the current training cache.

| Fingerprint similarity | Candidate stimuli |
|---:|---:|
| at least 0.999 | 0 |
| at least 0.995 | 0 |
| at least 0.99 | 0 |
| at least 0.98 | 0 |
| at least 0.95 | 0 |
| at least 0.9 | 0 |

The filename and hash audit finds no exact copy against the
current training cache. Acoustic similarity alone cannot establish
the provenance of resynthesized audio when the upstream recording
hash is absent, so the source remains an external stress test.

## Decision

Use Fauchon only for grouped, non-clinical evaluation of perceived
pain expression and robustness to controlled pitch resynthesis.
Do not count its two pitch versions as independent examples and do
not train a production pain classifier on these labels.
