# SICCD source audit

No audio was played. This audit reads waveform samples and computes
metadata, hashes, and acoustic fingerprints only.

Source DOI: https://doi.org/10.5281/zenodo.24964265  
License: CC BY 4.0

| Item | Count |
|---|---:|
| Recordings | 2,248 |
| Need Attention | 940 |
| Physical Pains | 717 |
| Scared | 591 |
| Train | 1,798 |
| Validation | 225 |
| Test | 225 |
| Exact internal byte duplicates | 2 |
| Exact internal PCM duplicates | 2 |
| Exact training-cache byte matches | 0 |
| Exact training-cache PCM matches | 0 |

The metadata provides class, split, sample-rate, duration, SNR, and
preprocessing fields. It does **not** provide infant ID, recording or
session ID, upstream corpus, original filename, or content hash.

## Duplicate controls

The candidate was compared with 2,993 recordings in the current training cache.

| Fingerprint similarity | Within SICCD | Against training cache |
|---:|---:|---:|
| at least 0.999 | 365 | 6 |
| at least 0.995 | 513 | 26 |
| at least 0.99 | 635 | 45 |
| at least 0.98 | 763 | 121 |
| at least 0.95 | 981 | 352 |

## Decision

SICCD remains an external test candidate only. The supplied split
cannot prove recording-level separation, and the package does not
identify upstream recordings. It therefore cannot be used as grouped
training data or as evidence that the pain source is independent.

`Physical_Pains` is an uploader-provided class. It is not clinical
pain confirmation, and the production false-pain gate remains
unchanged.
