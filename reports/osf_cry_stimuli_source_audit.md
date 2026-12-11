# Public OSF infant-cry stimuli audit

No audio was played. WAV files were downloaded and decoded only for
metadata, hashes, and frozen acoustic-feature comparison.

| Project | Files | Cry | Babble | Minutes | License |
|---|---:|---:|---:|---:|---|
| vfzh9 | 10 | 5 | 5 | 5.00 | Mixed per-recording Freesound licenses: six CC0, one CC BY 3.0, one CC BY 4.0, and two CC BY-NC 4.0. The OSF node declares no separate project-level license. |
| kqzcm | 30 | 30 | 0 | 1.50 | No project-level or per-file reuse license is stated. |

| Check | Count |
|---|---:|
| WAV files | 40 |
| Candidate 2-second segments | 350 |
| Internal byte-duplicate files | 0 |
| Internal PCM-duplicate files | 0 |
| Exact training byte matches | 0 |
| Exact training PCM matches | 0 |
| Filename matches to training | 0 |

| Feature similarity | Different-file internal matches | Training matches |
|---:|---:|---:|
| at least 0.999 | 0 | 0 |
| at least 0.995 | 0 | 0 |
| at least 0.99 | 0 | 0 |
| at least 0.98 | 0 | 0 |
| at least 0.95 | 0 | 0 |

Both projects expose public WAVs but neither publishes a child or
session identifier. The `kqzcm` project supplies no raw-audio reuse
license and no independent file-level labels beyond the folder title.
The `vfzh9` examples mix individual CC0, attribution, and
non-commercial Freesound licenses, while the OSF project itself does
not declare a project-level reuse license. The cry/babble labels are
source-title categories rather than cry causes or clinical pain.

Decision: **not eligible for independent cause or pain evaluation,
and not formal infant-grouped non-cry evaluation.** They remain
useful only for exploratory duplicate and domain-stress analysis.

Production models and false-pain thresholds were not changed. No raw
audio was written to this repository.
