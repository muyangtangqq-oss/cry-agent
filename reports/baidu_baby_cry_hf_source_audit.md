# Hugging Face Baidu baby-cry archive source audit

No audio was played. WAV files were decoded only for hashes and
metadata.

- Dataset: https://huggingface.co/datasets/p-j-r-1-2-3/Baby-Cry-Classification-Baidu
- Uploader card license: Apache-2.0
- Folder labels: awake, diaper, hug, hungry, sleepy, uncomfortable
- Test labels: absent

## Inventory

| Item | Count |
|---|---:|
| WAV files | 1,146 |
| Labeled train files | 918 |
| Unlabeled test files | 228 |
| Audio duration (hours) | 5.568 |

| Train folder | Files |
|---|---:|
| awake | 160 |
| diaper | 134 |
| hug | 160 |
| hungry | 160 |
| sleepy | 144 |
| uncomfortable | 160 |

The archive is one WAV tree plus a 31-byte license-only README. It
contains no infant, session, source-recording, or upstream URL field.

## Duplicate and overlap audit

| Check | Count |
|---|---:|
| Internal byte duplicate groups | 18 |
| Internal byte duplicate files | 36 |
| Train/train byte duplicate groups | 12 |
| Train/test byte duplicate groups | 6 |
| Cross-label byte duplicate groups | 0 |
| Exact training byte matches | 468 |
| Exact training PCM matches | 468 |
| Filename matches to training | 454 |
| Unique matched training recordings | 454 |

| Candidate split/label | Exact training matches |
|---|---:|
| test/unlabeled | 4 |
| train/hungry | 160 |
| train/sleepy | 144 |
| train/uncomfortable | 160 |

## Decision

Rejected for independent evaluation and training. More than half of
the labeled train files are exact byte-and-PCM copies of recordings
already represented in the current training cache. Four unlabeled
test files also duplicate labeled train files and the training cache.
The folder names are not documented with source recordings or event
semantics, the test split has no labels, and no infant/session key
exists for grouped evaluation.

The Apache-2.0 uploader card does not establish upstream audio
provenance. The production cause models and false-pain threshold were
not changed. No raw audio was written to this repository.

Archive SHA-256: `eb189444b203afb2700b86e3d40e44e39e8fa8b1bf87d684245b3c6c543a6edc`.
