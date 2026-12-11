# Public GIVE infant-vocalization examples audit

No audio was played. The 36 public OSF WAVs were decoded only for checksums, acoustic features, duplicate checks, and frozen gate scoring.

## Scope

GIVE reports 360 naturalistic vocalizations from infants aged 0-12 months and a perceptually validated 120-item core set. Its OSF node publishes metadata plus 36 selected core-set examples and directs requests for the complete database to CISA. This audit covers those 36 public examples only.

- Public WAV files: 36
- Speaker IDs: 16
- Source recordings: 26
- Candidate model segments: 36
- Cry files: 11
- Non-cry vocalization files: 25
- Audio license: no OSF project-level reuse license is declared; the article's CC BY 4.0 license does not by itself license the raw audio, and the full database remains gated.

## Label distribution

| Field | Values |
|---|---|
| Valence | {"Negative": 12, "Neutral": 12, "Positive": 12} |
| Age range | {"0-3": 9, "3-6": 9, "6-9": 9, "9-12": 9} |
| Vocalization type | {"babble": 3, "cry": 11, "growl": 3, "laugh": 2, "squeal": 4, "vls": 13} |

## Training overlap

| Check | Count |
|---|---:|
| Internal byte-duplicate files | 0 |
| Internal PCM-duplicate files | 0 |
| Exact training byte matches | 0 |
| Exact training PCM matches | 0 |
| Filename matches to training | 0 |

| Feature similarity | Internal different-file matches | Training matches |
|---:|---:|---:|
| at least 0.999 | 0 | 0 |
| at least 0.995 | 0 | 0 |
| at least 0.99 | 0 | 0 |
| at least 0.98 | 0 | 0 |
| at least 0.95 | 0 | 0 |

Highest internal similarity: 0.637846. Highest training similarity: 0.801835.

## Frozen gate pressure

Primary cry threshold: 0.070000. Secondary non-cry threshold: 0.575000; its maximum primary-cry probability for veto: 0.600000.

| Group | Files | Accepted as cry | Acceptance rate |
|---|---:|---:|---:|
| type=babble | 3 | 0 | 0.00% |
| type=cry | 11 | 10 | 90.91% |
| type=growl | 3 | 1 | 33.33% |
| type=laugh | 2 | 0 | 0.00% |
| type=squeal | 4 | 4 | 100.00% |
| type=vls | 13 | 8 | 61.54% |
| valence=Negative | 12 | 11 | 91.67% |
| valence=Neutral | 12 | 4 | 33.33% |
| valence=Positive | 12 | 8 | 66.67% |

Non-cry vocalizations accepted as cry: 13/25 (52.00%). Cry files accepted: 10/11 (90.91%).

## Decision

This is the first newly found public infant dataset in this pass with speaker IDs, source-recording IDs, and non-cry vocalization labels. The 36 clips are selected examples from a perceptually validated core set, not an independent population sample. The valence annotation is context-based and is not a cry cause or clinical-pain label. The audio reuse license is also unresolved.

Use: **exploratory, speaker-aware false-trigger and vocal-type stress testing only**. It cannot be used for production training, formal cause accuracy, clinical pain validation, or a production threshold change. The full database was not requested.

Production models and false-pain thresholds were not changed. No raw audio was written to this repository.
