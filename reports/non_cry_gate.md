# Independent non-cry gate

Generated: 2026-12-11T18:17:45

The second-stage classifier uses ExtraTrees, independently from the primary SVM cry gate. Validation is grouped by source recording.

## Grouped out-of-fold results

- Samples: 7092 (5081 cry, 2011 non-cry)
- Non-cry AUC: 0.9898
- Threshold: 0.560
- Cry rejection rate: 1.00%
- Non-cry recall: 81.95%
- Maximum primary cry probability for a secondary veto: 0.60

## Household hard-negative recall

| Category | Samples | Recall |
|---|---:|---:|
| `vacuum_cleaner` | 30 | 96.7% |
| `washing_machine` | 32 | 93.8% |
| `rain` | 40 | 97.5% |
| `clock_tick` | 36 | 72.2% |
| `keyboard_typing` | 38 | 86.8% |
| `door_wood_creaks` | 44 | 81.8% |
| `footsteps` | 38 | 73.7% |
| `laughing` | 42 | 54.8% |
| `mic_noise` | 35 | 97.1% |
| `mic_speech` | 15 | 53.3% |
| `mic_ambient` | 15 | 100.0% |

## Notes

The secondary gate only vetoes when its own non-cry probability is high and the primary cry-gate probability remains below the configured upper bound. This preserves high-certainty cries.

The five external cry sources and the eight ESC-50 background recordings in the environment regression suite are excluded from training, threshold selection, and the final fit. The challenge is evaluated separately by `test_environment_audio.py`.
