# Independent non-cry gate

Generated: 2026-12-11T17:41:15

The second-stage classifier uses ExtraTrees, independently from the primary SVM cry gate. Validation is grouped by source recording.

## Grouped out-of-fold results

- Samples: 7132 (5081 cry, 2051 non-cry)
- Non-cry AUC: 0.9895
- Threshold: 0.570
- Cry rejection rate: 0.98%
- Non-cry recall: 81.52%
- Maximum primary cry probability for a secondary veto: 0.60

## Household hard-negative recall

| Category | Samples | Recall |
|---|---:|---:|
| `vacuum_cleaner` | 30 | 96.7% |
| `washing_machine` | 32 | 87.5% |
| `rain` | 40 | 100.0% |
| `clock_tick` | 36 | 66.7% |
| `keyboard_typing` | 38 | 86.8% |
| `door_wood_creaks` | 44 | 81.8% |
| `footsteps` | 38 | 73.7% |
| `laughing` | 42 | 47.6% |
| `mic_noise` | 75 | 90.7% |
| `mic_speech` | 15 | 53.3% |
| `mic_ambient` | 15 | 100.0% |

## Notes

The secondary gate only vetoes when its own non-cry probability is high and the primary cry-gate probability remains below the configured upper bound. This preserves high-certainty cries.

The five external cry sources and the eight ESC-50 background recordings in the environment regression suite are excluded from training, threshold selection, and the final fit. The challenge is evaluated separately by `test_environment_audio.py`.
