# Independent non-cry gate

Generated: 2026-12-10T14:42:07

The second-stage classifier uses ExtraTrees, independently from the primary SVM cry gate. Validation is grouped by source recording.

## Grouped out-of-fold results

- Samples: 7153 (5086 cry, 2067 non-cry)
- Non-cry AUC: 0.9898
- Threshold: 0.575
- Cry rejection rate: 0.96%
- Non-cry recall: 81.28%
- Maximum primary cry probability for a secondary veto: 0.60

## Household hard-negative recall

| Category | Samples | Recall |
|---|---:|---:|
| `vacuum_cleaner` | 32 | 96.9% |
| `washing_machine` | 34 | 94.1% |
| `rain` | 42 | 97.6% |
| `clock_tick` | 38 | 68.4% |
| `keyboard_typing` | 40 | 87.5% |
| `door_wood_creaks` | 46 | 78.3% |
| `footsteps` | 40 | 70.0% |
| `laughing` | 44 | 52.3% |
| `mic_noise` | 75 | 92.0% |
| `mic_speech` | 15 | 60.0% |
| `mic_ambient` | 15 | 100.0% |

## Notes

The secondary gate only vetoes when its own non-cry probability is high and the primary cry-gate probability remains below the configured upper bound. This preserves high-certainty cries.

The external 28-file environment challenge is evaluated separately by `test_environment_audio.py` and is not used to choose the threshold.
