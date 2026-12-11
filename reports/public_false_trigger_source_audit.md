# Public false-trigger source audit

No audio was played. ZIP entries were decoded in memory for hashes and
frozen model scoring only.

| Source | Audio files | Audited | Exact training PCM overlap | Accepted as cry | Non-cry accepted |
|---|---:|---:|---:|---:|---:|
| tut_development | 160 | 160 | 0 | 21.88% | 4.76% |
| tut_evaluation | 83 | 83 | 0 | 21.69% | 4.69% |
| csibe | 5,954 | 5,954 | 0 | 16.64% | 14.21% |

These sources provide household and event-detection labels, not
event-level cry causes, clinical pain grades, infant IDs, or sessions.
They are suitable only for false-trigger pressure testing. Model and
production thresholds were not changed.
