# Noise-robust cause classifier experiment

Generated: 2026-12-10T23:23:55

No audio was played. ESC-50 fold 2 provides training backgrounds,
fold 3 provides held-out noisy validation, and fold 1 is reserved for
the existing household environment regression suite.

| Mode | Clean acc / bal | Noisy CV acc / bal | Held-out noisy acc / bal |
|---|---:|---:|---:|
| `baseline` | 76.0% / 34.3% | 44.8% / 25.2% | 42.7% / 25.3% |
| `noise_aug` | 76.0% / 34.0% | 66.6% / 30.2% | 62.6% / 32.7% |
| `noise_aug_clean2` | 76.9% / 35.0% | 66.0% / 30.1% | 63.4% / 33.2% |

Selected mode: `noise_aug_clean2`.
External fold-1 mixture accuracy: 3/12.

| Mixture | Expected | Predicted | Confidence |
|---|---|---|---:|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | hungry | 0.560 |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | lonely | 0.652 |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | hungry | 0.613 |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | sleepy | 0.579 |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | hungry | 0.787 |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | hungry | 0.532 |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | sleepy | 0.504 |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | lonely | 0.664 |
| `realmix_03_pain_washing_machine_10db.wav` | pain | hungry | 0.616 |
| `realmix_04_burp_footsteps_8db.wav` | burp | hungry | 0.517 |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | hungry | 0.695 |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | hungry | 0.487 |

The external challenge is reported after selection and is not used to
choose the model. A noisy secondary model is only useful if it also
preserves clean recording-level performance.
