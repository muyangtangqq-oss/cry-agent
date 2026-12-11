# Noise-robust cause classifier experiment

Generated: 2026-12-10T15:54:23

No audio was played. ESC-50 fold 2 provides training backgrounds,
fold 3 provides held-out noisy validation, and fold 1 is reserved for
the existing household environment regression suite.

| Mode | Clean acc / bal | Noisy CV acc / bal | Held-out noisy acc / bal |
|---|---:|---:|---:|
| `baseline` | 75.3% / 26.7% | 57.1% / 22.2% | 50.8% / 21.1% |
| `noise_aug` | 76.5% / 27.1% | 71.4% / 26.2% | 63.6% / 26.2% |
| `noise_aug_clean2` | 77.5% / 28.0% | 70.5% / 25.7% | 63.3% / 26.3% |

Selected mode: `noise_aug`.
Noise-model direct accuracy on reserved fold-1 mixtures: 5/12.

| Mixture | Expected | Predicted | Confidence |
|---|---|---|---:|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | hungry | 0.734 |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | hungry | 0.986 |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | hungry | 0.695 |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | hungry | 0.518 |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | hungry | 0.943 |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | hungry | 0.805 |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | hungry | 0.705 |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | sleepy | 0.497 |
| `realmix_03_pain_washing_machine_10db.wav` | pain | hungry | 0.915 |
| `realmix_04_burp_footsteps_8db.wav` | burp | hungry | 0.809 |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | hungry | 0.994 |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | hungry | 0.716 |

This is the noise model alone, not the end-to-end stack; the primary
classifier and gates have their own source-disjoint environment report.
A noisy secondary model is only useful if it also preserves clean
recording-level performance.
