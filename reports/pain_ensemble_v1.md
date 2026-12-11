# Frozen two-model pain ensemble

No audio was played. The external challenge was evaluated only
after freezing the union rule; it was not used for tuning.

## Recording-grouped validation

| Variant | Clean clinical | Noisy clinical | Background pain | Background false pain |
|---|---:|---:|---:|---:|
| `painanchor25` | 100.0% | 76.2% | 94.9% | 2.8% |
| `painanchor10` | 100.0% | 81.0% | 91.8% | 4.8% |
| `union` | 100.0% | 81.0% | 94.9% | 5.1% |

## External household mixtures

The frozen union predicts 2/2 pain mixtures and 6/12 mixtures overall.

| Mixture | Expected | Model 25 | Model 10 | Union |
|---|---|---|---|---|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | hungry | hungry | hungry |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | lonely | lonely | lonely |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | pain | hungry | pain |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | sleepy | sleepy | sleepy |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | hungry | hungry | hungry |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | hungry | hungry | hungry |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | hungry | hungry | hungry |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | lonely | lonely | lonely |
| `realmix_03_pain_washing_machine_10db.wav` | pain | hungry | pain | pain |
| `realmix_04_burp_footsteps_8db.wav` | burp | hungry | hungry | hungry |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | hungry | hungry | hungry |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | hungry | hungry | hungry |

## Low-SNR pain recall

This suite is descriptive because both final models have seen the
source recordings.

| SNR | Model 25 | Model 10 | Union |
|---|---:|---:|---:|
| 3.0 dB | 62.1% | 64.8% | 68.7% |
| 5.0 dB | 67.0% | 69.2% | 72.5% |
| 8.0 dB | 74.2% | 78.0% | 79.1% |
| 10.0 dB | 75.3% | 76.4% | 77.5% |

## Decision

The union is **not accepted for production**. It increases
background false pain from 2.8% to 5.1% (+2.32 percentage points), above the 2.00-percentage-point limit, and rescues no
additional grouped background pain recordings. The 2/2 external
result is retained as research evidence and does not override
the grouped safety regression.
