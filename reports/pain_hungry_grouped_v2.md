# Grouped pain-versus-hungry specialist

No audio was played. Every training fold holds out full recording
groups, with IFPaLVD recordings grouped by infant case. The model
is limited to pain and hungry rows because hungry is the dominant
production confusion. The external challenge is evaluation-only.

| Model | Validation AUC | Validation recall | Hungry specificity | Clean clinical | Noisy clinical | Combined clinical |
|---|---:|---:|---:|---:|---:|---:|
| `pair_svc_0.5` | 0.744 | 39.8% | 95.1% | 2/21 | 3/21 | 11.9% |
| `pair_svc_1` | 0.764 | 44.9% | 95.1% | 4/21 | 3/21 | 16.7% |
| `pair_svc_2` | 0.786 | 43.9% | 96.0% | 2/21 | 1/21 | 7.1% |
| `pair_hist` | 0.755 | 42.9% | 95.2% | 2/21 | 0/21 | 4.8% |

Selected: `pair_svc_2` at threshold `0.575049`.

| External mixture | Expected | Pain score | Override |
|---|---|---:|---|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | 0.139 | False |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | 0.009 | False |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | 0.571 | False |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | 0.162 | False |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | 0.088 | False |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | 0.115 | False |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | 0.218 | False |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | 0.077 | False |
| `realmix_03_pain_washing_machine_10db.wav` | pain | 0.384 | False |
| `realmix_04_burp_footsteps_8db.wav` | burp | 0.111 | False |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | 0.091 | False |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | 0.459 | False |
