# Grouped independent pain specialist

No audio was played. Whole recording files are held out from each
training fold, and IFPaLVD recordings are grouped by infant case.
The threshold uses non-IFPaLVD fold-3 recordings only. External
household mixtures are evaluated after selection.

| Model | Validation AUC | Validation recall | Specificity | Clean clinical | Noisy clinical | Combined clinical |
|---|---:|---:|---:|---:|---:|---:|
| `svc_0.5` | 0.770 | 35.7% | 97.1% | 0/21 | 0/21 | 0.0% |
| `svc_1` | 0.797 | 37.8% | 97.1% | 0/21 | 0/21 | 0.0% |
| `svc_2` | 0.814 | 38.8% | 97.0% | 0/21 | 0/21 | 0.0% |
| `hist` | 0.722 | 23.5% | 97.4% | 0/21 | 0/21 | 0.0% |

Selected: `svc_2` at threshold `0.548994`.

| External mixture | Expected | Pain score | Override |
|---|---|---:|---|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | 0.118 | False |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | 0.008 | False |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | 0.576 | True |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | 0.076 | False |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | 0.065 | False |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | 0.079 | False |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | 0.087 | False |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | 0.050 | False |
| `realmix_03_pain_washing_machine_10db.wav` | pain | 0.308 | False |
| `realmix_04_burp_footsteps_8db.wav` | burp | 0.088 | False |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | 0.051 | False |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | 0.305 | False |

The specialist is suitable for production only if it catches the
external pain mixtures without unsafe non-pain overrides and retains
clinical case-holdout performance.
