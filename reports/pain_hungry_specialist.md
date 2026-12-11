# Pain versus hungry consistency specialist

No audio was played. Threshold selection uses grouped fold-3 Donate mixtures only; the external challenge is evaluated once after selection.

| Model | Validation classes | AUC | AP | Recall | Specificity |
|---|---|---:|---:|---:|---:|
| `all_rest_C0.5` | all Donate | 0.6564 | 0.0682 | 20.0% | 96.3% |
| `all_rest_C2` | all Donate | 0.6214 | 0.0597 | 20.0% | 96.1% |
| `all_rest_hist` | all Donate | 0.6575 | 0.0617 | 13.3% | 95.7% |
| `pain_hungry_C0.5` | pain/hungry | 0.6705 | 0.0823 | 20.0% | 96.3% |
| `pain_hungry_C2` | pain/hungry | 0.6177 | 0.0661 | 20.0% | 96.1% |
| `pain_hungry_hist` | pain/hungry | 0.6733 | 0.0869 | 20.0% | 96.9% |

Selected: `pain_hungry_hist` at threshold `0.027644`.

| External mixture | Expected | Pain score | Override |
|---|---|---:|---|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | 0.001 | False |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | 0.001 | False |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | 0.001 | False |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | 0.018 | False |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | 0.002 | False |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | 0.004 | False |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | 0.004 | False |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | 0.000 | False |
| `realmix_03_pain_washing_machine_10db.wav` | pain | 0.006 | False |
| `realmix_04_burp_footsteps_8db.wav` | burp | 0.002 | False |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | 0.002 | False |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | 0.001 | False |

The specialist is connected to production only if both external pain mixtures are detected without unsafe non-pain overrides.
