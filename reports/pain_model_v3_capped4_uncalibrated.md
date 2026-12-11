# Pain-focused model evaluation

No audio was played. Clean and low-SNR final-model metrics are
descriptive because the final model has seen their source files.

Probability calibration: disabled (research ranking scores).

| Suite | Result |
|---|---:|
| External household mixtures | 4/12 |
| External pain mixtures | 1/2 |
| External pain mean probability | 41.1% |
| IFPaLVD pain recording recall | 100.0% |
| IFPaLVD pain segment recall | 100.0% |
| Low-SNR pain descriptive recall | 64.8% |

| External mixture | Expected | Predicted | Pain probability |
|---|---|---|---:|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | hungry | 4.6% |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | lonely | 0.4% |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | pain | 60.4% |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | sleepy | 5.0% |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | hungry | 2.0% |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | hungry | 1.4% |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | sleepy | 7.0% |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | lonely | 0.6% |
| `realmix_03_pain_washing_machine_10db.wav` | pain | hungry | 21.7% |
| `realmix_04_burp_footsteps_8db.wav` | burp | hungry | 4.4% |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | hungry | 1.2% |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | hungry | 32.0% |
