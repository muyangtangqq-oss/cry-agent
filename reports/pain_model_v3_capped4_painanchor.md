# Pain-focused model evaluation

No audio was played. Clean and low-SNR final-model metrics are
descriptive because the final model has seen their source files.

Probability calibration: disabled (research ranking scores).

| Suite | Result |
|---|---:|
| External household mixtures | 5/12 |
| External pain mixtures | 1/2 |
| External pain mean probability | 38.2% |
| IFPaLVD pain recording recall | 100.0% |
| IFPaLVD pain segment recall | 100.0% |
| Low-SNR pain descriptive recall | 69.6% |

| External mixture | Expected | Predicted | Pain probability |
|---|---|---|---:|
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | hungry | 5.9% |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | lonely | 0.4% |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | pain | 50.8% |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | sleepy | 6.1% |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | hungry | 3.7% |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | hungry | 3.2% |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | hungry | 6.5% |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | lonely | 1.9% |
| `realmix_03_pain_washing_machine_10db.wav` | pain | hungry | 25.6% |
| `realmix_04_burp_footsteps_8db.wav` | burp | hungry | 9.7% |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | hungry | 1.6% |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | hungry | 30.2% |
