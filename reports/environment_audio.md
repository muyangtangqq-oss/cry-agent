# Synthetic household-environment audio test

Generated: 2026-12-11T17:50:11

No audio was played. Deterministic synthetic beds and a local ESC-50 field-recording subset were combined with real Donate-a-Cry recordings for the mixture cases.

## Summary

- Environment clips rejected by the cry gate: 14/16
- Cry mixtures admitted by the cry gate: 11/12
- Correct cause among admitted mixtures: 3/11
- Correct cause for original cry sources: 6/12
- Cause prediction changed by environmental mixture: 5/12
- Final local pipeline cause correct for cry mixtures: 2/12
- Environment clips ending as unknown: 16/16
- Environment clips still receiving a concrete cause: 0/16
- OOD flagged: 8/28

Clips admitted by the low-threshold Cry Gate but caught by the audio-only cause certainty gate: `realenv_06_door_wood_creaks.wav`, `realenv_07_footsteps.wav`

## Results

| File | Expected | Gate | Cry p | Non-cry p | Mixed prediction | Source baseline | Final local | OOD |
|---|---|---:|---:|---:|---|---|---|---:|
| `env_01_quiet_nursery.wav` | non-cry | reject | 0.027 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_02_air_conditioner.wav` | non-cry | reject | 0.003 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_03_ceiling_fan.wav` | non-cry | reject | 0.383 | 0.933 | unknown (0.000) | — | unknown (0.100) | — |
| `env_04_white_noise_machine.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_05_tv_murmur.wav` | non-cry | reject | 0.438 | 0.816 | unknown (0.000) | — | unknown (0.100) | — |
| `env_06_door_close.wav` | non-cry | reject | 0.050 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_07_plastic_wrapper.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_08_wooden_footsteps.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | admit | 0.943 | 0.297 | hungry (0.401) | hungry | hungry (0.617) | yes |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | admit | 0.989 | 0.264 | hungry (0.971) | hungry | hungry (0.950) | no |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | admit | 0.988 | 0.271 | hungry (0.716) | pain | hungry (0.827) | no |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | admit | 0.630 | 0.187 | sleepy (0.559) | hungry | unknown (0.100) | yes |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | admit | 0.938 | 0.231 | hungry (0.821) | hungry | hungry (0.897) | no |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | admit | 0.516 | 0.486 | hungry (0.516) | hungry | hungry (0.694) | yes |
| `realenv_01_vacuum_cleaner.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_02_washing_machine.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_03_rain.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_04_clock_tick.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_05_keyboard_typing.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_06_door_wood_creaks.wav` | non-cry | admit | 0.257 | 0.389 | sleepy (0.417) | — | unknown (0.100) | yes |
| `realenv_07_footsteps.wav` | non-cry | admit | 0.093 | 0.446 | hungry (0.549) | — | unknown (0.100) | no |
| `realenv_08_laughing.wav` | non-cry | reject | 0.004 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | admit | 0.331 | 0.498 | sleepy (0.421) | hungry | unknown (0.100) | yes |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | reject | 0.005 | — | unknown (0.000) | hungry | unknown (0.100) | — |
| `realmix_03_pain_washing_machine_10db.wav` | pain | admit | 0.645 | 0.595 | hungry (0.548) | pain | hungry (0.715) | yes |
| `realmix_04_burp_footsteps_8db.wav` | burp | admit | 0.989 | 0.076 | hungry (0.494) | hungry | hungry (0.679) | no |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | admit | 0.907 | 0.074 | hungry (0.649) | hungry | hungry (0.783) | yes |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | admit | 0.706 | 0.151 | hungry (0.400) | hungry | unknown (0.100) | yes |

## Interpretation

These files test robustness to specific synthetic household disturbances; they are not a substitute for recordings from real homes. A mixture changing the predicted cause points to a scenario worth collecting and labelling during the family pilot.
