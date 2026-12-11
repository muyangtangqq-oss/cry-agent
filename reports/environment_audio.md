# Synthetic household-environment audio test

Generated: 2026-12-11T18:18:29

No audio was played. Deterministic synthetic beds and a local ESC-50 field-recording subset were combined with real Donate-a-Cry recordings for the mixture cases.

## Summary

- Environment clips rejected by the cry gate: 14/16
- Cry mixtures admitted by the cry gate: 10/12
- Correct cause among admitted mixtures: 3/10
- Correct cause for original cry sources: 6/12
- Cause prediction changed by environmental mixture: 5/12
- Final local pipeline cause correct for cry mixtures: 3/12
- Environment clips ending as unknown: 16/16
- Environment clips still receiving a concrete cause: 0/16
- OOD flagged: 7/28

Clips admitted by the low-threshold Cry Gate but caught by the audio-only cause certainty gate: `realenv_06_door_wood_creaks.wav`, `realenv_07_footsteps.wav`

## Results

| File | Expected | Gate | Cry p | Non-cry p | Mixed prediction | Source baseline | Final local | OOD |
|---|---|---:|---:|---:|---|---|---|---:|
| `env_01_quiet_nursery.wav` | non-cry | reject | 0.016 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_02_air_conditioner.wav` | non-cry | reject | 0.002 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_03_ceiling_fan.wav` | non-cry | reject | 0.340 | 0.921 | unknown (0.000) | — | unknown (0.100) | — |
| `env_04_white_noise_machine.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_05_tv_murmur.wav` | non-cry | reject | 0.368 | 0.817 | unknown (0.000) | — | unknown (0.100) | — |
| `env_06_door_close.wav` | non-cry | reject | 0.032 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_07_plastic_wrapper.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `env_08_wooden_footsteps.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `mix_01_hungry_quiet_nursery_20db.wav` | hungry | admit | 0.935 | 0.316 | hungry (0.401) | hungry | hungry (0.617) | yes |
| `mix_02_sleepy_air_conditioner_15db.wav` | sleepy | admit | 0.986 | 0.261 | hungry (0.971) | hungry | hungry (0.950) | no |
| `mix_03_pain_ceiling_fan_10db.wav` | pain | admit | 0.986 | 0.314 | hungry (0.716) | pain | hungry (0.827) | no |
| `mix_04_burp_plastic_wrapper_10db.wav` | burp | admit | 0.637 | 0.197 | sleepy (0.559) | hungry | unknown (0.100) | yes |
| `mix_05_discomfort_tv_murmur_8db.wav` | discomfort | admit | 0.928 | 0.249 | hungry (0.821) | hungry | hungry (0.897) | no |
| `mix_06_hungry_air_conditioner_5db.wav` | hungry | admit | 0.506 | 0.532 | hungry (0.516) | hungry | hungry (0.694) | yes |
| `realenv_01_vacuum_cleaner.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_02_washing_machine.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_03_rain.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_04_clock_tick.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_05_keyboard_typing.wav` | non-cry | reject | 0.000 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realenv_06_door_wood_creaks.wav` | non-cry | admit | 0.459 | 0.34 | sleepy (0.417) | — | unknown (0.100) | yes |
| `realenv_07_footsteps.wav` | non-cry | admit | 0.097 | 0.432 | hungry (0.549) | — | unknown (0.100) | no |
| `realenv_08_laughing.wav` | non-cry | reject | 0.004 | — | unknown (0.000) | — | unknown (0.100) | — |
| `realmix_01_hungry_vacuum_cleaner_10db.wav` | hungry | admit | 0.357 | 0.466 | sleepy (0.421) | hungry | unknown (0.100) | yes |
| `realmix_02_sleepy_rain_8db.wav` | sleepy | reject | 0.005 | — | unknown (0.000) | hungry | unknown (0.100) | — |
| `realmix_03_pain_washing_machine_10db.wav` | pain | reject | 0.559 | 0.609 | unknown (0.000) | pain | unknown (0.100) | — |
| `realmix_04_burp_footsteps_8db.wav` | burp | admit | 0.990 | 0.083 | hungry (0.494) | hungry | hungry (0.679) | no |
| `realmix_05_discomfort_laughing_8db.wav` | discomfort | admit | 0.905 | 0.086 | hungry (0.649) | hungry | hungry (0.783) | yes |
| `realmix_06_hungry_door_wood_creaks_8db.wav` | hungry | admit | 0.796 | 0.167 | hungry (0.400) | hungry | hungry (0.617) | yes |

## Interpretation

These files test robustness to specific synthetic household disturbances; they are not a substitute for recordings from real homes. A mixture changing the predicted cause points to a scenario worth collecting and labelling during the family pilot.
