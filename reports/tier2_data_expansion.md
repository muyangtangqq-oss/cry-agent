# InfantCry-DBL Tier-2 expansion

Generated: 2026-12-10

No audio was played. This expansion uses the previously unused local
`InfantCry-DBL` Tier-2 recordings as auxiliary domain data.

## Deduplication and composition

- Tier-2 source files: 1,214
- SHA-256 duplicates against the core cache or earlier Tier-2 files: 212
- Net new recordings: 1,002
- Net new feature segments: 1,235
- Final challenge-disjoint clean segments: 6,261 from 2,145 recordings

| Cause | Before | After | Change |
|---|---:|---:|---:|
| burp | 175 | 389 | +214 |
| discomfort | 339 | 429 | +90 |
| hungry | 3,713 | 3,891 | +178 |
| lonely | 36 | 36 | 0 |
| pain | 294 | 401 | +107 |
| sleepy | 445 | 1,091 | +646 |
| startle | 12 | 12 | 0 |
| temperature | 12 | 12 | 0 |

The expansion rebuilds 4,900 training mixtures across 3--15 dB and 2,145
independent fold-3 validation mixtures. The final selected mode is
`noise_aug_clean2`. Core-origin pain rows receive a 2x final-fit weight.

## Validation

The expanded fold-3 model reaches `63.4% / 33.2%` accuracy / balanced
accuracy, with pain recall increasing from about `35.9%` to `44.0%`.
The noise-model direct fold-1 challenge remains `5/12`; no improvement
or regression was observed there. This is not an end-to-end external result:
until the 2026-12-11 source-disjoint retrain, the primary classifier and
gates still trained on the five challenge source recordings. See
`reports/environment_audio.md` for the retrained `3/12` result.

| Low-SNR strategy | 3 dB | 5 dB | 8 dB | 10 dB | Overall |
|---|---:|---:|---:|---:|---:|
| Core data | 27.5% | 30.2% | 34.1% | 33.5% | 31.3% |
| Core + Tier-2 | 31.3% | 40.7% | 42.3% | 41.2% | 38.9% |
| Core + Tier-2, core pain 2x | 37.4% | 44.5% | 46.2% | 45.6% | 43.4% |

## Label limitation

All Tier-2 rows have `source_confirmed=FALSE`; 746 source rows were marked
`unknown` in the corpus metadata. `eairh` is defined by the corpus as
lower-wind or abdominal discomfort rather than verified sharp pain. The
existing taxonomy maps `eairh` to pain, so this data provides acoustic
coverage for the pain rubric but is not clinical confirmation that a cause
was pain.

Production output remains a low-trust suggestion. It must not be presented
as diagnosis or used as the sole basis for intervention.
