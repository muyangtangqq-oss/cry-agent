# DynamicSuperb infant-cry parquet source audit

No audio was played. The audit decoded CAF/IMA4 bytes offline to PCM
and computed hashes and model features only.

Source: https://huggingface.co/datasets/DynamicSuperb/Infant_Crying_Classification_Dataset

| Item | Result |
|---|---:|
| Embedded recordings | 414 |
| Labeled cause recordings | 354 |
| `don't know` recordings | 60 |
| Seven-second feature segments | 2,439 |
| Internal byte duplicate files | 2 |
| Internal PCM duplicate files | 2 |
| Exact training byte matches | 0 |
| Exact training PCM matches | 353 |
| Segments >= 0.999 nearest training feature | 2,079 |
| Segments >= 0.99 nearest training feature | 2,079 |
| Highest training similarity | 1.000000 |

The source is not independent. The active training cache already
contains 354
DynamicSuperb recordings with 2,079 feature segments under source
`dynamic`. The parquet has exactly 354 rows after removing 60
`don't know` samples, matching that cached recording count across the
same label mapping (`belly pain` to `pain`, `tired` to `sleepy`,
`needs burping` to `burp`, and so on).

The CAF container is lossily encoded, so byte and raw-PCM equality
cannot be expected. The label/source correspondence plus acoustic
feature comparisons establish that this is a redistribution of the
same DynamicSuperb family rather than a new cohort.

The mirror does not publish a license, upstream file manifest, infant
or session grouping, event protocol, or clinical pain rating.
`belly pain` is an everyday-state class, not a validated clinical
pain outcome.

Decision: **rejected as new independent data and not eligible for
cause or pain evaluation.** It was not added to training or used to
tune the production model or false-pain threshold.
