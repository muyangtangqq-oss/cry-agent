# Five-class pain source audit

No audio was played. The candidate source is
`rahult25/five-class-infant-cry-audio-datase` (CC BY-SA 4.0).

| Item | Count |
|---|---:|
| Base recordings | 2,269 |
| New deduplicated raw recordings | 724 |
| New discomfort recordings | 156 |
| New hungry recordings | 175 |
| New lonely recordings | 239 |
| New pain recordings | 6 |
| New sleepy recordings | 148 |

Duplicate and generated-data controls:

- `clipped_or_augmented`: 2,844
- `duplicate_bytes`: 514
- `non_wav`: 45

The `belly pain` class is an uploader-provided recording category,
not a clinician-confirmed pain event. Derived clips and augmented
copies are excluded so one raw recording is not counted repeatedly.
Exact byte and decoded-PCM duplicates are removed against every
recording already present in the training cache.
