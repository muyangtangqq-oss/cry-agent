# Real-pain source audit

No audio was played. The candidate source is
`mennaahmed23/baby-cry-sense-dataset` (CC BY-SA 4.0).

| Item | Count |
|---|---:|
| Base recordings | 2,150 |
| New deduplicated recordings | 98 |
| New burp recordings | 28 |
| New discomfort recordings | 3 |
| New lonely recordings | 10 |
| New pain recordings | 41 |
| New sleepy recordings | 4 |
| New startle recordings | 5 |
| New temperature recordings | 7 |

Duplicate controls:

- `duplicate_bytes`: 917
- `generated_or_copy`: 24
- `non_wav`: 87

The source states that these are categorized real infant recordings
and provides CC BY-SA 4.0 metadata. Its `belly pain` label is not a
clinical pain confirmation. The package also contains the complete
Donate-a-Cry corpus; all exact byte and decoded-PCM duplicates are
removed before feature extraction. This data may be used in an
auxiliary experiment, but must not be described as clinically
verified pain or used as proof of diagnosis.
