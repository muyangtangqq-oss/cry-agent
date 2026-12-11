# NotunKuriBD source audit

No audio was played. ZIP entries were CRC-checked and decoded only
for byte hashes, decoded-PCM hashes, and metadata inventory.

- DOI: https://doi.org/10.7910/DVN/A24KZU
- Distribution license: CC0
- Labels: binary `Asphyxia (Positive)` and `Asphyxia (Negative)`
- Grouping keys: none

## Inventory and overlap

| Item | V1 | Full archive |
|---|---:|---:|
| WAV entries | 3,220 | 28,104 |
| Asphyxia positive | — | 1,561 |
| Asphyxia negative | — | 26,543 |
| Internal byte duplicates | 0 | 0 |
| Internal decoded-PCM duplicates | 0 | 0 |
| Exact training byte matches | 474 | 763 |
| Exact training PCM matches | 474 | 763 |
| Filename matches to training | — | 457 |
| Exact byte matches to V1 | — | 3,220 |
| Exact PCM matches to V1 | — | 3,220 |

V1 has 457 filenames using a Donate-a-Cry-style
pattern and 52 filenames explicitly marked
`niño/niña sordo`. The full archive has 457 Donate-a-Cry-pattern files and 52 Spanish `sordo` files.

## Fold composition

| Fold | Positive | Negative | Files | Training byte matches |
|---:|---:|---:|---:|---:|
| 1 | 340 | 0 | 340 | 0 |
| 2 | 0 | 507 | 507 | 0 |
| 3 | 0 | 350 | 350 | 0 |
| 4 | 0 | 192 | 192 | 0 |
| 5 | 6 | 0 | 6 | 0 |
| 6 | 6 | 0 | 6 | 0 |
| 7 | 0 | 21 | 21 | 0 |
| 8 | 0 | 21 | 21 | 0 |
| 9 | 0 | 52 | 52 | 0 |
| 10 | 0 | 34 | 34 | 0 |
| 11 | 0 | 25 | 25 | 0 |
| 12 | 0 | 1,557 | 1,557 | 16 |
| 13 | 57 | 0 | 57 | 2 |
| 14 | 0 | 5,976 | 5,976 | 10 |
| 15 | 313 | 0 | 313 | 0 |
| 16 | 0 | 17,351 | 17,351 | 263 |
| 17 | 839 | 0 | 839 | 15 |
| 18 | 0 | 457 | 457 | 457 |

## Filename families

| Family | All files | Positive |
|---|---:|---:|
| anonymous_BD_sequence | 6,289 | 313 |
| date_named | 27 | 6 |
| donate_a_cry_pattern | 457 | 0 |
| other | 19,804 | 896 |
| simple_numeric | 86 | 6 |
| spanish_niño_sordo | 52 | 0 |
| ten_digit_numeric | 1,389 | 340 |

These filename families are descriptive only. The package does not
provide an authoritative upstream mapping.

## Decision

NotunKuriBD is rejected as independent cause or pain validation data
and as training data. It is a merged collection: V1 already contains
hundreds of exact recordings from the current training cache, the
full archive inherits those files, and several unrelated filename
families are mixed into one binary class.

The `Asphyxia (Negative)` class is an undefined mixture, not a
validated non-pain condition. There is also no infant or session key
for grouped evaluation. The production false-pain threshold remains
unchanged.

V1 is fully contained in the full archive at the content level:
3,220 of 3,220 V1 files have an exact byte
match and 3,220 have an exact decoded-PCM match. No raw
audio was written to this repository.
