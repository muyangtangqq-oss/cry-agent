# Eletriby physical-pain source audit

No audio was played. The candidate source is
`karimeletriby/infant-cry-classification-4-classes`, class
`physical_pain` (774 WAV files, CC BY-NC-SA 4.0).

The archive states that it combines three public corpora and applies
cross-dataset deduplication, resampling, high-pass filtering, voice
activity trimming, and loudness normalization. I therefore compared
the cleaned files with all 2,993 recordings in the current cache using
MFCC and log-mel mean/variance fingerprints.

| Fingerprint similarity | Candidate pain files |
|---:|---:|
| at least 0.999 | 12 |
| at least 0.995 | 55 |
| at least 0.990 | 86 |
| at least 0.980 | 123 |
| at least 0.950 | 254 |
| at least 0.900 | 407 |

The highest matches include pairs with similarity 0.9996 or greater.
Several of those candidates are labeled `physical_pain`, while the
existing copy of the same acoustic recording is labeled `hungry` in
Donate-a-Cry. One candidate at 0.9998 is the same acoustic material as
an existing Donate-a-Cry hungry recording, while its source file has
been placed in the Eletriby pain class.

This is evidence of source reuse and conflicting inherited labels. The
source does not provide clinical pain confirmation, and adding it would
teach the model to treat existing hungry and pain recordings as the
same class. It is excluded from the pain-anchor experiment.
