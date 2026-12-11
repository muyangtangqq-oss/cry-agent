# Pain-data expansion audit

No audio was played. This records the additional public audio sources
reviewed on 2026-12-10.

| Source | Observed data | Decision |
|---|---|---|
| IFPaLVD | 21 pain+cry recordings from 19 cases; clinical FLACC Moderate/Severe Pain and Cry labels | Retained for research validation; original license is not declared |
| Five-Class Infant Cry Audio Dataset | 724 new recordings after deduplication; 6 uploader-labeled pain recordings | Retained with uploader-label limitation; non-pain rows downsampled in later experiments |
| Eletriby four-class dataset | 774 `physical_pain` recordings | Excluded: preprocessed copies with inherited and conflicting labels; up to 407 files are highly similar to existing recordings |
| Nivaskumarv five-class dataset | 457 WAV files, including 17 `belly_pain` files | Excluded: all 457 are exact byte duplicates of Donate-a-Cry recordings |
| Sanmitha infant-cry dataset | 890 generic `cry` or `not_cry` files | Not eligible for cause or pain training because it has no pain-specific cause label |
| UAC Butembo infant-cry dataset | About 9,000 `cry` or `non-cry` clips | Not eligible because it has no pain-specific cause label |

The only clinician-verified pain evidence remains IFPaLVD. The other
pain labels are uploader categories and cannot establish a pain
diagnosis. New sources also cannot remove the same-recording boundary
where the external two-second pain challenge is acoustically close to
recordings already labeled hungry.

## Clinical source completeness

The IFPaLVD label table names 253 video clips, including 113
Moderate/Severe Pain clips labeled Cry. The public video archive
contains 47 matching clips, of which 21 are pain+cry. The remaining 92
pain+cry labels have no corresponding video in the published archive,
so they cannot be added to training without a corrected source export.

The available 21 pain+cry clips cover 19 infant cases. The external
household pain challenge remains a separate pair of noisy versions of
one Donate-a-Cry source recording.
