# IFPaLVD pain source audit

No audio was played. Audio tracks were decoded locally with ffmpeg.

IFPaLVD is an infant video dataset with FLACC pain grading and
cry/no-cry labels. This experiment includes only recordings labeled
Moderate/Severe Pain **and** Cry.

| Item | Count |
|---|---:|
| Pain+cry recordings | 21 |
| Distinct case groups | 19 |
| Added 2-second segments | 189 |
| Moderate Pain | 8 |
| Severe Pain | 13 |

## Public archive completeness

The published label table contains 253 clip entries, including 113
Moderate/Severe Pain clips labeled Cry. The Figshare archive available
here contains 47 matching video clips. Only 21 of the 113 labeled pain
cries have a corresponding video, so no additional clinically labeled
pain recordings can be extracted from this archive.

| Availability check | Count |
|---|---:|
| Label-table clip entries | 253 |
| Video clips in the public archive | 47 |
| Label entries with a matching video | 47 |
| Pain+cry label entries | 113 |
| Pain+cry entries with a usable video | 21 |
| Pain+cry entries missing a video | 92 |
| Cases represented by usable pain+cry videos | 19 |
| Cases with unavailable pain+cry labels | 18 |

Source records:

- Videos: https://doi.org/10.6084/m9.figshare.17913911.v1
- Labels: https://doi.org/10.6084/m9.figshare.16910299.v1

The original Figshare metadata has no declared license value.
This source is therefore retained in the research experiment and
must not be promoted to production unless usage rights are confirmed.
Validation groups whole case IDs, preventing pre/post clips from the
same infant from crossing train and test folds.
