# Public cry-candidate audit

No audio was played. This audit read waveform samples and computed
metadata, hashes, and acoustic fingerprints only.

## Baidu AI Studio Baby_Crying dataset 84370

Source: https://aistudio.baidu.com/datasetdetail/84370  
License: not stated

| Item | Count |
|---|---:|
| Recordings | 1,146 |
| Class: <unlabeled> | 228 |
| Class: awake | 160 |
| Class: diaper | 134 |
| Class: hug | 160 |
| Class: hungry | 160 |
| Class: sleepy | 144 |
| Class: uncomfortable | 160 |
| Internal byte duplicate files | 36 |
| Internal PCM duplicate files | 36 |
| Exact filename matches to training cache | 454 |
| Exact training-cache byte matches | 454 |
| Exact training-cache PCM matches | 454 |
| Highest training-cache fingerprint | 1.000000 |

No license file, README, source list, or grouping metadata was present in the downloaded archive; no explicit reuse license was found in the public page metadata inspected.

No infant, app instance, recording session, source, or content key is supplied.

Decision: **Reuse rights, upstream provenance, and infant/session groups are unverified. The unlabeled test split also cannot measure cause accuracy.**

## DeepInfant public repository Data directory

Source: https://github.com/skytells-research/DeepInfant  
License: Apache-2.0

| Item | Count |
|---|---:|
| Recordings | 1,054 |
| Class: belly_pain | 32 |
| Class: burping | 26 |
| Class: cold_hot | 7 |
| Class: discomfort | 57 |
| Class: hungry | 764 |
| Class: lonely | 11 |
| Class: scared | 20 |
| Class: tired | 52 |
| Class: unknown | 85 |
| Internal byte duplicate files | 862 |
| Internal PCM duplicate files | 874 |
| Exact filename matches to training cache | 945 |
| Exact training-cache byte matches | 487 |
| Exact training-cache PCM matches | 487 |
| Highest training-cache fingerprint | 1.000001 |

The repository includes an Apache-2.0 LICENSE file. The README separately says V2 combines private and published datasets, so the repository license does not establish that every bundled recording is independent.

An app-instance UUID can group repeated submissions, but it is not necessarily a unique infant ID.

Decision: **The bundled data materially overlaps the current training corpus by filename and audio content. It cannot be treated as a newly independent population.**

## CryClass public repository recordings

Source: https://github.com/ThomasAbdAlKarim/CryClass  
License: not stated

| Item | Count |
|---|---:|
| Recordings | 786 |
| Class: Hungry | 498 |
| Class: Pain | 128 |
| Class: Uncomfortable | 160 |
| Internal byte duplicate files | 0 |
| Internal PCM duplicate files | 0 |
| Exact filename matches to training cache | 0 |
| Exact training-cache byte matches | 0 |
| Exact training-cache PCM matches | 0 |
| Highest training-cache fingerprint | 0.983470 |

No license file was present in the repository. The README lists donateacry-corpus, Chillanto, YouTube, and personal recordings as sources.

No infant, source, session, content hash, date, or upstream filename is supplied.

Decision: **There is no license, no source-to-file mapping, and no infant/session grouping. The documented sources also overlap known training corpora.**

## Cross-candidate conclusion

None of the three candidates is eligible for independent training.
Baidu 84370 lacks license, provenance, and grouping metadata;
DeepInfant materially reuses the current corpus; CryClass has no
license and mixes several documented upstream sources without file
or session mapping. Production model selection remains unchanged.
