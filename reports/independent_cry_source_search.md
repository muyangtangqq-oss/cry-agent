# Independent infant-audio source search

No audio was played. This audit read waveform samples and computed
metadata, hashes, and acoustic features only.

## Public GIVE examples

Source: https://osf.io/nd894
Paper: https://doi.org/10.1111/desc.70304
Raw-audio license: not stated for the OSF samples

| Item | Count |
|---|---:|
| Public example files | 36 |
| Unique speaker codes | 16 |
| Internal byte duplicate files | 0 |
| Internal PCM duplicate files | 0 |
| Exact training-cache byte matches | 0 |
| Exact training-cache PCM matches | 0 |
| Highest training-cache feature similarity | 0.801835 |

The 36 files are a balanced public slice of the validated 120-file
core set: 12 Positive, 12 Neutral, and 12 Negative clips; nine
clips from each age band; and 16 distinct speaker codes. Their
metadata contains 13 `vls`, 11 `cry`, 4 `squeal`, 3 `growl`, 3
`babble`, and 2 `laugh` source types.

The paper says duration filtering restricted stimuli to non-cry and non-laughter vocalizations, while the public sample metadata marks 11/36 as cry and 2/36 as laugh.

The source labels represent adult-perceived emotional valence.
They are not event-level cry causes or clinical pain diagnoses.
The article is CC BY, but that does not grant redistribution rights
for the separately requested raw database; the OSF project itself
does not state a raw-audio license.

Decision: **not eligible for cause/pain training or independent
evaluation, and not clean enough to serve as an independent non-cry
gate set.**

## Source board

| Source | Labels | Grouping | Public audio / license | Status |
|---|---|---|---|---|
| ENESBabyCries | Parent and stopping-action causes; the primary everyday set has loneliness, hunger, and discomfort | 44,605 cry events from 24 infants and 674 sessions; primary three-cause set has 39,201 events in 612 sessions | yes; OSF node license not declared; article CC BY 4.0 does not automatically license raw audio for redistribution | New strongest independent three-cause validation candidate. A dedicated offline audit checks the audio hashes, duplicate structure, training overlap, and frozen-model metrics. |
| deBarbaroFussCry naturalistic distress corpus | Binary cry/no-cry in the 44,129-clip predecessor and cry/fuss/non-distress in the newer daylong corpus | 21 participants; 44,129 five-second binary clips and 174 recordings with the newer ternary annotations | yes; TalkBank membership, citation, deletion, and publication notification conditions apply | Strong new independent fuss/cry/non-distress candidate for testing false-trigger behavior and graded distress. The predecessor also provides 44,129 binary five-second clips. Neither has cry-cause labels, and downloading requires the site's authenticated member flow and data-use conditions. The related HomeBank DOIs are the 2021 cry corpus `10.21415/y4j3-qg85` and the 2026 fuss/cry corpus `10.21415/e2cw-me19`; they are not an additional independent source. |
| NotunKuriBD | Binary uploader-provided birth asphyxia positive/negative | 28,104 WAV files in 18 folds; no infant, session, or upstream source key | yes; CC0 distribution metadata; upstream rights are not documented for every constituent recording | Rejected. A full offline audit found 763 exact byte/PCM files already represented in training, including all 457 Donate-a-Cry-pattern filenames and 306 other files. V1 is content-contained in the full archive, and mixed filename families show that this is a repackage. Asphyxia negative is an undefined mixture rather than a validated non-cry set. |
| Baidu baby-cry Hugging Face repackage | Folder labels for awake, diaper, hug, hungry, sleepy, and uncomfortable; the 228 test files are unlabeled | 1,146 WAV files; no infant, session, source-recording, device, or upstream URL field | yes; Apache-2.0 uploader card; upstream audio rights and provenance are unspecified | Rejected for independent evaluation and training. A full offline audit found 468 exact byte-and-PCM training overlaps among 918 labeled files, covering all 160 hungry, all 160 uncomfortable, and all 144 sleepy files. Four unlabeled test files also match training. The archive has no grouping key or documented event protocol, and twelve files use an implausible 1.6 kHz sample rate. |
| Early autism screening infant cry corpus | Clinician-confirmed ASD versus typically developing; no cry-cause or pain-event labels | 62 children aged 18-53 months, 31 ASD and 31 TD, with originally reported subject-level train/test splits | yes; CC0 1.0 | Accepted only as an independent subject-grouped domain stress set. The archive has 62 children and 550 files with zero exact training overlap; all 15 exact internal duplicate groups stay within one subject. It has no cause, non-cry, or pain-event labels, and its 18-53 month age range is far above the newborn target, so it cannot measure cause or clinical-pain accuracy. |
| Warlaumont home vocalization public slice | Event-level canonical, non-canonical non-reflexive, reflexive, and vegetative infant vocalizations plus adult utterance direction; no cry cause or clinical-pain label | 10 detached five-minute sections from 4 anonymized children; 476 infant and 783 adult annotated events | yes; CC BY 4.0 | Accepted only as an independent subject-grouped domain stress set. The verified archive has zero exact training overlap and no candidate segment reaches 0.95 feature similarity to training. It labels vocalization classes, not cry events or causes; 16 malformed ELAN ranges are excluded from duration summaries. |
| Bouchet et al. newborn cry recognition | Participant responses about own, assigned, or stranger baby; not event-level cry-cause labels | Three experiments with participant and baby IDs | no; CC0 1.0 | Rejected for audio work. The 182 KB Dryad package contains only three Excel response files and no recordings or source-to-file audio manifest. |
| Nonlinear acoustic baby-cry thermal-response stimuli | Adult facial thermal response to cry acoustic properties | 23 cry sequences and 41 adult participants; source is stated as the ENES recording database | yes; CC BY 4.0 | Not independent. The raw stimuli are derived from the ENES recording database, duplicate the same research source, and have no new event-level cause label. |
| IFPaLVD infant pain vocalization data | Clinical pre/post-procedure pain and cry labels | 21 pain-and-cry recordings with audio in the archive | yes; raw-audio reuse rights unresolved | Not independent: the current training cache already contains all 21 pain-and-cry recordings as 189 labeled segments. Keep it in grouped source-held-out training experiments only. |
| USF-MNPAD-I neonatal procedural/postoperative pain dataset | NIPS and N-PASS clinical pain scores | 58 neonates; behavioral/video-audio subset covers 45 | no; signed research agreement; no public redistribution | Strongest clinical lead. Eligible only if the user already has a legally obtained local copy under the data agreement. |
| Ubenwa five-hospital newborn cry cohort | Staff-assigned pain, hunger, and discomfort triggers in a cause subset; neurological outcomes in a separate subset | 4,312 recordings from 2,631 patients; cause subset reports 267 discomfort, 200 hunger, and 682 pain recordings | no; labeled set used under license and not publicly available | Excellent future external-validation cohort, but no public download or reuse grant. Do not request access without explicit user authorization. |
| BABYCRY-UJM-AXA | Automatically detected cry sequences plus anthropometric, pregnancy, and delivery metadata | 107,312 cry sequences from 1,000 newborns with baby IDs | yes; CC BY 4.0 | Independent grouped cry-domain stress candidate for adaptive pretraining or robustness tests. It has no pain-event or cry-cause labels. A remote content audit found 260 exact CRC duplicate groups: 151 same-baby pairs separated by exactly 151 sequence numbers and 109 cross-baby pairs. It had zero exact filename overlap with the current training cache. |
| Lindova et al. infant eliciting-situation recordings | Pain, isolation, demand for food, play, reunion, and after feeding | 19 infants aged 5-10 months | no; CC0 metadata archive | The Dryad archive contains only two Excel metadata/rating files and no recordings, so it cannot enter audio training or evaluation. |
| ChatterBaby pain/hunger/fussy corpus | Pain, hunger, and fussy states; parent-reported colic | 691 infants in the primary pain/hunger/fussy cohort | no; no public dataset artifact or reuse grant located | App-collected recordings are described in the paper but no public audio package, source-to-file manifest, or license was found. |
| owlgebra-ai/babycry | Positive versus distress valence | Per-clip Donate-a-Cry speaker IDs; ReCANVo speakers are ages 6-23 rather than infants | yes; dataset card license; source corpus terms still apply | Merges ReCANVo, existing Donate-a-Cry, and ESC-50. It has no cry-cause labels, includes non-infant speakers, and its Donate-a-Cry IDs do not establish true infant grouping. |
| AxonData infant cry detection dataset | Cry versus non-cry detection | No verified infant/session mapping in the public sample | yes; CC BY public sample; paid full version | The public sample supports cry detection only. It has no cause labels or visible infant grouping, so it cannot support an independent cause or pain evaluation. |
| Kaggle TinyTalks infant cry reasons | Three advertised cry-reason classes | No reliable infant/session mapping | yes; Kaggle-derived dataset terms; upstream provenance mixed | The file listing contains existing donateacry__ recordings and train/test folders with likely leakage. It is not new independent data. |
| Kaggle four-class infant cry dataset | Four advertised cry/classification classes | No reliable infant/session mapping | yes; CC BY-NC-SA-like terms; upstream provenance mixed | Derived from Donate-a-Cry and other Kaggle data. The noncommercial license and lack of reliable speaker grouping rule it out for this production research path. |
| Kaggle UAC Butembo infant cry dataset | Cry versus non-cry detection | No reliable independent infant/session mapping | yes; Kaggle-derived dataset terms; upstream provenance mixed | Explicitly mixes Donate-a-Cry, ICSD, Sanmitha, and other Kaggle sources. It overlaps known training data and is detection-only. |
| Listener Classification Stimuli | Vocal type labels including vowel, growl, squeal, raspberry, whisper, laugh, and cry | 10 infants aged 4-12 months | yes; CC BY 4.0 | Potential independent non-cause or vocal-type stress set. The OpenAlex/OAI record exposes 237 WAV links even though the Figshare download endpoint returns WAF/403. Labels are vocal types and the file-to-infant grouping remains unclear, so deduplication cannot yet qualify it for evaluation. |
| Dryad caregiver-infant naturalistic recordings | Caregiver response and infant arousal; no cry-cause label | Naturalistic caregiver-infant recordings | yes; CC0 1.0 | A possible domain-shift or arousal stress source, but it has no event-level cause or clinical pain labels and has not been downloaded or duplicate-audited. |
| PANDIA public subset | Face-derived features and model split labels | No verified infant/session IDs in the public subset | no; public record; does not supply raw audio | The public subset has 3,360 adult or synthetic/processed samples, no audio, and no usable event grouping. |
| ICSD / MMSP infant cry detection dataset | Cry versus non-cry detection | No reliable infant/session mapping | yes; mixed upstream sources; provenance unresolved | Mixed CryCeleb, iFLYTEK, VoxCeleb, ESC-50, Cat Meowing, and DASEE sources; detection only and unusable for independent cause or pain labels. |
| SICCD three-class infant-cry archive | Uploader-provided Need Attention, Physical Pains, and Scared | 2,248 recordings with train/validation/test split but no infant, session, upstream-source, or source-hash field | yes; CC BY 4.0 | Rejected for independent evidence. There is no grouping key and no upstream mapping. Acoustic fingerprinting found 352 files at similarity >=0.95 against training and six at >=0.999. |
| Fauchon pain-expression stimuli | Adult-perceived pain expression, not clinical diagnosis | 80 resynthesized stimuli from 40 infant-context groups | yes; public research package with reported reuse terms | Keep as exploratory external evidence only. Resynthesized adult-rated cues do not equal event-level clinical pain. |
| Web-video cry typology corpus | Vaccination, discomfort, fussiness, colic, hunger, birth, sleepiness, overstimulation, other pain | 256 public web videos; 226 validated cases | no; paper CC BY; source media not redistributed | Public URLs do not establish reusable audio rights or stable source-to-file provenance. |

## Conclusion

ENESBabyCries is the strongest newly found independent three-cause validation source, subject to its raw-audio license. Its dedicated audit found zero exact overlap with training but also exposed a major generalization gap: candidate v2 scored 7.59%, the existing production SVC 25.57%, and the majority baseline 39.82%. IFPaLVD is not independent because it is already represented in the training cache. USF-MNPAD-I and the Ubenwa trigger subset remain stronger clinical validation leads but are access-controlled. deBarbaroFussCry is the strongest new independent fuss/cry/non-distress candidate for false-trigger testing, pending authenticated access. BABYCRY-UJM-AXA has substantial duplicate structure and is only a detection/domain-stress source. NotunKuriBD is rejected as a repackaged collection with 763 exact training overlaps, no infant/session grouping, and an undefined negative class. The Hugging Face Baidu repackage is also rejected: 468 of its 918 labeled files are exact training-cache copies, including all hungry, uncomfortable, and sleepy samples, and it has no infant/session key. The early-autism corpus is accepted only as a subject-grouped domain stress set: it has zero exact training overlap and its internal duplicates remain within subjects, but it has no cause or clinical-pain event labels. The public Warlaumont home-vocalization slice is accepted only as another subject-grouped non-cause stress set: its labels cover vocalization types and adult utterance direction, not cry cause or pain.

Production models and false-pain operating thresholds were not
changed. No raw audio was written to this repository.
