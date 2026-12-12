# Independent external corpus access plan

Status: 2026-12-12. No audio was played and no new raw audio was written to
this repository.

## Bottom line

No new openly licensed, cause-labelled infant cry corpus is currently
available. ENESBabyCries is the only cause-labelled independent audio already
present locally, but its OSF node declares no raw-audio license. Treat ENES as
a private, non-redistributed frozen benchmark only, not as training data and
not as a public reuse grant.

Every new cause or clinical-pain route still requires a data request,
membership, or signed agreement from the user.

## Source actions

| Source | Labels and grouping | Access status | Action | Value |
|---|---|---|---|---|
| ENESBabyCries | Loneliness / hunger / discomfort; 24 infants, 674 sessions, 39,201 primary clips | Local; OSF `ru7na`, no node license | Internal frozen benchmark only; request written permission before reuse | Cause generalisation |
| USF-MNPAD-I | NIPS / N-PASS clinical pain; 58 neonates, 45 with behavioural audio | Signed research agreement | Email PI and sign agreement; request audio-only subset | Highest clinical value |
| deBarbaroFussCry | Cry / fuss / non-distress; 21 participants, 174 recordings | TalkBank HomeBank membership | Apply, provide human-subjects certificate, complete phone review, sign DUA | False-trigger / graded distress |
| GIVE full database | Positive / neutral / negative valence; 30 speakers | Academic request to CISA | Request full database; still no cause labels | Speaker/vocal-type stress |
| Ubenwa CryCeleb2023 | Speaker identity and period; no cause | Gated Hugging Face; CC BY-NC-ND 4.0 | Accept noncommercial/no-derivatives gate if useful | Speaker-domain stress only |
| SPLAN / SPLANN | Hunger, pain, eructation, colic and others; hospital recordings | No public download | Contact SPEED lab for referral | Cause + pain, speculative |
| CRIED | Fussing / crying / positive; 20 infants, 7 sessions | Challenge EULA, closed | Contact data owner | Vocalisation-state stress |
| NTU / Baby2020 / Baby Chillanto | Hunger, sleep, discomfort / pain subsets | No public audio found | Author outreach only | Clinical/pain leads |

## ENES local provenance

- Audio root: `~/cry-agent-data/enes/audio_cries_extracted/00_pooled_separate/`
- 78,094 WAV files; 2.3 GB; all 44,605 metadata events and all 39,201 primary
  cause clips are present.
- Archive sizes and SHA-256 values are verified in
  `reports/enes_independent_cause_audit.json` (`archives` section):
  `data.zip`, `scripts.zip`, `audio_A_bouts.zip`, and `audio_B_cries.zip`.
- Frozen result is in `reports/enes_independent_cause_audit.md`: candidate v2
  7.59%, production SVC 25.57%, majority baseline 39.82%. Do not tune on ENES
  and then call the same split external.

## Recommended order

1. ENES: keep the existing frozen result; no new access effort.
2. USF-MNPAD-I: request the smallest de-identified audio-only subset with
   subject, session, procedure, and NIPS/N-PASS labels.
3. deBarbaroFussCry: apply for HomeBank access for false-trigger and
   fuss/cry/non-distress evaluation.
4. GIVE full database: request academic access for speaker-grouped
   vocal-type stress; do not describe it as a cause or pain cohort.
5. CryCeleb: only if a speaker-grouped cry-domain stress set is still needed
   under its noncommercial/no-derivatives terms.

## MNPAD request template

```text
Subject: Request for USF-MNPAD-I audio subset — independent infant-pain evaluation

Dear Dr. Salekin,

I am [name], [role] at [institution]. I am evaluating an infant-cry classifier on
source-disjoint cohorts and would like to request the smallest necessary
USF-MNPAD-I subset: de-identified audio (or extracted WAV), subject/session/
procedure identifiers, and minute-level NIPS/N-PASS labels. We do not need video.

Use is non-commercial research only. We will sign the data-use/sharing agreement,
keep the data local, not redistribute it, delete it on request, and cite the
dataset paper. Please send the current forms and expected timeline.

Best regards,
[name]
[institution / lab]
[email]
```

Send to `salekin@usf.edu`, cc `yusun@usf.edu`. The current paper is
https://doi.org/10.1016/j.dib.2021.106796.

## HomeBank action

Membership: https://talkbank.org/homebank/membership.html

Email `4homebank@gmail.com` with name, title, university, address, email,
phone, research area, and department/program/specialty. Provide a
human-subjects training certificate and complete the phone review. The
deBarbaroFussCry DOI is https://doi.org/10.21415/e2cw-me19.
