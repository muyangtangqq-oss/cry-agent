# Fauchon perceived-pain stress test

No audio was played. The classifier reads waveform samples only.

This is not clinical validation. Fauchon provides adult judgments of
pain expression for pitch-resynthesized cries. The 80 stimuli are
aggregated into 40 infant-context groups before scoring.

| Model | Evaluation | AUC | Balanced accuracy | Precision | Recall |
|---|---|---:|---:|---:|---:|
| models primary | Vaccine vs bath context | 0.55 | 52.5% | 55.6% | 25.0% |
| models noise robust | Vaccine vs bath context | 0.55 | 50.0% | 0.0% | 0.0% |
| models primary | Adult rating >= 2 vs < 2 | 0.61 | 59.9% | 66.7% | 33.3% |
| models noise robust | Adult rating >= 2 vs < 2 | 0.71 | 50.0% | 0.0% | 0.0% |
| models_noise_robust_pain_v3_capped4_painanchor100_pain5x_wash5x primary | Vaccine vs bath context | 0.52 | 50.0% | 0.0% | 0.0% |
| models_noise_robust_pain_v3_capped4_painanchor100_pain5x_wash5x primary | Adult rating >= 2 vs < 2 | 0.72 | 50.0% | 0.0% | 0.0% |

| Model | Path | Bath false-pain | Vaccine pain | Rating Spearman | Pitch delta |
|---|---|---:|---:|---:|---:|
| models | primary | 20.0% | 25.0% | 0.291 | 0.217 |
| models | noise robust | 0.0% | 0.0% | 0.364 | 0.061 |
| models_noise_robust_pain_v3_capped4_painanchor100_pain5x_wash5x | primary | 0.0% | 0.0% | 0.356 | 0.060 |

The dataset can diagnose domain sensitivity and pitch stability.
It cannot establish clinical pain accuracy and must not be used as
a production promotion gate or as 80 independent labeled samples.
