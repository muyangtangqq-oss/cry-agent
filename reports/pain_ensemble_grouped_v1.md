# Recording-grouped pain ensemble

No audio was played. Every fold holds out full recording files;
IFPaLVD recordings are grouped by infant case. Fold-3 noise is
evaluated only on files absent from that fold's training set.

| Variant | Clean clinical | Noisy clinical | Background pain | Background false pain | Background balanced |
|---|---:|---:|---:|---:|---:|
| `painanchor100_pain5x` | 100.0% | 76.2% | 99.0% | 1.8% | 91.7% |
| `painanchor100_pain3x` | 100.0% | 61.9% | 98.0% | 1.9% | 91.7% |
| `painanchor100` | 100.0% | 66.7% | 93.9% | 1.1% | 91.6% |
| `painanchor75` | 100.0% | 66.7% | 93.9% | 1.6% | 90.3% |
| `painanchor50` | 100.0% | 81.0% | 91.8% | 1.8% | 87.7% |
| `painanchor25` | 100.0% | 76.2% | 94.9% | 2.8% | 84.5% |
| `painanchor10` | 100.0% | 81.0% | 91.8% | 4.8% | 79.7% |
| `painanchor100_pain5x_wash5x` | 100.0% | 71.4% | 99.0% | 1.8% | 91.6% |
| `union` | 100.0% | 81.0% | 94.9% | 5.1% | 80.0% |
