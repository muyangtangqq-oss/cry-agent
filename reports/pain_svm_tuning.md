# Pain SVM regularization tuning

No audio was played. Model selection uses grouped fold-3 validation and the dedicated low-SNR pain bank only.

| C | 3 dB | 5 dB | 8 dB | 10 dB | Low-SNR | Validation pain | False pain | Validation balanced |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 43.4% | 45.6% | 49.5% | 52.2% | 47.7% | 50.0% | 7.6% | 31.8% |
| 0.5 | 41.8% | 44.0% | 48.4% | 51.1% | 46.3% | 48.4% | 6.1% | 32.4% |
| 1.0 | 38.5% | 44.0% | 47.8% | 50.0% | 45.1% | 47.8% | 4.7% | 33.1% |
| 2.0 | 36.8% | 41.8% | 44.5% | 47.2% | 42.6% | 45.6% | 4.0% | 33.2% |

Selected C: `1.0`. External direct-cause accuracy: 4/12.
