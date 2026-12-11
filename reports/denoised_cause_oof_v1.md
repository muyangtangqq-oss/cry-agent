# Denoised noise-robust cause candidate

Generated: 2026-12-11T11:46:01+0800

No audio was played. The external 12-mixture challenge was not read or used while selecting this configuration.

- Paired noisy/clean rows: 7548 / 8042
- Selected pain logit bias: 0.9

| Evaluation | Accuracy | Balanced accuracy | Pain recall | False pain |
|---|---:|---:|---:|---:|
| training noise segments | 71.63% | 57.79% | 55.61% | 1.54% |
| training noise recordings | 76.41% | 57.37% | 74.40% | 1.68% |
| independent noise segments | 67.86% | 48.26% | 50.00% | 1.58% |

The safety gate must hold below 2% false pain for both noise segments and recordings before the model is frozen.
