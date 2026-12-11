# Noise cause candidate v2 safety report

Generated: 2026-12-11T11:48:20+0800

No audio was played. This report uses cached OOF predictions and the already-frozen external report.

| Evaluation | Accuracy | Balanced accuracy | Pain recall | False pain |
|---|---:|---:|---:|---:|
| Training noise recordings | 66.67% | 49.70% | 66.80% | 7.56% |
| Independent noise segments | 51.31% | 37.27% | 48.98% | 11.02% |
| External 12-mixture holdout | 25.00% (3/12) | — | 2/2 | 20.00% |

**Rejected for production.** The candidate catches 2/2 external pain mixtures, but its false-pain rates exceed the 2% safety gate and its 3/12 external accuracy does not beat the current production pipeline at 4/12.
