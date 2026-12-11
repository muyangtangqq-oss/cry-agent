# IFPaLVD research-copy audit

Generated: 2026-12-10

No audio was played.

The Kaggle research copy was compared with the local IFPaLVD video and label
export. Its 47 video names exactly match the 47 videos already audited, and
the associated labels match those videos. It therefore adds no recordings to
the training cache.

| Item | Count |
|---|---:|
| Archive videos | 47 |
| Exact local-name matches | 47 |
| New videos | 0 |
| Pain and Cry videos in the copy | 21 |
| No Pain and No Cry videos in the copy | 21 |

The complete label CSV names many recordings that are not included in the
video archive. Those labels cannot be used as training examples without the
corresponding audio.

Archive SHA-256:

```text
f458363a2e3c4708b38e21020d9ec017019c73027757196f4b5ad42fc9d6bc9f
```

The Kaggle page describes this as a private undergraduate research copy and
states CC BY 4.0, while its API license field is `Unknown` and the original
Figshare metadata does not declare a license. The recordings remain a
research-only external validation source until rights are confirmed.
