# Why v2 misses edits (SAGI-D validation photos only, 2026-12-01)

`scripts_v3/diagnose.py` compared raw DINOv2 features, without a hash and without any training, on all 272
validation photos (367 semantic edits). `outputs/v3/diagnostics/table.csv` has every value. The 1% threshold
is fitted on the same photos, so **these values compare settings and are not results**.

| | v2 hash score | small, 224, top 1% of patches | small, 448, top 1% | base, 224, top 1% |
|---|---|---|---|---|
| TPR, all edits | 0.831 | 0.888 | 0.932 | 0.659 |
| TPR, under 3% of the image (30 edits) | 0.267 | 0.167 | 0.333 | 0.067 |
| TPR, 3-15% (93 edits) | 0.699 | 0.839 | 0.946 | 0.323 |
| TPR, over 15% (244 edits) | 0.951 | 0.996 | 1.000 | 0.861 |
| flagged: blur radius 2 | not measured here | 0.004 | 0.290 | 0.029 |
| flagged: resize to 25% and back | not measured here | 0.011 | 0.055 | 0.004 |
| flagged: crop 50 | not measured here | 0.121 | 0.890 | 0.092 |

For comparison, MADPHash-lite on the same validation edits: 0.926 (all), 0.600, 0.892 and 0.980 by area.
The four hard changes (blur, resize, crop and noise) are not among the benign pairs that set the threshold.
Speed of the model step, with downloads running at the same time: 17.1 images/s (small, 224), 5.5 (small, 448)
and 9.0 (base, 224).

## What this shows
1. **The trained v2 hash is worse than the raw features that it is made from** (0.831 against 0.888). The
   likely causes are the 8x8 grid, 8 bits per cell and the 50% weight of the global hash. These are tested
   separately in v3.
2. **A 448-pixel input finds more edits, but blur and crops cause false alarms.** The 3x3 shift tolerance
   covers only one patch, which is half as far at 448 as at 224. v3 therefore needs training with these changes,
   pooled cells and enough shift tolerance. A larger input alone is not enough.
3. **The larger backbone does not help here** with this score at 224, and it was not tested at 448. v3 keeps
   DINOv2-small.
4. **Edits under 3% stay hard:** only 30 such edits are in this validation set, so it cannot show small
   differences. v3 adds PIPE removals and made-up small edits to training and validation.
