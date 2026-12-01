# Results

Only values measured in this project. Each section names its data and script. **No model has been
trained yet, so there are no detection, robustness or localization results.**

## Not available
- Reproduction on the user's 43 originals and 172 inpaintings: the images were not found, so it was not
  run. Numbers from the mid-sem slides are not copied here.

## Speed on this PC (i7-13700, CPU only, SAGI-D download running at the same time)
| Step | Measured | Data |
|---|---|---|
| DINOv2-S/14 at 224, model step only | 13.45 images/s | 20-image smoke test |
| Full feature extraction (reading, benign variants, model) | 25.32 images/s | 13,573 images, 536.0 s, 0 failures, 0.69 GB RAM at the end |

| CLIP ViT-B/16 semantic delta | 2.31 edits/s | 20 edits, with feature extraction also running |
| Stable Diffusion VAE round trip, long side 512 | 5.9 s per image | mean of 3 photos after 1 warm-up photo, lowest free RAM seen between images 6.2 GB |
| Token clustering (K=6, 4 threads) | 656 images/s | one batch of 20 images, VAE test also running |

Default model size: 443,564 trainable parameters (hash network 433,480, decision head 10,084).

## Classical hashes: closest AI edit against benign changes (base-paper style test)
- Script: `scripts/reproduce_base.py`. Tables: `outputs/base_repro/`.
- **Not a reproduction of the mid-sem results.** Data: 200 SAGI-D **training** photos with 463 edits
  (142 photos with 2 edits, 53 with 3, 5 with 4), chosen at random with the fixed seed from the photos
  downloaded by then. The base paper aimed for 16 variants per image.
- All images are canonical (long side at most 512). Crops are scaled from 1024 pixels, so crop 1 and
  crop 2 are the same crop on a 512-pixel image and must be reported as one setting.
- The last four columns are shares of the 200 photos.

| Method | Median closest edit | Median crop10 | Closest edit is 0 | Closest edit < crop10 | Closest edit <= crop10 | Closest edit <= JPEG 80 |
|---|---|---|---|---|---|---|
| Blockhash | 12.000 | 8.00 | 0.075 | 0.310 | 0.385 | 0.085 |
| rHash | 21.000 | 12.00 | 0.020 | 0.255 | 0.315 | 0.020 |
| PDQ | 43.000 | 24.00 | 0.000 | 0.200 | 0.230 | 0.000 |
| PhotoDNA approximation | 240.797 | 65.78 | 0.000 | 0.065 | 0.065 | 0.000 |
| ISCC (base-paper description) | 8.000 | 2.00 | 0.005 | 0.055 | 0.190 | 0.005 |

Mean distances for every JPEG quality and crop are in `mean_jpeg.csv` and `mean_crop.csv`. Bit hashes
use Hamming distance (256 bits, ISCC 64) and the PhotoDNA approximation uses Euclidean distance, so
distances must not be compared between methods.

## Alignment of SAGI-D references and edits (training pairs)
- Script: `scripts/check_alignment.py`. Table: `outputs/checks/alignment_sagid_train.csv`. Data: 300
  random training pairs from the partial manifest. 299 had enough unedited area to measure.
- Measured at 256x256, where one cell of the 8x8 map is 32 pixels. The edited area is blanked first.
- Control: a known shift of 12 px was found within 1 px in 0.913 of the pairs (median found 11.98), so
  the method is reliable for most pairs but not for all.

| | Spliced (sp) | Fully regenerated (fr) |
|---|---|---|
| Pairs | 150 | 149 |
| Shift, median / 95th percentile / maximum (px) | 0.003 / 0.014 / 0.029 | 0.052 / 1.301 / 1.974 |
| Pairs shifted by more than 4 px | 0 | 0 |
| Difference outside the mask, median (0-255) | 0.179 | 7.811 |
| Same, against a different photo, median | 74.386 | 72.349 |

No pair differed from its reference as much as from the different photo. Fully regenerated edits also
change pixels outside the mask, so their masks show the intended edit and not every changed pixel.

## Preliminary control: can size or sharpness alone separate edits from benign variants?
- Script: `scripts/check_shortcuts.py --manifest data/manifest_partial.parquet`. Table:
  `outputs/checks/shortcuts_manifest_partial.csv`. **Partial data; to be repeated on the final manifest.**
- 6,418 pairs of 800 references: up to 200 references per group. SAGI-D uses only references
  that had been downloaded by then, from all of its splits.
- AUC from a gradient-boosted classifier with 5-fold cross-validation grouped by photo, fitted separately
  inside each dataset. These classifiers are controls only.

Size after `canonical()`:

| Set | vs 6 earlier variants | vs size_match only | vs all 7 variants |
|---|---|---|---|
| SAGI-D | 0.838 | 0.584 | 0.792 |
| MagicBrush turn 1 | 0.995 | 0.500 | 0.925 |
| MagicBrush later turns | 0.667 | 0.565 | 0.652 |
| OpenSDI | 0.667 | 0.717 | 0.674 |

Sharpness at 224x224 (log ratio of Laplacian variance, query / reference):

| Set | vs 6 earlier variants | vs size_match only | vs all 7 variants |
|---|---|---|---|
| SAGI-D | 0.833 | 0.950 | 0.850 |
| MagicBrush turn 1 | 0.932 | 0.987 | 0.940 |
| MagicBrush later turns | 0.782 | 0.942 | 0.783 |
| OpenSDI | 0.767 | 0.922 | 0.782 |

How to read this:
- The model never receives the width or height (its input is always 224x224), so the size AUC shows a
  possible route for a shortcut, not that the model uses it.
- Sharpness is visible to the model. Its AUC mixes real content changes with resampling or generator
  traces, and this test cannot separate them. It is high against size_match partly because those
  variants hardly change sharpness, so any change stands out.
- Edits with the same size as their reference still get a size_match variant with a different size.
  That adds a size difference for OpenSDI and later-turn MagicBrush (OpenSDI: 0.717).
- Median log sharpness ratio of the edits: SAGI-D -0.077, MagicBrush turn 1 -0.165, MagicBrush later
  turns 0.005, OpenSDI -0.011. The resize_half benign variant is much softer in every set
  (-0.421 to -0.825).
