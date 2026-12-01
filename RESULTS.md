# Results

Only values measured in this project. Each section names its data and script. The tables for the trained
models are in the block between the AUTO markers. `scripts/summarise_results.py` makes that block from the
saved files.

## Not available
- Reproduction on the user's 43 originals and 172 inpaintings: the images were not found, so it was not
  run. Numbers from the mid-sem slides are not copied here.

## Speed on this PC (i7-13700, CPU only; other jobs were running for rows not marked "download finished", except baseline scores)
| Step | Measured | Data |
|---|---|---|
| DINOv2-S/14 at 224, model step only | 13.45 images/s | 20-image smoke test |
| Full feature extraction (reading, benign variants, model) | 25.32 images/s | 13,573 images, 536.0 s, 0 failures, 0.69 GB RAM at the end |
| Final feature extraction, download finished | 22.96 images/s | 20,330 images, 885.5 s, 0 failures |
| Final CLIP semantic delta, download finished | 4.54 edits/s | 8,962 edits and harmless copies, 0 problems |
| Baseline scores | 2,497 photos in 192.4 s | 24,315 pairs |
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

## Control: can size or sharpness alone separate edits from benign variants? (final data)
- Script: `scripts/check_shortcuts.py`. Table: `outputs/checks/shortcuts_manifest.csv`. Log:
  `logs/final_shortcuts.log`. These replace the earlier partial-data values.
- 9,608 pairs of 1,000 references: up to 200 references per set, from all SAGI-D splits. Edits:
  SAGI-D 315, MagicBrush turn 1 200, MagicBrush later turns 200, OpenSDI 200, TGIF2 1693. This control uses every kind of edit, including ambiguous ones.
- AUC from a gradient-boosted classifier with 5-fold cross-validation grouped by photo, fitted separately
  inside each set. These classifiers are controls only.

Size after `canonical()`:

| Set | vs 6 earlier variants | vs size_match only | vs all 7 variants |
|---|---|---|---|
| SAGI-D | 0.847 | 0.716 | 0.810 |
| MagicBrush turn 1 | 0.995 | 0.500 | 0.925 |
| MagicBrush later turns | 0.667 | 0.565 | 0.652 |
| OpenSDI | 0.667 | 0.717 | 0.674 |
| TGIF2 | 0.670 | 1.000 | 0.717 |

Sharpness at 224x224 (log ratio of Laplacian variance, query / reference):

| Set | vs 6 earlier variants | vs size_match only | vs all 7 variants |
|---|---|---|---|
| SAGI-D | 0.853 | 0.916 | 0.861 |
| MagicBrush turn 1 | 0.932 | 0.987 | 0.940 |
| MagicBrush later turns | 0.782 | 0.942 | 0.783 |
| OpenSDI | 0.767 | 0.922 | 0.782 |
| TGIF2 | 0.736 | 0.684 | 0.705 |

How to read this:
- The model never receives the width or height (its input is always 224x224), so the size AUC shows a
  possible route for a shortcut, not that the model uses it.
- Sharpness is visible to the model. Its AUC mixes real content changes with resampling or generator
  traces, and this test cannot separate them. It is high against size_match partly because those
  variants hardly change sharpness, except in TGIF2 (below).
- Edits with the same size as their reference still get a size_match variant with a different size. This
  adds a size difference for OpenSDI (0.717), TGIF2 (1.000) and later-turn MagicBrush (0.565), so for
  these sets the size_match size AUC comes from how the variant is made.
- Median log sharpness ratio of the edits: SAGI-D -0.094, MagicBrush turn 1 -0.165, MagicBrush later
  turns 0.005, OpenSDI -0.011, TGIF2 -0.021. In TGIF2 the size_match variant is softer than the edits
  (-0.092). resize_half is much softer in every set (-0.421 to -0.805).
