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

## How to read the final results (written on 2026-12-01 after stage 2)
All values come from the automatic tables below. TPR and FPR use the fixed validation thresholds. AUC
differences are paired on the same images, with 95% intervals from 1,000 resamples of source photos. The
table against every baseline was added after the main test results had been seen. Its 54 comparisons are
not corrected for multiple testing.

**What works**
- SAGI-D test, normal variants: the IS-MLPH hash has TPR 0.857 [0.828, 0.885], FPR 0.008 and AUC 0.971. Its
  TPR is higher than that of every classical and untrained DINOv2 hash tested. Its AUC is clearly better than
  theirs, except for the PhotoDNA approximation, where there is no clear difference.
- It is clearly better than sharpness alone in all 20 AUC comparisons (5 sets, all normal variants and
  size_match only, hash and head). This rules out that one cue, but not every possible shortcut.
- In the DISC21 sample (licence not verified) it has no false matches in 3,000 pairs. Several baselines
  also have none.

**What does not work well**
- MADPHash-lite (our reduced version, 2,048 stored bits, not the published method) has a higher TPR on all
  five sets, and its AUC against normal variants is clearly better on all five. Its FPR on harmless copies
  is 0.178, against 0.031 for IS-MLPH, but their AUC against those copies shows no clear difference.
- The PhotoDNA approximation has a clearly better AUC than the IS-MLPH hash on later-turn MagicBrush,
  OpenSDI and TGIF2. On later-turn MagicBrush, ISCC and PDQ are clearly better too. Against SAGI-D harmless copies, ISCC, PDQ and the PhotoDNA approximation are clearly
  better on AUC. They flag no harmless copies at their thresholds, but have a lower TPR than IS-MLPH.
- In all, the IS-MLPH hash is clearly better in 32 of the 54 comparisons, clearly worse in 13 and not
  clearly different in 9. This count includes sharpness, and the comparisons are not independent.
- External sets: the hash TPR is 0.465 (MagicBrush turn 1), 0.324 (later turns), 0.535 (OpenSDI) and 0.339
  (TGIF2). With the ambiguous edits included it is 0.437, 0.282, 0.437 and 0.184, and 0.754 on SAGI-D.
- Localization is weak outside SAGI-D: IoU 0.053 to 0.128, against 0.409 on SAGI-D.
- The head names 373 of the 832 harmless copies correctly, and 994 of the 2,912 normal variants are called
  harmless. Macro-F1 over the three classes is 0.633.
- With the hardest edit of each photo, the evasion rate is 0.216 on SAGI-D and 0.845 on TGIF2.
- After strong changes, the false-alarm rate is 0.125 (resize to 25% and back) and 0.155 (blur radius 2).
  All five classical hashes have 0 there. At crop 50 (about 5% of the long side) it is 0.065.
- White-box attack (30 edits): 22 of the 23 edits that were caught before are missed afterwards. Resistance
  to this kind of attack cannot be claimed.

**Ablations and hash sizes** (one seed each, so small differences are not evidence)
- Among the 640-bit ablations, the hash TPR is lowest without the local branch (0.821, against 0.857).
  All the ablation intervals overlap the main model's interval. Their differences were not tested in pairs.
- The hash TPR is 0.787 at 256 bits, 0.836 at 384, 0.857 at 640 and 0.869 at 1,280. Only the 256-bit
  interval is separate from the main model's. The head TPR does not rise steadily with size.
- `median_rule` is a different task with other labels (327 semantic test edits instead of 525). Its
  higher numbers are not an improvement.
- The best run on the test data was not chosen as a new main model.

## Phase 8: new edits made with Stable Diffusion inpainting (2026-12-01, after stage 2)
- Script: `scripts/diffusion_attack.py`. Tables: `outputs/diffusion/`. The settings were fixed before any test
  image was made and were not changed. Thresholds and tau are the saved ones.
- Timing: 25.9 s for one training photo (limit 240 s). The 240 test images averaged 28.4 s each.
- Planned: 240 images (60 SAGI-D test photos x 4 seeds). Made: 236. Blocked by the safety checker:
  4 (from 2 photos), not replaced. Black-filled: 0. Below tau: 40, not counted as semantic edits.
- **Used: 196 semantic edits from 58 photos** (mean N 3.38, at most 4; 51 photos have at least 2).
- Evasion means that the score is not above the threshold. "Hardest" takes the lowest score of each photo,
  separately for each method. Intervals: 95%, 1,000 resamples of photos. Lower is better.

| Method | Evasion, all edits | Evasion, hardest edit per photo |
|---|---|---|
| IS-MLPH hash | 12/196 = 0.061 | 8/58 = 0.138 [0.052, 0.241] |
| IS-MLPH head | 10/196 = 0.051 | 7/58 = 0.121 [0.051, 0.207] |
| PhotoDNA approximation | 26/196 = 0.133 | 12/58 = 0.207 [0.103, 0.328] |
| DINOv2 CLS signs | 18/196 = 0.092 | 8/58 = 0.138 [0.069, 0.241] |
| DINOv2 patch signs | 70/196 = 0.357 | 27/58 = 0.466 [0.345, 0.603] |
| ISCC | 64/196 = 0.327 | 29/58 = 0.500 [0.362, 0.621] |
| PDQ | 99/196 = 0.505 | 39/58 = 0.672 [0.552, 0.793] |
| Blockhash | 101/196 = 0.515 | 38/58 = 0.655 [0.517, 0.776] |
| rHash | 105/196 = 0.536 | 39/58 = 0.672 [0.534, 0.793] |
| Sharpness alone | 186/196 = 0.949 | 57/58 = 0.983 [0.948, 1.000] |

The counts, labels and both evasion columns were also recalculated without the project's table code, and
they match for all 10 methods. The intervals were not recalculated.

**How to read this**
- The IS-MLPH hash misses 12 of the 196 edits. With the hardest edit, it misses 8 of the 58 photos (the head 7).
- DINOv2 CLS signs also miss 8 photos, so **there is no advantage over this untrained baseline** on the
  hardest edits. PhotoDNA approximation misses 12, and its interval overlaps. No paired tests were run here.
- The methods also differ in their false-alarm rates, so these rates alone do not rank them. This test has
  no new unedited or harmless images, so it does not measure false alarms.
- The 8 photos missed by the hash were viewed (lowest-score edit of each). All show a visible change,
  such as a replaced object or a person missing from a window. Two are mainly changes to the sky.

**Limits**
- The sample is small, and the photos were already used in the main test. This is **not** a test on new photos.
- It reuses real SAGI-D masks and prompts. The median mask covers 35.4% of the photo, and 50 of the 60
  masks cover more than 15%. Small edits are therefore hardly tested.
- Images are made at 384x384 and resized, so texture changes inside the mask may help detection. The
  sharpness baseline misses almost all edits, but it does not rule out other texture clues.
- Dropping edits below tau can make the test easier. Of those 40 images, the hash flags 27, the head 26,
  PhotoDNA approximation 25 and DINOv2 CLS signs 18. They are ambiguous, not harmless, so these are not
  false-alarm rates. These counts, the mask sizes and the viewing were added after the results were seen.
- The attacker only picks by score and does not steer the generation. One model was used with few steps.
  Good results here do not show resistance to attacks: the white-box attack still succeeds.
- MADPHash-lite was not scored. Do not compare these rates directly with the main hardest-of-N test,
  because the edits and the number of photos differ.

<!-- AUTO:BEGIN made by scripts/summarise_results.py, do not edit by hand -->
# Measured results (final data)

## Labelled pairs
Source: `data/labeled.parquet`

Label rule (from SAGI-D train only): `{"tau_raw": 0.08021607697010039, "low": 0.015132870674133301, "high": 0.39059715390205374, "median_raw": 0.14241677522659302, "n_harmless": 3322, "n_edits": 2895, "tau_scaled": 0.1733406057599871}`. Ambiguous edits are not used for training, tuning or the main tables. They have their own table below.

| dataset | split | label | pairs | photos |
|---|---|---|---|---|
| magicbrush | external_test | ambiguous | 227 | 183 |
| magicbrush | external_test | benign | 7371 | 535 |
| magicbrush | external_test | semantic_edit | 826 | 490 |
| opensdi | external_test | ambiguous | 120 | 120 |
| opensdi | external_test | benign | 2961 | 423 |
| opensdi | external_test | semantic_edit | 303 | 303 |
| sagi_d | test | ambiguous | 175 | 128 |
| sagi_d | test | benign | 2912 | 416 |
| sagi_d | test | harmless_regen | 832 | 416 |
| sagi_d | test | semantic_edit | 525 | 347 |
| sagi_d | train | ambiguous | 648 | 443 |
| sagi_d | train | benign | 11627 | 1661 |
| sagi_d | train | harmless_regen | 3322 | 1661 |
| sagi_d | train | semantic_edit | 2247 | 1489 |
| sagi_d | val | ambiguous | 114 | 78 |
| sagi_d | val | benign | 1904 | 272 |
| sagi_d | val | harmless_regen | 544 | 272 |
| sagi_d | val | semantic_edit | 367 | 244 |
| tgif2 | external_test | ambiguous | 1811 | 313 |
| tgif2 | external_test | benign | 2331 | 333 |
| tgif2 | external_test | semantic_edit | 992 | 245 |

## Training
Source: `outputs/checkpoints/main/result.json`

The validation scores below chose the epoch, so they are optimistic and are **not** test results.

| run | best_val_tpr | best_val_auc | epochs_run | train_seconds |
|---|---|---|---|---|
| main | 0.837 | 0.971 | 15 | 224.300 |
| ablate_cell16 | 0.834 | 0.976 | 15 | 230.700 |
| ablate_concat | 0.817 | 0.973 | 20 | 249.400 |
| ablate_fixed_margin | 0.834 | 0.971 | 19 | 282.900 |
| ablate_no_hard | 0.828 | 0.973 | 18 | 269.700 |
| ablate_no_local | 0.798 | 0.963 | 13 | 116.300 |
| ablate_no_negative | 0.823 | 0.966 | 15 | 219.200 |
| ablate_no_object | 0.809 | 0.970 | 16 | 177.900 |
| ablate_two_class | 0.861 | 0.975 | 33 | 502.800 |
| bits_1280 | 0.828 | 0.974 | 13 | 222.200 |
| bits_256 | 0.809 | 0.967 | 17 | 245.200 |
| bits_384 | 0.831 | 0.970 | 17 | 241.300 |
| median_rule | 0.884 | 0.977 | 13 | 198.500 |

## Detection of semantic edits
Source: `outputs/eval/main/detection.csv`

Thresholds: 1% FPR on SAGI-D validation benign pairs, unchanged for every set. The FPR on a test set can therefore differ from 1%.

### magicbrush_later, negatives: all benign
383 semantic edits, 3626 negatives, 319 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.324 [0.273, 0.372] | 0.004 [0.002, 0.006] | 0.839 [0.816, 0.863] |
| IS-MLPH decision head | 640 | 0.313 [0.262, 0.364] | 0.010 [0.007, 0.014] | 0.835 [0.814, 0.857] |
| Blockhash | 256 | 0.120 [0.085, 0.157] | 0.004 [0.002, 0.007] | 0.772 [0.749, 0.795] |
| rHash | 256 | 0.081 [0.051, 0.113] | 0.001 [0.000, 0.003] | 0.760 [0.740, 0.781] |
| ISCC | 64 | 0.209 [0.171, 0.253] | 0.001 [0.000, 0.002] | 0.869 [0.850, 0.889] |
| PhotoDNA approximation | 1152 | 0.355 [0.305, 0.411] | 0.001 [0.000, 0.003] | 0.910 [0.899, 0.922] |
| PDQ | 256 | 0.050 [0.026, 0.075] | 0.000 [0.000, 0.000] | 0.867 [0.857, 0.877] |
| DINOv2 CLS signs (untrained) | 384 | 0.305 [0.256, 0.355] | 0.009 [0.006, 0.013] | 0.809 [0.784, 0.832] |
| DINOv2 patch signs (untrained) | 98304 | 0.104 [0.070, 0.141] | 0.000 [0.000, 0.000] | 0.718 [0.694, 0.741] |
| Sharpness only | - | 0.010 [0.002, 0.021] | 0.000 [0.000, 0.000] | 0.703 [0.680, 0.725] |
| MADPHash-lite (reduced) | 2048 | 0.640 [0.592, 0.687] | 0.006 [0.003, 0.008] | 0.933 [0.917, 0.948] |

### magicbrush_later, negatives: size_match only
383 semantic edits, 518 negatives, 319 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.324 [0.273, 0.372] | 0.000 [0.000, 0.000] | 0.978 [0.968, 0.987] |
| IS-MLPH decision head | 640 | 0.313 [0.262, 0.364] | 0.000 [0.000, 0.000] | 0.989 [0.982, 0.996] |
| Blockhash | 256 | 0.120 [0.085, 0.157] | 0.000 [0.000, 0.000] | 0.926 [0.906, 0.943] |
| rHash | 256 | 0.081 [0.051, 0.113] | 0.000 [0.000, 0.000] | 0.935 [0.916, 0.952] |
| ISCC | 64 | 0.209 [0.171, 0.253] | 0.000 [0.000, 0.000] | 0.951 [0.936, 0.967] |
| PhotoDNA approximation | 1152 | 0.355 [0.305, 0.411] | 0.000 [0.000, 0.000] | 1.000 [0.999, 1.000] |
| PDQ | 256 | 0.050 [0.026, 0.075] | 0.000 [0.000, 0.000] | 0.994 [0.991, 0.997] |
| DINOv2 CLS signs (untrained) | 384 | 0.305 [0.256, 0.355] | 0.000 [0.000, 0.000] | 0.996 [0.991, 0.999] |
| DINOv2 patch signs (untrained) | 98304 | 0.104 [0.070, 0.141] | 0.000 [0.000, 0.000] | 0.998 [0.994, 1.000] |
| Sharpness only | - | 0.010 [0.002, 0.021] | 0.000 [0.000, 0.000] | 0.931 [0.907, 0.952] |
| MADPHash-lite (reduced) | 2048 | 0.640 [0.592, 0.687] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |

### magicbrush_turn1, negatives: all benign
443 semantic edits, 3745 negatives, 535 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.465 [0.417, 0.512] | 0.005 [0.003, 0.008] | 0.906 [0.888, 0.921] |
| IS-MLPH decision head | 640 | 0.433 [0.387, 0.481] | 0.008 [0.005, 0.012] | 0.873 [0.854, 0.891] |
| Blockhash | 256 | 0.131 [0.098, 0.163] | 0.002 [0.001, 0.004] | 0.796 [0.778, 0.814] |
| rHash | 256 | 0.088 [0.061, 0.114] | 0.001 [0.000, 0.003] | 0.792 [0.775, 0.809] |
| ISCC | 64 | 0.262 [0.224, 0.305] | 0.002 [0.001, 0.003] | 0.888 [0.873, 0.903] |
| PhotoDNA approximation | 1152 | 0.420 [0.375, 0.467] | 0.001 [0.000, 0.002] | 0.920 [0.910, 0.930] |
| PDQ | 256 | 0.106 [0.078, 0.136] | 0.000 [0.000, 0.001] | 0.872 [0.863, 0.881] |
| DINOv2 CLS signs (untrained) | 384 | 0.429 [0.383, 0.480] | 0.006 [0.003, 0.009] | 0.854 [0.833, 0.875] |
| DINOv2 patch signs (untrained) | 98304 | 0.120 [0.090, 0.150] | 0.001 [0.000, 0.002] | 0.778 [0.760, 0.794] |
| Sharpness only | - | 0.016 [0.005, 0.029] | 0.000 [0.000, 0.000] | 0.842 [0.833, 0.852] |
| MADPHash-lite (reduced) | 2048 | 0.725 [0.683, 0.768] | 0.011 [0.007, 0.014] | 0.957 [0.946, 0.967] |

### magicbrush_turn1, negatives: size_match only
443 semantic edits, 535 negatives, 535 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.465 [0.417, 0.512] | 0.000 [0.000, 0.000] | 0.991 [0.986, 0.995] |
| IS-MLPH decision head | 640 | 0.433 [0.387, 0.481] | 0.000 [0.000, 0.000] | 0.995 [0.992, 0.998] |
| Blockhash | 256 | 0.131 [0.098, 0.163] | 0.000 [0.000, 0.000] | 0.940 [0.926, 0.954] |
| rHash | 256 | 0.088 [0.061, 0.114] | 0.000 [0.000, 0.000] | 0.951 [0.937, 0.964] |
| ISCC | 64 | 0.262 [0.224, 0.305] | 0.000 [0.000, 0.000] | 0.964 [0.952, 0.975] |
| PhotoDNA approximation | 1152 | 0.420 [0.375, 0.467] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| PDQ | 256 | 0.106 [0.078, 0.136] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.996] |
| DINOv2 CLS signs (untrained) | 384 | 0.429 [0.383, 0.480] | 0.000 [0.000, 0.000] | 0.999 [0.998, 1.000] |
| DINOv2 patch signs (untrained) | 98304 | 0.120 [0.090, 0.150] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| Sharpness only | - | 0.016 [0.005, 0.029] | 0.000 [0.000, 0.000] | 0.969 [0.954, 0.983] |
| MADPHash-lite (reduced) | 2048 | 0.725 [0.683, 0.768] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |

### opensdi_external_test, negatives: all benign
303 semantic edits, 2961 negatives, 423 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.535 [0.481, 0.590] | 0.012 [0.008, 0.017] | 0.863 [0.835, 0.888] |
| IS-MLPH decision head | 640 | 0.568 [0.511, 0.623] | 0.014 [0.010, 0.019] | 0.868 [0.842, 0.892] |
| Blockhash | 256 | 0.112 [0.078, 0.148] | 0.008 [0.005, 0.011] | 0.765 [0.742, 0.787] |
| rHash | 256 | 0.102 [0.069, 0.136] | 0.009 [0.006, 0.013] | 0.757 [0.735, 0.779] |
| ISCC | 64 | 0.211 [0.165, 0.259] | 0.005 [0.003, 0.008] | 0.853 [0.831, 0.874] |
| PhotoDNA approximation | 1152 | 0.370 [0.314, 0.429] | 0.007 [0.004, 0.010] | 0.897 [0.885, 0.909] |
| PDQ | 256 | 0.069 [0.042, 0.099] | 0.009 [0.006, 0.012] | 0.837 [0.826, 0.848] |
| DINOv2 CLS signs (untrained) | 384 | 0.607 [0.550, 0.661] | 0.011 [0.007, 0.017] | 0.868 [0.841, 0.892] |
| DINOv2 patch signs (untrained) | 98304 | 0.211 [0.165, 0.255] | 0.021 [0.016, 0.025] | 0.728 [0.700, 0.753] |
| Sharpness only | - | 0.017 [0.003, 0.032] | 0.003 [0.001, 0.005] | 0.756 [0.734, 0.778] |
| MADPHash-lite (reduced) | 2048 | 0.729 [0.677, 0.780] | 0.019 [0.014, 0.024] | 0.930 [0.911, 0.949] |

### opensdi_external_test, negatives: size_match only
303 semantic edits, 423 negatives, 423 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.535 [0.481, 0.590] | 0.000 [0.000, 0.000] | 0.981 [0.972, 0.990] |
| IS-MLPH decision head | 640 | 0.568 [0.511, 0.623] | 0.000 [0.000, 0.000] | 0.992 [0.985, 0.997] |
| Blockhash | 256 | 0.112 [0.078, 0.148] | 0.000 [0.000, 0.000] | 0.937 [0.919, 0.956] |
| rHash | 256 | 0.102 [0.069, 0.136] | 0.000 [0.000, 0.000] | 0.947 [0.929, 0.963] |
| ISCC | 64 | 0.211 [0.165, 0.259] | 0.000 [0.000, 0.000] | 0.947 [0.931, 0.963] |
| PhotoDNA approximation | 1152 | 0.370 [0.314, 0.429] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| PDQ | 256 | 0.069 [0.042, 0.099] | 0.000 [0.000, 0.000] | 0.988 [0.982, 0.994] |
| DINOv2 CLS signs (untrained) | 384 | 0.607 [0.550, 0.661] | 0.000 [0.000, 0.000] | 0.999 [0.998, 1.000] |
| DINOv2 patch signs (untrained) | 98304 | 0.211 [0.165, 0.255] | 0.000 [0.000, 0.000] | 0.999 [0.998, 1.000] |
| Sharpness only | - | 0.017 [0.003, 0.032] | 0.000 [0.000, 0.000] | 0.944 [0.923, 0.963] |
| MADPHash-lite (reduced) | 2048 | 0.729 [0.677, 0.780] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |

### sagi_d_test, negatives: all benign
525 semantic edits, 2912 negatives, 416 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.857 [0.828, 0.885] | 0.008 [0.005, 0.011] | 0.971 [0.961, 0.981] |
| IS-MLPH decision head | 640 | 0.848 [0.816, 0.878] | 0.015 [0.010, 0.021] | 0.970 [0.960, 0.980] |
| Blockhash | 256 | 0.419 [0.372, 0.464] | 0.011 [0.007, 0.015] | 0.891 [0.876, 0.907] |
| rHash | 256 | 0.377 [0.331, 0.425] | 0.011 [0.007, 0.015] | 0.902 [0.889, 0.914] |
| ISCC | 64 | 0.554 [0.509, 0.603] | 0.008 [0.004, 0.011] | 0.947 [0.936, 0.957] |
| PhotoDNA approximation | 1152 | 0.779 [0.741, 0.818] | 0.009 [0.005, 0.012] | 0.968 [0.961, 0.975] |
| PDQ | 256 | 0.316 [0.276, 0.362] | 0.010 [0.006, 0.013] | 0.915 [0.906, 0.924] |
| DINOv2 CLS signs (untrained) | 384 | 0.745 [0.702, 0.787] | 0.009 [0.005, 0.012] | 0.955 [0.942, 0.966] |
| DINOv2 patch signs (untrained) | 98304 | 0.562 [0.513, 0.609] | 0.007 [0.004, 0.010] | 0.918 [0.902, 0.932] |
| Sharpness only | - | 0.124 [0.094, 0.155] | 0.008 [0.005, 0.011] | 0.835 [0.820, 0.851] |
| MADPHash-lite (reduced) | 2048 | 0.945 [0.922, 0.963] | 0.012 [0.008, 0.016] | 0.988 [0.981, 0.994] |

### sagi_d_test, negatives: harmless_regen
525 semantic edits, 832 negatives, 416 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.857 [0.828, 0.885] | 0.031 [0.019, 0.046] | 0.959 [0.947, 0.970] |
| IS-MLPH decision head | 640 | 0.848 [0.816, 0.878] | 0.035 [0.022, 0.050] | 0.959 [0.947, 0.970] |
| Blockhash | 256 | 0.419 [0.372, 0.464] | 0.000 [0.000, 0.000] | 0.953 [0.939, 0.967] |
| rHash | 256 | 0.377 [0.331, 0.425] | 0.000 [0.000, 0.000] | 0.967 [0.956, 0.977] |
| ISCC | 64 | 0.554 [0.509, 0.603] | 0.000 [0.000, 0.000] | 0.981 [0.973, 0.989] |
| PhotoDNA approximation | 1152 | 0.779 [0.741, 0.818] | 0.000 [0.000, 0.000] | 0.996 [0.992, 0.999] |
| PDQ | 256 | 0.316 [0.276, 0.362] | 0.000 [0.000, 0.000] | 0.993 [0.987, 0.997] |
| DINOv2 CLS signs (untrained) | 384 | 0.745 [0.702, 0.787] | 0.005 [0.000, 0.011] | 0.954 [0.940, 0.966] |
| DINOv2 patch signs (untrained) | 98304 | 0.562 [0.513, 0.609] | 0.000 [0.000, 0.000] | 0.948 [0.934, 0.961] |
| Sharpness only | - | 0.124 [0.094, 0.155] | 0.000 [0.000, 0.000] | 0.693 [0.661, 0.722] |
| MADPHash-lite (reduced) | 2048 | 0.945 [0.922, 0.963] | 0.178 [0.154, 0.203] | 0.966 [0.954, 0.976] |

### sagi_d_test, negatives: size_match only
525 semantic edits, 416 negatives, 416 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.857 [0.828, 0.885] | 0.000 [0.000, 0.000] | 0.994 [0.989, 0.998] |
| IS-MLPH decision head | 640 | 0.848 [0.816, 0.878] | 0.000 [0.000, 0.000] | 0.996 [0.993, 0.999] |
| Blockhash | 256 | 0.419 [0.372, 0.464] | 0.000 [0.000, 0.000] | 0.970 [0.959, 0.981] |
| rHash | 256 | 0.377 [0.331, 0.425] | 0.000 [0.000, 0.000] | 0.985 [0.977, 0.991] |
| ISCC | 64 | 0.554 [0.509, 0.603] | 0.000 [0.000, 0.000] | 0.985 [0.977, 0.992] |
| PhotoDNA approximation | 1152 | 0.779 [0.741, 0.818] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| PDQ | 256 | 0.316 [0.276, 0.362] | 0.000 [0.000, 0.000] | 0.993 [0.989, 0.997] |
| DINOv2 CLS signs (untrained) | 384 | 0.745 [0.702, 0.787] | 0.000 [0.000, 0.000] | 0.998 [0.995, 1.000] |
| DINOv2 patch signs (untrained) | 98304 | 0.562 [0.513, 0.609] | 0.000 [0.000, 0.000] | 0.998 [0.997, 1.000] |
| Sharpness only | - | 0.124 [0.094, 0.155] | 0.000 [0.000, 0.000] | 0.975 [0.964, 0.984] |
| MADPHash-lite (reduced) | 2048 | 0.945 [0.922, 0.963] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |

### tgif2_external_test, negatives: all benign
992 semantic edits, 2331 negatives, 333 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.339 [0.291, 0.386] | 0.009 [0.006, 0.014] | 0.793 [0.763, 0.822] |
| IS-MLPH decision head | 640 | 0.357 [0.310, 0.404] | 0.014 [0.009, 0.019] | 0.789 [0.757, 0.819] |
| Blockhash | 256 | 0.008 [0.002, 0.017] | 0.007 [0.003, 0.010] | 0.661 [0.638, 0.684] |
| rHash | 256 | 0.006 [0.001, 0.013] | 0.007 [0.004, 0.011] | 0.646 [0.623, 0.671] |
| ISCC | 64 | 0.131 [0.100, 0.167] | 0.003 [0.001, 0.006] | 0.805 [0.785, 0.826] |
| PhotoDNA approximation | 1152 | 0.218 [0.175, 0.261] | 0.009 [0.005, 0.012] | 0.854 [0.841, 0.867] |
| PDQ | 256 | 0.043 [0.023, 0.069] | 0.007 [0.004, 0.011] | 0.763 [0.745, 0.780] |
| DINOv2 CLS signs (untrained) | 384 | 0.342 [0.294, 0.393] | 0.012 [0.006, 0.017] | 0.769 [0.735, 0.802] |
| DINOv2 patch signs (untrained) | 98304 | 0.021 [0.009, 0.038] | 0.008 [0.005, 0.011] | 0.544 [0.512, 0.577] |
| Sharpness only | - | 0.011 [0.003, 0.022] | 0.006 [0.003, 0.009] | 0.580 [0.552, 0.609] |
| MADPHash-lite (reduced) | 2048 | 0.531 [0.484, 0.582] | 0.021 [0.015, 0.027] | 0.843 [0.815, 0.871] |

### tgif2_external_test, negatives: size_match only
992 semantic edits, 333 negatives, 333 photos.

| Method | Bits | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|---|
| IS-MLPH hash | 640 | 0.339 [0.291, 0.386] | 0.003 [0.000, 0.009] | 0.896 [0.871, 0.919] |
| IS-MLPH decision head | 640 | 0.357 [0.310, 0.404] | 0.003 [0.000, 0.009] | 0.901 [0.877, 0.924] |
| Blockhash | 256 | 0.008 [0.002, 0.017] | 0.000 [0.000, 0.000] | 0.843 [0.819, 0.868] |
| rHash | 256 | 0.006 [0.001, 0.013] | 0.000 [0.000, 0.000] | 0.846 [0.820, 0.876] |
| ISCC | 64 | 0.131 [0.100, 0.167] | 0.000 [0.000, 0.000] | 0.925 [0.908, 0.942] |
| PhotoDNA approximation | 1152 | 0.218 [0.175, 0.261] | 0.000 [0.000, 0.000] | 0.996 [0.992, 0.999] |
| PDQ | 256 | 0.043 [0.023, 0.069] | 0.000 [0.000, 0.000] | 0.747 [0.707, 0.788] |
| DINOv2 CLS signs (untrained) | 384 | 0.342 [0.294, 0.393] | 0.000 [0.000, 0.000] | 0.893 [0.868, 0.916] |
| DINOv2 patch signs (untrained) | 98304 | 0.021 [0.009, 0.038] | 0.000 [0.000, 0.000] | 0.828 [0.797, 0.857] |
| Sharpness only | - | 0.011 [0.003, 0.022] | 0.003 [0.000, 0.009] | 0.415 [0.372, 0.464] |
| MADPHash-lite (reduced) | 2048 | 0.531 [0.484, 0.582] | 0.003 [0.000, 0.009] | 0.935 [0.917, 0.953] |

## Including the ambiguous edits
Source: `outputs/eval/main/all_edits.csv`

The label rule leaves out ambiguous edits, which can make the main tables look easier than real use. Ambiguous edits are real AI edits, some with large changes and some with hardly any. Negatives are all benign variants, and the thresholds are the same as above.

### magicbrush_later: all real edits
518 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.282 [0.239, 0.322] | 0.004 [0.002, 0.006] | 0.814 [0.794, 0.835] |
| IS-MLPH decision head | 0.282 [0.239, 0.324] | 0.010 [0.007, 0.014] | 0.816 [0.796, 0.836] |
| Blockhash | 0.108 [0.081, 0.137] | 0.004 [0.002, 0.007] | 0.770 [0.750, 0.790] |
| rHash | 0.069 [0.046, 0.094] | 0.001 [0.000, 0.003] | 0.760 [0.742, 0.780] |
| ISCC | 0.191 [0.160, 0.226] | 0.001 [0.000, 0.002] | 0.860 [0.843, 0.877] |
| PhotoDNA approximation | 0.334 [0.290, 0.380] | 0.001 [0.000, 0.003] | 0.907 [0.897, 0.917] |
| PDQ | 0.041 [0.023, 0.060] | 0.000 [0.000, 0.000] | 0.859 [0.850, 0.869] |
| DINOv2 CLS signs (untrained) | 0.259 [0.220, 0.302] | 0.009 [0.006, 0.013] | 0.789 [0.768, 0.810] |
| DINOv2 patch signs (untrained) | 0.085 [0.060, 0.113] | 0.000 [0.000, 0.000] | 0.708 [0.687, 0.729] |
| Sharpness only | 0.010 [0.002, 0.019] | 0.000 [0.000, 0.000] | 0.694 [0.674, 0.713] |
| MADPHash-lite (reduced) | 0.606 [0.565, 0.650] | 0.006 [0.003, 0.008] | 0.920 [0.904, 0.936] |

### magicbrush_later: ambiguous edits only
135 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.163 [0.101, 0.231] | 0.004 [0.002, 0.006] | 0.744 [0.700, 0.790] |
| IS-MLPH decision head | 0.193 [0.130, 0.262] | 0.010 [0.007, 0.014] | 0.760 [0.720, 0.803] |
| Blockhash | 0.074 [0.035, 0.119] | 0.004 [0.002, 0.007] | 0.765 [0.724, 0.800] |
| rHash | 0.037 [0.007, 0.071] | 0.001 [0.000, 0.003] | 0.760 [0.727, 0.794] |
| ISCC | 0.141 [0.084, 0.201] | 0.001 [0.000, 0.002] | 0.833 [0.797, 0.866] |
| PhotoDNA approximation | 0.274 [0.200, 0.352] | 0.001 [0.000, 0.003] | 0.898 [0.880, 0.915] |
| PDQ | 0.015 [0.000, 0.038] | 0.000 [0.000, 0.000] | 0.837 [0.818, 0.855] |
| DINOv2 CLS signs (untrained) | 0.126 [0.075, 0.188] | 0.009 [0.006, 0.013] | 0.732 [0.694, 0.774] |
| DINOv2 patch signs (untrained) | 0.030 [0.007, 0.062] | 0.000 [0.000, 0.000] | 0.681 [0.640, 0.722] |
| Sharpness only | 0.007 [0.000, 0.024] | 0.000 [0.000, 0.000] | 0.667 [0.631, 0.705] |
| MADPHash-lite (reduced) | 0.511 [0.437, 0.596] | 0.006 [0.003, 0.008] | 0.884 [0.851, 0.921] |

### magicbrush_turn1: all real edits
535 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.437 [0.393, 0.479] | 0.005 [0.003, 0.008] | 0.898 [0.882, 0.914] |
| IS-MLPH decision head | 0.411 [0.370, 0.452] | 0.008 [0.005, 0.012] | 0.864 [0.846, 0.881] |
| Blockhash | 0.120 [0.092, 0.146] | 0.002 [0.001, 0.004] | 0.795 [0.778, 0.811] |
| rHash | 0.086 [0.062, 0.108] | 0.001 [0.000, 0.003] | 0.794 [0.778, 0.809] |
| ISCC | 0.256 [0.222, 0.293] | 0.002 [0.001, 0.003] | 0.888 [0.874, 0.902] |
| PhotoDNA approximation | 0.404 [0.366, 0.445] | 0.001 [0.000, 0.002] | 0.919 [0.909, 0.928] |
| PDQ | 0.095 [0.071, 0.120] | 0.000 [0.000, 0.001] | 0.872 [0.863, 0.879] |
| DINOv2 CLS signs (untrained) | 0.402 [0.361, 0.447] | 0.006 [0.003, 0.009] | 0.847 [0.828, 0.865] |
| DINOv2 patch signs (untrained) | 0.108 [0.082, 0.133] | 0.001 [0.000, 0.002] | 0.776 [0.760, 0.792] |
| Sharpness only | 0.013 [0.004, 0.024] | 0.000 [0.000, 0.000] | 0.840 [0.831, 0.849] |
| MADPHash-lite (reduced) | 0.714 [0.675, 0.753] | 0.011 [0.007, 0.014] | 0.955 [0.945, 0.964] |

### magicbrush_turn1: ambiguous edits only
92 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.304 [0.217, 0.400] | 0.005 [0.003, 0.008] | 0.863 [0.824, 0.903] |
| IS-MLPH decision head | 0.304 [0.213, 0.398] | 0.008 [0.005, 0.012] | 0.821 [0.774, 0.865] |
| Blockhash | 0.065 [0.021, 0.121] | 0.002 [0.001, 0.004] | 0.791 [0.752, 0.830] |
| rHash | 0.076 [0.030, 0.133] | 0.001 [0.000, 0.003] | 0.804 [0.772, 0.835] |
| ISCC | 0.228 [0.146, 0.318] | 0.002 [0.001, 0.003] | 0.887 [0.851, 0.916] |
| PhotoDNA approximation | 0.326 [0.237, 0.422] | 0.001 [0.000, 0.002] | 0.914 [0.894, 0.934] |
| PDQ | 0.043 [0.010, 0.093] | 0.000 [0.000, 0.001] | 0.867 [0.848, 0.886] |
| DINOv2 CLS signs (untrained) | 0.272 [0.189, 0.361] | 0.006 [0.003, 0.009] | 0.814 [0.768, 0.860] |
| DINOv2 patch signs (untrained) | 0.054 [0.011, 0.102] | 0.001 [0.000, 0.002] | 0.768 [0.733, 0.802] |
| Sharpness only | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.828 [0.804, 0.849] |
| MADPHash-lite (reduced) | 0.663 [0.567, 0.758] | 0.011 [0.007, 0.014] | 0.946 [0.922, 0.968] |

### opensdi_external_test: all real edits
423 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.437 [0.390, 0.485] | 0.012 [0.008, 0.017] | 0.825 [0.800, 0.849] |
| IS-MLPH decision head | 0.456 [0.407, 0.499] | 0.014 [0.010, 0.019] | 0.833 [0.809, 0.855] |
| Blockhash | 0.092 [0.064, 0.118] | 0.008 [0.005, 0.011] | 0.754 [0.735, 0.773] |
| rHash | 0.083 [0.057, 0.106] | 0.009 [0.006, 0.013] | 0.748 [0.731, 0.766] |
| ISCC | 0.168 [0.132, 0.206] | 0.005 [0.003, 0.008] | 0.839 [0.820, 0.857] |
| PhotoDNA approximation | 0.305 [0.260, 0.348] | 0.007 [0.004, 0.010] | 0.884 [0.873, 0.894] |
| PDQ | 0.050 [0.031, 0.071] | 0.009 [0.006, 0.012] | 0.824 [0.815, 0.833] |
| DINOv2 CLS signs (untrained) | 0.494 [0.444, 0.541] | 0.011 [0.007, 0.017] | 0.833 [0.809, 0.853] |
| DINOv2 patch signs (untrained) | 0.156 [0.121, 0.189] | 0.021 [0.016, 0.025] | 0.700 [0.676, 0.722] |
| Sharpness only | 0.012 [0.002, 0.021] | 0.003 [0.001, 0.005] | 0.743 [0.723, 0.761] |
| MADPHash-lite (reduced) | 0.657 [0.610, 0.704] | 0.019 [0.014, 0.024] | 0.913 [0.895, 0.930] |

### opensdi_external_test: ambiguous edits only
120 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.192 [0.126, 0.263] | 0.012 [0.008, 0.017] | 0.728 [0.678, 0.775] |
| IS-MLPH decision head | 0.175 [0.109, 0.242] | 0.014 [0.010, 0.019] | 0.744 [0.695, 0.789] |
| Blockhash | 0.042 [0.008, 0.081] | 0.008 [0.005, 0.011] | 0.727 [0.693, 0.763] |
| rHash | 0.033 [0.008, 0.067] | 0.009 [0.006, 0.013] | 0.725 [0.695, 0.752] |
| ISCC | 0.058 [0.020, 0.103] | 0.005 [0.003, 0.008] | 0.803 [0.770, 0.835] |
| PhotoDNA approximation | 0.142 [0.083, 0.209] | 0.007 [0.004, 0.010] | 0.851 [0.834, 0.869] |
| PDQ | 0.000 [0.000, 0.000] | 0.009 [0.006, 0.012] | 0.793 [0.779, 0.806] |
| DINOv2 CLS signs (untrained) | 0.208 [0.138, 0.282] | 0.011 [0.007, 0.017] | 0.743 [0.697, 0.785] |
| DINOv2 patch signs (untrained) | 0.017 [0.000, 0.041] | 0.021 [0.016, 0.025] | 0.631 [0.593, 0.669] |
| Sharpness only | 0.000 [0.000, 0.000] | 0.003 [0.001, 0.005] | 0.709 [0.669, 0.746] |
| MADPHash-lite (reduced) | 0.475 [0.383, 0.571] | 0.019 [0.014, 0.024] | 0.871 [0.832, 0.906] |

### sagi_d_test: all real edits
700 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.754 [0.719, 0.788] | 0.008 [0.005, 0.011] | 0.940 [0.926, 0.953] |
| IS-MLPH decision head | 0.746 [0.709, 0.783] | 0.015 [0.010, 0.021] | 0.936 [0.922, 0.949] |
| Blockhash | 0.337 [0.299, 0.375] | 0.011 [0.007, 0.015] | 0.857 [0.842, 0.872] |
| rHash | 0.310 [0.271, 0.349] | 0.011 [0.007, 0.015] | 0.872 [0.858, 0.884] |
| ISCC | 0.457 [0.415, 0.497] | 0.008 [0.004, 0.011] | 0.923 [0.911, 0.935] |
| PhotoDNA approximation | 0.680 [0.639, 0.717] | 0.009 [0.005, 0.012] | 0.950 [0.942, 0.958] |
| PDQ | 0.240 [0.206, 0.277] | 0.010 [0.006, 0.013] | 0.889 [0.880, 0.899] |
| DINOv2 CLS signs (untrained) | 0.627 [0.584, 0.671] | 0.009 [0.005, 0.012] | 0.913 [0.896, 0.928] |
| DINOv2 patch signs (untrained) | 0.444 [0.397, 0.487] | 0.007 [0.004, 0.010] | 0.864 [0.846, 0.882] |
| Sharpness only | 0.097 [0.074, 0.122] | 0.008 [0.005, 0.011] | 0.810 [0.794, 0.825] |
| MADPHash-lite (reduced) | 0.887 [0.860, 0.912] | 0.012 [0.008, 0.016] | 0.964 [0.953, 0.974] |

### sagi_d_test: ambiguous edits only
175 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.446 [0.372, 0.520] | 0.008 [0.005, 0.011] | 0.846 [0.801, 0.884] |
| IS-MLPH decision head | 0.440 [0.360, 0.516] | 0.015 [0.010, 0.021] | 0.834 [0.791, 0.872] |
| Blockhash | 0.091 [0.042, 0.153] | 0.011 [0.007, 0.015] | 0.756 [0.721, 0.789] |
| rHash | 0.109 [0.060, 0.163] | 0.011 [0.007, 0.015] | 0.782 [0.748, 0.811] |
| ISCC | 0.166 [0.111, 0.219] | 0.008 [0.004, 0.011] | 0.852 [0.822, 0.880] |
| PhotoDNA approximation | 0.383 [0.302, 0.459] | 0.009 [0.005, 0.012] | 0.897 [0.875, 0.915] |
| PDQ | 0.011 [0.000, 0.029] | 0.010 [0.006, 0.013] | 0.811 [0.791, 0.830] |
| DINOv2 CLS signs (untrained) | 0.274 [0.206, 0.342] | 0.009 [0.005, 0.012] | 0.788 [0.741, 0.829] |
| DINOv2 patch signs (untrained) | 0.091 [0.048, 0.141] | 0.007 [0.004, 0.010] | 0.704 [0.661, 0.745] |
| Sharpness only | 0.017 [0.000, 0.040] | 0.008 [0.005, 0.011] | 0.733 [0.700, 0.767] |
| MADPHash-lite (reduced) | 0.714 [0.647, 0.784] | 0.012 [0.008, 0.016] | 0.892 [0.851, 0.926] |

### tgif2_external_test: all real edits
2803 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.184 [0.159, 0.211] | 0.009 [0.006, 0.014] | 0.699 [0.675, 0.723] |
| IS-MLPH decision head | 0.203 [0.177, 0.231] | 0.014 [0.009, 0.019] | 0.704 [0.680, 0.728] |
| Blockhash | 0.005 [0.002, 0.009] | 0.007 [0.003, 0.010] | 0.622 [0.606, 0.638] |
| rHash | 0.004 [0.001, 0.007] | 0.007 [0.004, 0.011] | 0.595 [0.578, 0.613] |
| ISCC | 0.071 [0.057, 0.087] | 0.003 [0.001, 0.006] | 0.745 [0.729, 0.762] |
| PhotoDNA approximation | 0.123 [0.103, 0.144] | 0.009 [0.005, 0.012] | 0.812 [0.803, 0.822] |
| PDQ | 0.019 [0.011, 0.030] | 0.007 [0.004, 0.011] | 0.715 [0.703, 0.728] |
| DINOv2 CLS signs (untrained) | 0.223 [0.193, 0.256] | 0.012 [0.006, 0.017] | 0.694 [0.671, 0.719] |
| DINOv2 patch signs (untrained) | 0.008 [0.003, 0.014] | 0.008 [0.005, 0.011] | 0.425 [0.403, 0.448] |
| Sharpness only | 0.005 [0.001, 0.011] | 0.006 [0.003, 0.009] | 0.533 [0.513, 0.554] |
| MADPHash-lite (reduced) | 0.372 [0.339, 0.407] | 0.021 [0.015, 0.027] | 0.735 [0.710, 0.760] |

### tgif2_external_test: ambiguous edits only
1811 edits.

| Method | TPR [95% CI] | FPR on these negatives [95% CI] | AUC [95% CI] |
|---|---|---|---|
| IS-MLPH hash | 0.100 [0.075, 0.125] | 0.009 [0.006, 0.014] | 0.647 [0.617, 0.677] |
| IS-MLPH decision head | 0.119 [0.092, 0.146] | 0.014 [0.009, 0.019] | 0.657 [0.626, 0.686] |
| Blockhash | 0.003 [0.001, 0.008] | 0.007 [0.003, 0.010] | 0.601 [0.580, 0.621] |
| rHash | 0.002 [0.000, 0.005] | 0.007 [0.004, 0.011] | 0.568 [0.546, 0.589] |
| ISCC | 0.038 [0.025, 0.051] | 0.003 [0.001, 0.006] | 0.712 [0.692, 0.731] |
| PhotoDNA approximation | 0.072 [0.053, 0.092] | 0.009 [0.005, 0.012] | 0.789 [0.778, 0.800] |
| PDQ | 0.006 [0.002, 0.011] | 0.007 [0.004, 0.011] | 0.690 [0.675, 0.704] |
| DINOv2 CLS signs (untrained) | 0.157 [0.127, 0.191] | 0.012 [0.006, 0.017] | 0.653 [0.624, 0.682] |
| DINOv2 patch signs (untrained) | 0.001 [0.000, 0.002] | 0.008 [0.005, 0.011] | 0.361 [0.336, 0.388] |
| Sharpness only | 0.002 [0.000, 0.006] | 0.006 [0.003, 0.009] | 0.507 [0.483, 0.531] |
| MADPHash-lite (reduced) | 0.285 [0.249, 0.325] | 0.021 [0.015, 0.027] | 0.676 [0.645, 0.707] |

## Same pairs: IS-MLPH against sharpness alone
Source: `outputs/eval/main/scores.parquet`

Every comparison is clearly better than sharpness alone. This rules out that one cue, but not every possible shortcut.

| Set | Negatives | Method | AUC difference [95% CI] | Against sharpness |
|---|---|---|---|---|
| magicbrush_later | all benign | IS-MLPH hash | 0.136 [0.110, 0.162] | clearly better |
| magicbrush_later | all benign | IS-MLPH decision head | 0.132 [0.107, 0.158] | clearly better |
| magicbrush_later | size_match only | IS-MLPH hash | 0.047 [0.027, 0.069] | clearly better |
| magicbrush_later | size_match only | IS-MLPH decision head | 0.059 [0.038, 0.080] | clearly better |
| magicbrush_turn1 | all benign | IS-MLPH hash | 0.063 [0.044, 0.081] | clearly better |
| magicbrush_turn1 | all benign | IS-MLPH decision head | 0.031 [0.009, 0.050] | clearly better |
| magicbrush_turn1 | size_match only | IS-MLPH hash | 0.022 [0.007, 0.037] | clearly better |
| magicbrush_turn1 | size_match only | IS-MLPH decision head | 0.026 [0.011, 0.040] | clearly better |
| opensdi_external_test | all benign | IS-MLPH hash | 0.107 [0.079, 0.134] | clearly better |
| opensdi_external_test | all benign | IS-MLPH decision head | 0.112 [0.086, 0.138] | clearly better |
| opensdi_external_test | size_match only | IS-MLPH hash | 0.037 [0.018, 0.058] | clearly better |
| opensdi_external_test | size_match only | IS-MLPH decision head | 0.048 [0.030, 0.068] | clearly better |
| sagi_d_test | all benign | IS-MLPH hash | 0.136 [0.121, 0.152] | clearly better |
| sagi_d_test | all benign | IS-MLPH decision head | 0.135 [0.120, 0.150] | clearly better |
| sagi_d_test | size_match only | IS-MLPH hash | 0.020 [0.011, 0.029] | clearly better |
| sagi_d_test | size_match only | IS-MLPH decision head | 0.022 [0.014, 0.031] | clearly better |
| tgif2_external_test | all benign | IS-MLPH hash | 0.213 [0.182, 0.244] | clearly better |
| tgif2_external_test | all benign | IS-MLPH decision head | 0.209 [0.179, 0.239] | clearly better |
| tgif2_external_test | size_match only | IS-MLPH hash | 0.480 [0.441, 0.524] | clearly better |
| tgif2_external_test | size_match only | IS-MLPH decision head | 0.486 [0.449, 0.531] | clearly better |

## Same pairs: IS-MLPH hash score against every baseline
Source: `outputs/eval/main/scores.parquet`

IS-MLPH hash score minus each baseline. **Every** baseline is listed, so none is picked by its result. This table was added after the main test results had been seen. Intervals are not corrected for the number of comparisons. Verdicts: `{"clearly better": 32, "clearly worse": 13, "no clear difference": 9}`.

| Set | Negatives | Baseline | AUC difference [95% CI] | IS-MLPH hash score is |
|---|---|---|---|---|
| magicbrush_later | benign | Blockhash | 0.067 [0.044, 0.091] | clearly better |
| magicbrush_later | benign | rHash | 0.079 [0.058, 0.104] | clearly better |
| magicbrush_later | benign | ISCC | -0.030 [-0.054, -0.008] | clearly worse |
| magicbrush_later | benign | PhotoDNA approximation | -0.071 [-0.090, -0.052] | clearly worse |
| magicbrush_later | benign | PDQ | -0.028 [-0.046, -0.009] | clearly worse |
| magicbrush_later | benign | DINOv2 CLS signs (untrained) | 0.030 [0.012, 0.049] | clearly better |
| magicbrush_later | benign | DINOv2 patch signs (untrained) | 0.121 [0.103, 0.140] | clearly better |
| magicbrush_later | benign | MADPHash-lite (reduced) | -0.094 [-0.116, -0.073] | clearly worse |
| magicbrush_later | benign | Sharpness only | 0.136 [0.110, 0.162] | clearly better |
| magicbrush_turn1 | benign | Blockhash | 0.110 [0.092, 0.130] | clearly better |
| magicbrush_turn1 | benign | rHash | 0.114 [0.096, 0.131] | clearly better |
| magicbrush_turn1 | benign | ISCC | 0.018 [0.001, 0.035] | clearly better |
| magicbrush_turn1 | benign | PhotoDNA approximation | -0.014 [-0.028, 0.000] | no clear difference |
| magicbrush_turn1 | benign | PDQ | 0.033 [0.019, 0.048] | clearly better |
| magicbrush_turn1 | benign | DINOv2 CLS signs (untrained) | 0.052 [0.038, 0.065] | clearly better |
| magicbrush_turn1 | benign | DINOv2 patch signs (untrained) | 0.128 [0.113, 0.143] | clearly better |
| magicbrush_turn1 | benign | MADPHash-lite (reduced) | -0.051 [-0.067, -0.037] | clearly worse |
| magicbrush_turn1 | benign | Sharpness only | 0.063 [0.044, 0.081] | clearly better |
| opensdi_external_test | benign | Blockhash | 0.098 [0.072, 0.123] | clearly better |
| opensdi_external_test | benign | rHash | 0.105 [0.081, 0.130] | clearly better |
| opensdi_external_test | benign | ISCC | 0.010 [-0.017, 0.034] | no clear difference |
| opensdi_external_test | benign | PhotoDNA approximation | -0.034 [-0.057, -0.013] | clearly worse |
| opensdi_external_test | benign | PDQ | 0.026 [0.002, 0.048] | clearly better |
| opensdi_external_test | benign | DINOv2 CLS signs (untrained) | -0.006 [-0.022, 0.010] | no clear difference |
| opensdi_external_test | benign | DINOv2 patch signs (untrained) | 0.135 [0.115, 0.155] | clearly better |
| opensdi_external_test | benign | MADPHash-lite (reduced) | -0.067 [-0.090, -0.045] | clearly worse |
| opensdi_external_test | benign | Sharpness only | 0.107 [0.079, 0.134] | clearly better |
| sagi_d_test | benign | Blockhash | 0.080 [0.067, 0.094] | clearly better |
| sagi_d_test | benign | rHash | 0.070 [0.059, 0.081] | clearly better |
| sagi_d_test | benign | ISCC | 0.024 [0.014, 0.035] | clearly better |
| sagi_d_test | benign | PhotoDNA approximation | 0.003 [-0.005, 0.011] | no clear difference |
| sagi_d_test | benign | PDQ | 0.056 [0.046, 0.066] | clearly better |
| sagi_d_test | benign | DINOv2 CLS signs (untrained) | 0.017 [0.008, 0.025] | clearly better |
| sagi_d_test | benign | DINOv2 patch signs (untrained) | 0.054 [0.043, 0.064] | clearly better |
| sagi_d_test | benign | MADPHash-lite (reduced) | -0.017 [-0.024, -0.009] | clearly worse |
| sagi_d_test | benign | Sharpness only | 0.136 [0.121, 0.152] | clearly better |
| sagi_d_test | harmless_regen | Blockhash | 0.006 [-0.007, 0.020] | no clear difference |
| sagi_d_test | harmless_regen | rHash | -0.008 [-0.018, 0.002] | no clear difference |
| sagi_d_test | harmless_regen | ISCC | -0.022 [-0.034, -0.012] | clearly worse |
| sagi_d_test | harmless_regen | PhotoDNA approximation | -0.037 [-0.048, -0.026] | clearly worse |
| sagi_d_test | harmless_regen | PDQ | -0.033 [-0.044, -0.023] | clearly worse |
| sagi_d_test | harmless_regen | DINOv2 CLS signs (untrained) | 0.005 [-0.004, 0.014] | no clear difference |
| sagi_d_test | harmless_regen | DINOv2 patch signs (untrained) | 0.011 [0.001, 0.021] | clearly better |
| sagi_d_test | harmless_regen | MADPHash-lite (reduced) | -0.007 [-0.015, 0.003] | no clear difference |
| sagi_d_test | harmless_regen | Sharpness only | 0.266 [0.238, 0.297] | clearly better |
| tgif2_external_test | benign | Blockhash | 0.132 [0.102, 0.161] | clearly better |
| tgif2_external_test | benign | rHash | 0.147 [0.117, 0.176] | clearly better |
| tgif2_external_test | benign | ISCC | -0.012 [-0.037, 0.011] | no clear difference |
| tgif2_external_test | benign | PhotoDNA approximation | -0.061 [-0.086, -0.036] | clearly worse |
| tgif2_external_test | benign | PDQ | 0.031 [0.004, 0.055] | clearly better |
| tgif2_external_test | benign | DINOv2 CLS signs (untrained) | 0.025 [0.004, 0.045] | clearly better |
| tgif2_external_test | benign | DINOv2 patch signs (untrained) | 0.250 [0.225, 0.274] | clearly better |
| tgif2_external_test | benign | MADPHash-lite (reduced) | -0.050 [-0.079, -0.018] | clearly worse |
| tgif2_external_test | benign | Sharpness only | 0.213 [0.182, 0.244] | clearly better |

## Hardest-of-N attacker
Source: `outputs/eval/main/attacker.csv`

Evasion: lower is better. N is the number of semantic edits per reference.

| set | method | refs | mean_n | max_n | evasion_all_edits | evasion_hardest | refs_n_2_or_more | evasion_hardest_n_2_or_more |
|---|---|---|---|---|---|---|---|---|
| magicbrush_later | IS-MLPH hash | 383 | 1.000 | 1 | 0.676 | 0.676 | 0 | n/a |
| magicbrush_later | IS-MLPH decision head | 383 | 1.000 | 1 | 0.687 | 0.687 | 0 | n/a |
| magicbrush_later | Blockhash | 383 | 1.000 | 1 | 0.880 | 0.880 | 0 | n/a |
| magicbrush_later | rHash | 383 | 1.000 | 1 | 0.919 | 0.919 | 0 | n/a |
| magicbrush_later | ISCC | 383 | 1.000 | 1 | 0.791 | 0.791 | 0 | n/a |
| magicbrush_later | PhotoDNA approximation | 383 | 1.000 | 1 | 0.645 | 0.645 | 0 | n/a |
| magicbrush_later | PDQ | 383 | 1.000 | 1 | 0.950 | 0.950 | 0 | n/a |
| magicbrush_later | DINOv2 CLS signs (untrained) | 383 | 1.000 | 1 | 0.695 | 0.695 | 0 | n/a |
| magicbrush_later | DINOv2 patch signs (untrained) | 383 | 1.000 | 1 | 0.896 | 0.896 | 0 | n/a |
| magicbrush_later | Sharpness only | 383 | 1.000 | 1 | 0.990 | 0.990 | 0 | n/a |
| magicbrush_later | MADPHash-lite (reduced) | 383 | 1.000 | 1 | 0.360 | 0.360 | 0 | n/a |
| magicbrush_turn1 | IS-MLPH hash | 443 | 1.000 | 1 | 0.535 | 0.535 | 0 | n/a |
| magicbrush_turn1 | IS-MLPH decision head | 443 | 1.000 | 1 | 0.567 | 0.567 | 0 | n/a |
| magicbrush_turn1 | Blockhash | 443 | 1.000 | 1 | 0.869 | 0.869 | 0 | n/a |
| magicbrush_turn1 | rHash | 443 | 1.000 | 1 | 0.912 | 0.912 | 0 | n/a |
| magicbrush_turn1 | ISCC | 443 | 1.000 | 1 | 0.738 | 0.738 | 0 | n/a |
| magicbrush_turn1 | PhotoDNA approximation | 443 | 1.000 | 1 | 0.580 | 0.580 | 0 | n/a |
| magicbrush_turn1 | PDQ | 443 | 1.000 | 1 | 0.894 | 0.894 | 0 | n/a |
| magicbrush_turn1 | DINOv2 CLS signs (untrained) | 443 | 1.000 | 1 | 0.571 | 0.571 | 0 | n/a |
| magicbrush_turn1 | DINOv2 patch signs (untrained) | 443 | 1.000 | 1 | 0.880 | 0.880 | 0 | n/a |
| magicbrush_turn1 | Sharpness only | 443 | 1.000 | 1 | 0.984 | 0.984 | 0 | n/a |
| magicbrush_turn1 | MADPHash-lite (reduced) | 443 | 1.000 | 1 | 0.275 | 0.275 | 0 | n/a |
| opensdi_external_test | IS-MLPH hash | 303 | 1.000 | 1 | 0.465 | 0.465 | 0 | n/a |
| opensdi_external_test | IS-MLPH decision head | 303 | 1.000 | 1 | 0.432 | 0.432 | 0 | n/a |
| opensdi_external_test | Blockhash | 303 | 1.000 | 1 | 0.888 | 0.888 | 0 | n/a |
| opensdi_external_test | rHash | 303 | 1.000 | 1 | 0.898 | 0.898 | 0 | n/a |
| opensdi_external_test | ISCC | 303 | 1.000 | 1 | 0.789 | 0.789 | 0 | n/a |
| opensdi_external_test | PhotoDNA approximation | 303 | 1.000 | 1 | 0.630 | 0.630 | 0 | n/a |
| opensdi_external_test | PDQ | 303 | 1.000 | 1 | 0.931 | 0.931 | 0 | n/a |
| opensdi_external_test | DINOv2 CLS signs (untrained) | 303 | 1.000 | 1 | 0.393 | 0.393 | 0 | n/a |
| opensdi_external_test | DINOv2 patch signs (untrained) | 303 | 1.000 | 1 | 0.789 | 0.789 | 0 | n/a |
| opensdi_external_test | Sharpness only | 303 | 1.000 | 1 | 0.983 | 0.983 | 0 | n/a |
| opensdi_external_test | MADPHash-lite (reduced) | 303 | 1.000 | 1 | 0.271 | 0.271 | 0 | n/a |
| sagi_d_test | IS-MLPH hash | 347 | 1.513 | 4 | 0.143 | 0.216 | 112 | 0.161 |
| sagi_d_test | IS-MLPH decision head | 347 | 1.513 | 4 | 0.152 | 0.219 | 112 | 0.205 |
| sagi_d_test | Blockhash | 347 | 1.513 | 4 | 0.581 | 0.680 | 112 | 0.768 |
| sagi_d_test | rHash | 347 | 1.513 | 4 | 0.623 | 0.732 | 112 | 0.723 |
| sagi_d_test | ISCC | 347 | 1.513 | 4 | 0.446 | 0.556 | 112 | 0.625 |
| sagi_d_test | PhotoDNA approximation | 347 | 1.513 | 4 | 0.221 | 0.300 | 112 | 0.268 |
| sagi_d_test | PDQ | 347 | 1.513 | 4 | 0.684 | 0.744 | 112 | 0.866 |
| sagi_d_test | DINOv2 CLS signs (untrained) | 347 | 1.513 | 4 | 0.255 | 0.314 | 112 | 0.339 |
| sagi_d_test | DINOv2 patch signs (untrained) | 347 | 1.513 | 4 | 0.438 | 0.536 | 112 | 0.527 |
| sagi_d_test | Sharpness only | 347 | 1.513 | 4 | 0.876 | 0.885 | 112 | 0.964 |
| sagi_d_test | MADPHash-lite (reduced) | 347 | 1.513 | 4 | 0.055 | 0.084 | 112 | 0.009 |
| tgif2_external_test | IS-MLPH hash | 245 | 4.049 | 9 | 0.661 | 0.845 | 201 | 0.886 |
| tgif2_external_test | IS-MLPH decision head | 245 | 4.049 | 9 | 0.643 | 0.845 | 201 | 0.886 |
| tgif2_external_test | Blockhash | 245 | 4.049 | 9 | 0.992 | 1.000 | 201 | 1.000 |
| tgif2_external_test | rHash | 245 | 4.049 | 9 | 0.994 | 1.000 | 201 | 1.000 |
| tgif2_external_test | ISCC | 245 | 4.049 | 9 | 0.869 | 0.939 | 201 | 0.950 |
| tgif2_external_test | PhotoDNA approximation | 245 | 4.049 | 9 | 0.782 | 0.894 | 201 | 0.915 |
| tgif2_external_test | PDQ | 245 | 4.049 | 9 | 0.957 | 0.988 | 201 | 0.995 |
| tgif2_external_test | DINOv2 CLS signs (untrained) | 245 | 4.049 | 9 | 0.658 | 0.824 | 201 | 0.861 |
| tgif2_external_test | DINOv2 patch signs (untrained) | 245 | 4.049 | 9 | 0.979 | 0.996 | 201 | 0.995 |
| tgif2_external_test | Sharpness only | 245 | 4.049 | 9 | 0.989 | 0.996 | 201 | 0.995 |
| tgif2_external_test | MADPHash-lite (reduced) | 245 | 4.049 | 9 | 0.469 | 0.682 | 201 | 0.721 |

## Edited area
Source: `outputs/eval/main/area.csv`

| set | area | edits | method | tpr | auc |
|---|---|---|---|---|---|
| magicbrush_later | 0-1% | 10 | IS-MLPH hash | 0.000 | 0.523 |
| magicbrush_later | 0-1% | 10 | IS-MLPH decision head | 0.000 | 0.508 |
| magicbrush_later | 0-1% | 10 | Blockhash | 0.000 | 0.434 |
| magicbrush_later | 0-1% | 10 | rHash | 0.000 | 0.415 |
| magicbrush_later | 0-1% | 10 | ISCC | 0.000 | 0.543 |
| magicbrush_later | 0-1% | 10 | PhotoDNA approximation | 0.000 | 0.680 |
| magicbrush_later | 0-1% | 10 | PDQ | 0.000 | 0.701 |
| magicbrush_later | 0-1% | 10 | DINOv2 CLS signs (untrained) | 0.000 | 0.420 |
| magicbrush_later | 0-1% | 10 | DINOv2 patch signs (untrained) | 0.000 | 0.259 |
| magicbrush_later | 0-1% | 10 | Sharpness only | 0.000 | 0.402 |
| magicbrush_later | 0-1% | 10 | MADPHash-lite (reduced) | 0.100 | 0.602 |
| magicbrush_later | 1-3% | 37 | IS-MLPH hash | 0.027 | 0.643 |
| magicbrush_later | 1-3% | 37 | IS-MLPH decision head | 0.027 | 0.650 |
| magicbrush_later | 1-3% | 37 | Blockhash | 0.000 | 0.534 |
| magicbrush_later | 1-3% | 37 | rHash | 0.000 | 0.490 |
| magicbrush_later | 1-3% | 37 | ISCC | 0.000 | 0.623 |
| magicbrush_later | 1-3% | 37 | PhotoDNA approximation | 0.000 | 0.758 |
| magicbrush_later | 1-3% | 37 | PDQ | 0.000 | 0.745 |
| magicbrush_later | 1-3% | 37 | DINOv2 CLS signs (untrained) | 0.054 | 0.618 |
| magicbrush_later | 1-3% | 37 | DINOv2 patch signs (untrained) | 0.000 | 0.367 |
| magicbrush_later | 1-3% | 37 | Sharpness only | 0.000 | 0.521 |
| magicbrush_later | 1-3% | 37 | MADPHash-lite (reduced) | 0.108 | 0.747 |
| magicbrush_later | 3-5% | 49 | IS-MLPH hash | 0.143 | 0.779 |
| magicbrush_later | 3-5% | 49 | IS-MLPH decision head | 0.163 | 0.758 |
| magicbrush_later | 3-5% | 49 | Blockhash | 0.000 | 0.711 |
| magicbrush_later | 3-5% | 49 | rHash | 0.000 | 0.674 |
| magicbrush_later | 3-5% | 49 | ISCC | 0.020 | 0.827 |
| magicbrush_later | 3-5% | 49 | PhotoDNA approximation | 0.020 | 0.840 |
| magicbrush_later | 3-5% | 49 | PDQ | 0.000 | 0.821 |
| magicbrush_later | 3-5% | 49 | DINOv2 CLS signs (untrained) | 0.163 | 0.727 |
| magicbrush_later | 3-5% | 49 | DINOv2 patch signs (untrained) | 0.000 | 0.541 |
| magicbrush_later | 3-5% | 49 | Sharpness only | 0.000 | 0.630 |
| magicbrush_later | 3-5% | 49 | MADPHash-lite (reduced) | 0.408 | 0.898 |
| magicbrush_later | 5-10% | 108 | IS-MLPH hash | 0.185 | 0.796 |
| magicbrush_later | 5-10% | 108 | IS-MLPH decision head | 0.157 | 0.795 |
| magicbrush_later | 5-10% | 108 | Blockhash | 0.009 | 0.703 |
| magicbrush_later | 5-10% | 108 | rHash | 0.009 | 0.714 |
| magicbrush_later | 5-10% | 108 | ISCC | 0.065 | 0.862 |
| magicbrush_later | 5-10% | 108 | PhotoDNA approximation | 0.130 | 0.899 |
| magicbrush_later | 5-10% | 108 | PDQ | 0.009 | 0.840 |
| magicbrush_later | 5-10% | 108 | DINOv2 CLS signs (untrained) | 0.204 | 0.762 |
| magicbrush_later | 5-10% | 108 | DINOv2 patch signs (untrained) | 0.009 | 0.671 |
| magicbrush_later | 5-10% | 108 | Sharpness only | 0.000 | 0.683 |
| magicbrush_later | 5-10% | 108 | MADPHash-lite (reduced) | 0.593 | 0.946 |
| magicbrush_later | 10-15% | 49 | IS-MLPH hash | 0.449 | 0.919 |
| magicbrush_later | 10-15% | 49 | IS-MLPH decision head | 0.327 | 0.912 |
| magicbrush_later | 10-15% | 49 | Blockhash | 0.020 | 0.807 |
| magicbrush_later | 10-15% | 49 | rHash | 0.000 | 0.803 |
| magicbrush_later | 10-15% | 49 | ISCC | 0.122 | 0.908 |
| magicbrush_later | 10-15% | 49 | PhotoDNA approximation | 0.367 | 0.951 |
| magicbrush_later | 10-15% | 49 | PDQ | 0.000 | 0.877 |
| magicbrush_later | 10-15% | 49 | DINOv2 CLS signs (untrained) | 0.204 | 0.856 |
| magicbrush_later | 10-15% | 49 | DINOv2 patch signs (untrained) | 0.000 | 0.794 |
| magicbrush_later | 10-15% | 49 | Sharpness only | 0.000 | 0.760 |
| magicbrush_later | 10-15% | 49 | MADPHash-lite (reduced) | 0.755 | 0.983 |
| magicbrush_later | over 15% | 130 | IS-MLPH hash | 0.569 | 0.948 |
| magicbrush_later | over 15% | 130 | IS-MLPH decision head | 0.600 | 0.947 |
| magicbrush_later | over 15% | 130 | Blockhash | 0.338 | 0.934 |
| magicbrush_later | over 15% | 130 | rHash | 0.231 | 0.919 |
| magicbrush_later | over 15% | 130 | ISCC | 0.508 | 0.973 |
| magicbrush_later | over 15% | 130 | PhotoDNA approximation | 0.792 | 0.992 |
| magicbrush_later | over 15% | 130 | PDQ | 0.138 | 0.950 |
| magicbrush_later | over 15% | 130 | DINOv2 CLS signs (untrained) | 0.577 | 0.944 |
| magicbrush_later | over 15% | 130 | DINOv2 patch signs (untrained) | 0.300 | 0.931 |
| magicbrush_later | over 15% | 130 | Sharpness only | 0.031 | 0.801 |
| magicbrush_later | over 15% | 130 | MADPHash-lite (reduced) | 0.915 | 0.995 |
| magicbrush_turn1 | 0-1% | 14 | IS-MLPH hash | 0.000 | 0.733 |
| magicbrush_turn1 | 0-1% | 14 | IS-MLPH decision head | 0.000 | 0.656 |
| magicbrush_turn1 | 0-1% | 14 | Blockhash | 0.000 | 0.390 |
| magicbrush_turn1 | 0-1% | 14 | rHash | 0.000 | 0.460 |
| magicbrush_turn1 | 0-1% | 14 | ISCC | 0.000 | 0.611 |
| magicbrush_turn1 | 0-1% | 14 | PhotoDNA approximation | 0.000 | 0.714 |
| magicbrush_turn1 | 0-1% | 14 | PDQ | 0.000 | 0.704 |
| magicbrush_turn1 | 0-1% | 14 | DINOv2 CLS signs (untrained) | 0.071 | 0.613 |
| magicbrush_turn1 | 0-1% | 14 | DINOv2 patch signs (untrained) | 0.000 | 0.417 |
| magicbrush_turn1 | 0-1% | 14 | Sharpness only | 0.000 | 0.854 |
| magicbrush_turn1 | 0-1% | 14 | MADPHash-lite (reduced) | 0.286 | 0.746 |
| magicbrush_turn1 | 1-3% | 58 | IS-MLPH hash | 0.069 | 0.762 |
| magicbrush_turn1 | 1-3% | 58 | IS-MLPH decision head | 0.052 | 0.673 |
| magicbrush_turn1 | 1-3% | 58 | Blockhash | 0.000 | 0.587 |
| magicbrush_turn1 | 1-3% | 58 | rHash | 0.000 | 0.601 |
| magicbrush_turn1 | 1-3% | 58 | ISCC | 0.017 | 0.708 |
| magicbrush_turn1 | 1-3% | 58 | PhotoDNA approximation | 0.000 | 0.771 |
| magicbrush_turn1 | 1-3% | 58 | PDQ | 0.000 | 0.754 |
| magicbrush_turn1 | 1-3% | 58 | DINOv2 CLS signs (untrained) | 0.103 | 0.652 |
| magicbrush_turn1 | 1-3% | 58 | DINOv2 patch signs (untrained) | 0.000 | 0.522 |
| magicbrush_turn1 | 1-3% | 58 | Sharpness only | 0.000 | 0.843 |
| magicbrush_turn1 | 1-3% | 58 | MADPHash-lite (reduced) | 0.190 | 0.827 |
| magicbrush_turn1 | 3-5% | 48 | IS-MLPH hash | 0.146 | 0.850 |
| magicbrush_turn1 | 3-5% | 48 | IS-MLPH decision head | 0.104 | 0.779 |
| magicbrush_turn1 | 3-5% | 48 | Blockhash | 0.000 | 0.672 |
| magicbrush_turn1 | 3-5% | 48 | rHash | 0.000 | 0.647 |
| magicbrush_turn1 | 3-5% | 48 | ISCC | 0.000 | 0.761 |
| magicbrush_turn1 | 3-5% | 48 | PhotoDNA approximation | 0.042 | 0.829 |
| magicbrush_turn1 | 3-5% | 48 | PDQ | 0.000 | 0.788 |
| magicbrush_turn1 | 3-5% | 48 | DINOv2 CLS signs (untrained) | 0.104 | 0.734 |
| magicbrush_turn1 | 3-5% | 48 | DINOv2 patch signs (untrained) | 0.000 | 0.609 |
| magicbrush_turn1 | 3-5% | 48 | Sharpness only | 0.000 | 0.828 |
| magicbrush_turn1 | 3-5% | 48 | MADPHash-lite (reduced) | 0.375 | 0.928 |
| magicbrush_turn1 | 5-10% | 85 | IS-MLPH hash | 0.388 | 0.889 |
| magicbrush_turn1 | 5-10% | 85 | IS-MLPH decision head | 0.318 | 0.861 |
| magicbrush_turn1 | 5-10% | 85 | Blockhash | 0.000 | 0.766 |
| magicbrush_turn1 | 5-10% | 85 | rHash | 0.000 | 0.755 |
| magicbrush_turn1 | 5-10% | 85 | ISCC | 0.141 | 0.898 |
| magicbrush_turn1 | 5-10% | 85 | PhotoDNA approximation | 0.212 | 0.915 |
| magicbrush_turn1 | 5-10% | 85 | PDQ | 0.035 | 0.846 |
| magicbrush_turn1 | 5-10% | 85 | DINOv2 CLS signs (untrained) | 0.306 | 0.824 |
| magicbrush_turn1 | 5-10% | 85 | DINOv2 patch signs (untrained) | 0.000 | 0.729 |
| magicbrush_turn1 | 5-10% | 85 | Sharpness only | 0.012 | 0.834 |
| magicbrush_turn1 | 5-10% | 85 | MADPHash-lite (reduced) | 0.753 | 0.986 |
| magicbrush_turn1 | 10-15% | 72 | IS-MLPH hash | 0.528 | 0.933 |
| magicbrush_turn1 | 10-15% | 72 | IS-MLPH decision head | 0.486 | 0.920 |
| magicbrush_turn1 | 10-15% | 72 | Blockhash | 0.028 | 0.832 |
| magicbrush_turn1 | 10-15% | 72 | rHash | 0.000 | 0.827 |
| magicbrush_turn1 | 10-15% | 72 | ISCC | 0.250 | 0.959 |
| magicbrush_turn1 | 10-15% | 72 | PhotoDNA approximation | 0.458 | 0.976 |
| magicbrush_turn1 | 10-15% | 72 | PDQ | 0.056 | 0.903 |
| magicbrush_turn1 | 10-15% | 72 | DINOv2 CLS signs (untrained) | 0.389 | 0.903 |
| magicbrush_turn1 | 10-15% | 72 | DINOv2 patch signs (untrained) | 0.000 | 0.831 |
| magicbrush_turn1 | 10-15% | 72 | Sharpness only | 0.000 | 0.806 |
| magicbrush_turn1 | 10-15% | 72 | MADPHash-lite (reduced) | 0.889 | 0.996 |
| magicbrush_turn1 | over 15% | 166 | IS-MLPH hash | 0.747 | 0.983 |
| magicbrush_turn1 | over 15% | 166 | IS-MLPH decision head | 0.735 | 0.974 |
| magicbrush_turn1 | over 15% | 166 | Blockhash | 0.337 | 0.939 |
| magicbrush_turn1 | over 15% | 166 | rHash | 0.235 | 0.932 |
| magicbrush_turn1 | over 15% | 166 | ISCC | 0.512 | 0.976 |
| magicbrush_turn1 | over 15% | 166 | PhotoDNA approximation | 0.801 | 0.994 |
| magicbrush_turn1 | over 15% | 166 | PDQ | 0.241 | 0.953 |
| magicbrush_turn1 | over 15% | 166 | DINOv2 CLS signs (untrained) | 0.747 | 0.974 |
| magicbrush_turn1 | over 15% | 166 | DINOv2 patch signs (untrained) | 0.319 | 0.949 |
| magicbrush_turn1 | over 15% | 166 | Sharpness only | 0.036 | 0.865 |
| magicbrush_turn1 | over 15% | 166 | MADPHash-lite (reduced) | 0.964 | 0.996 |
| opensdi_external_test | 0-1% | 0 | IS-MLPH hash | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | IS-MLPH decision head | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | Blockhash | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | rHash | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | ISCC | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | PhotoDNA approximation | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | PDQ | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | DINOv2 CLS signs (untrained) | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | DINOv2 patch signs (untrained) | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | Sharpness only | n/a | n/a |
| opensdi_external_test | 0-1% | 0 | MADPHash-lite (reduced) | n/a | n/a |
| opensdi_external_test | 1-3% | 76 | IS-MLPH hash | 0.158 | 0.637 |
| opensdi_external_test | 1-3% | 76 | IS-MLPH decision head | 0.158 | 0.657 |
| opensdi_external_test | 1-3% | 76 | Blockhash | 0.000 | 0.593 |
| opensdi_external_test | 1-3% | 76 | rHash | 0.000 | 0.563 |
| opensdi_external_test | 1-3% | 76 | ISCC | 0.013 | 0.683 |
| opensdi_external_test | 1-3% | 76 | PhotoDNA approximation | 0.000 | 0.789 |
| opensdi_external_test | 1-3% | 76 | PDQ | 0.000 | 0.751 |
| opensdi_external_test | 1-3% | 76 | DINOv2 CLS signs (untrained) | 0.237 | 0.657 |
| opensdi_external_test | 1-3% | 76 | DINOv2 patch signs (untrained) | 0.000 | 0.433 |
| opensdi_external_test | 1-3% | 76 | Sharpness only | 0.000 | 0.697 |
| opensdi_external_test | 1-3% | 76 | MADPHash-lite (reduced) | 0.355 | 0.777 |
| opensdi_external_test | 3-5% | 41 | IS-MLPH hash | 0.317 | 0.865 |
| opensdi_external_test | 3-5% | 41 | IS-MLPH decision head | 0.390 | 0.861 |
| opensdi_external_test | 3-5% | 41 | Blockhash | 0.000 | 0.713 |
| opensdi_external_test | 3-5% | 41 | rHash | 0.000 | 0.677 |
| opensdi_external_test | 3-5% | 41 | ISCC | 0.073 | 0.793 |
| opensdi_external_test | 3-5% | 41 | PhotoDNA approximation | 0.098 | 0.839 |
| opensdi_external_test | 3-5% | 41 | PDQ | 0.024 | 0.791 |
| opensdi_external_test | 3-5% | 41 | DINOv2 CLS signs (untrained) | 0.488 | 0.837 |
| opensdi_external_test | 3-5% | 41 | DINOv2 patch signs (untrained) | 0.000 | 0.579 |
| opensdi_external_test | 3-5% | 41 | Sharpness only | 0.000 | 0.704 |
| opensdi_external_test | 3-5% | 41 | MADPHash-lite (reduced) | 0.610 | 0.942 |
| opensdi_external_test | 5-10% | 45 | IS-MLPH hash | 0.422 | 0.876 |
| opensdi_external_test | 5-10% | 45 | IS-MLPH decision head | 0.467 | 0.877 |
| opensdi_external_test | 5-10% | 45 | Blockhash | 0.000 | 0.715 |
| opensdi_external_test | 5-10% | 45 | rHash | 0.000 | 0.717 |
| opensdi_external_test | 5-10% | 45 | ISCC | 0.156 | 0.875 |
| opensdi_external_test | 5-10% | 45 | PhotoDNA approximation | 0.178 | 0.895 |
| opensdi_external_test | 5-10% | 45 | PDQ | 0.000 | 0.833 |
| opensdi_external_test | 5-10% | 45 | DINOv2 CLS signs (untrained) | 0.600 | 0.903 |
| opensdi_external_test | 5-10% | 45 | DINOv2 patch signs (untrained) | 0.022 | 0.735 |
| opensdi_external_test | 5-10% | 45 | Sharpness only | 0.000 | 0.693 |
| opensdi_external_test | 5-10% | 45 | MADPHash-lite (reduced) | 0.711 | 0.971 |
| opensdi_external_test | 10-15% | 26 | IS-MLPH hash | 0.654 | 0.971 |
| opensdi_external_test | 10-15% | 26 | IS-MLPH decision head | 0.692 | 0.973 |
| opensdi_external_test | 10-15% | 26 | Blockhash | 0.038 | 0.818 |
| opensdi_external_test | 10-15% | 26 | rHash | 0.000 | 0.834 |
| opensdi_external_test | 10-15% | 26 | ISCC | 0.192 | 0.938 |
| opensdi_external_test | 10-15% | 26 | PhotoDNA approximation | 0.500 | 0.954 |
| opensdi_external_test | 10-15% | 26 | PDQ | 0.000 | 0.855 |
| opensdi_external_test | 10-15% | 26 | DINOv2 CLS signs (untrained) | 0.654 | 0.953 |
| opensdi_external_test | 10-15% | 26 | DINOv2 patch signs (untrained) | 0.038 | 0.836 |
| opensdi_external_test | 10-15% | 26 | Sharpness only | 0.000 | 0.805 |
| opensdi_external_test | 10-15% | 26 | MADPHash-lite (reduced) | 0.923 | 0.995 |
| opensdi_external_test | over 15% | 115 | IS-MLPH hash | 0.878 | 0.981 |
| opensdi_external_test | over 15% | 115 | IS-MLPH decision head | 0.913 | 0.983 |
| opensdi_external_test | over 15% | 115 | Blockhash | 0.287 | 0.905 |
| opensdi_external_test | over 15% | 115 | rHash | 0.270 | 0.913 |
| opensdi_external_test | over 15% | 115 | ISCC | 0.417 | 0.959 |
| opensdi_external_test | over 15% | 115 | PhotoDNA approximation | 0.757 | 0.977 |
| opensdi_external_test | over 15% | 115 | PDQ | 0.174 | 0.907 |
| opensdi_external_test | over 15% | 115 | DINOv2 CLS signs (untrained) | 0.887 | 0.987 |
| opensdi_external_test | over 15% | 115 | DINOv2 patch signs (untrained) | 0.539 | 0.948 |
| opensdi_external_test | over 15% | 115 | Sharpness only | 0.043 | 0.827 |
| opensdi_external_test | over 15% | 115 | MADPHash-lite (reduced) | 0.983 | 0.997 |
| sagi_d_test | 0-1% | 18 | IS-MLPH hash | 0.111 | 0.685 |
| sagi_d_test | 0-1% | 18 | IS-MLPH decision head | 0.222 | 0.700 |
| sagi_d_test | 0-1% | 18 | Blockhash | 0.000 | 0.485 |
| sagi_d_test | 0-1% | 18 | rHash | 0.000 | 0.538 |
| sagi_d_test | 0-1% | 18 | ISCC | 0.000 | 0.527 |
| sagi_d_test | 0-1% | 18 | PhotoDNA approximation | 0.000 | 0.712 |
| sagi_d_test | 0-1% | 18 | PDQ | 0.000 | 0.679 |
| sagi_d_test | 0-1% | 18 | DINOv2 CLS signs (untrained) | 0.111 | 0.680 |
| sagi_d_test | 0-1% | 18 | DINOv2 patch signs (untrained) | 0.000 | 0.499 |
| sagi_d_test | 0-1% | 18 | Sharpness only | 0.000 | 0.708 |
| sagi_d_test | 0-1% | 18 | MADPHash-lite (reduced) | 0.389 | 0.810 |
| sagi_d_test | 1-3% | 17 | IS-MLPH hash | 0.294 | 0.725 |
| sagi_d_test | 1-3% | 17 | IS-MLPH decision head | 0.235 | 0.729 |
| sagi_d_test | 1-3% | 17 | Blockhash | 0.000 | 0.618 |
| sagi_d_test | 1-3% | 17 | rHash | 0.000 | 0.594 |
| sagi_d_test | 1-3% | 17 | ISCC | 0.000 | 0.776 |
| sagi_d_test | 1-3% | 17 | PhotoDNA approximation | 0.118 | 0.810 |
| sagi_d_test | 1-3% | 17 | PDQ | 0.000 | 0.793 |
| sagi_d_test | 1-3% | 17 | DINOv2 CLS signs (untrained) | 0.176 | 0.729 |
| sagi_d_test | 1-3% | 17 | DINOv2 patch signs (untrained) | 0.000 | 0.554 |
| sagi_d_test | 1-3% | 17 | Sharpness only | 0.000 | 0.646 |
| sagi_d_test | 1-3% | 17 | MADPHash-lite (reduced) | 0.529 | 0.885 |
| sagi_d_test | 3-5% | 14 | IS-MLPH hash | 0.500 | 0.933 |
| sagi_d_test | 3-5% | 14 | IS-MLPH decision head | 0.429 | 0.921 |
| sagi_d_test | 3-5% | 14 | Blockhash | 0.000 | 0.672 |
| sagi_d_test | 3-5% | 14 | rHash | 0.000 | 0.732 |
| sagi_d_test | 3-5% | 14 | ISCC | 0.071 | 0.860 |
| sagi_d_test | 3-5% | 14 | PhotoDNA approximation | 0.143 | 0.874 |
| sagi_d_test | 3-5% | 14 | PDQ | 0.000 | 0.808 |
| sagi_d_test | 3-5% | 14 | DINOv2 CLS signs (untrained) | 0.286 | 0.864 |
| sagi_d_test | 3-5% | 14 | DINOv2 patch signs (untrained) | 0.000 | 0.670 |
| sagi_d_test | 3-5% | 14 | Sharpness only | 0.000 | 0.629 |
| sagi_d_test | 3-5% | 14 | MADPHash-lite (reduced) | 0.643 | 0.955 |
| sagi_d_test | 5-10% | 43 | IS-MLPH hash | 0.581 | 0.956 |
| sagi_d_test | 5-10% | 43 | IS-MLPH decision head | 0.581 | 0.939 |
| sagi_d_test | 5-10% | 43 | Blockhash | 0.023 | 0.780 |
| sagi_d_test | 5-10% | 43 | rHash | 0.000 | 0.795 |
| sagi_d_test | 5-10% | 43 | ISCC | 0.140 | 0.903 |
| sagi_d_test | 5-10% | 43 | PhotoDNA approximation | 0.349 | 0.925 |
| sagi_d_test | 5-10% | 43 | PDQ | 0.023 | 0.841 |
| sagi_d_test | 5-10% | 43 | DINOv2 CLS signs (untrained) | 0.326 | 0.880 |
| sagi_d_test | 5-10% | 43 | DINOv2 patch signs (untrained) | 0.023 | 0.779 |
| sagi_d_test | 5-10% | 43 | Sharpness only | 0.023 | 0.795 |
| sagi_d_test | 5-10% | 43 | MADPHash-lite (reduced) | 0.930 | 0.996 |
| sagi_d_test | 10-15% | 58 | IS-MLPH hash | 0.828 | 0.982 |
| sagi_d_test | 10-15% | 58 | IS-MLPH decision head | 0.810 | 0.981 |
| sagi_d_test | 10-15% | 58 | Blockhash | 0.121 | 0.860 |
| sagi_d_test | 10-15% | 58 | rHash | 0.069 | 0.856 |
| sagi_d_test | 10-15% | 58 | ISCC | 0.241 | 0.936 |
| sagi_d_test | 10-15% | 58 | PhotoDNA approximation | 0.586 | 0.960 |
| sagi_d_test | 10-15% | 58 | PDQ | 0.069 | 0.872 |
| sagi_d_test | 10-15% | 58 | DINOv2 CLS signs (untrained) | 0.569 | 0.946 |
| sagi_d_test | 10-15% | 58 | DINOv2 patch signs (untrained) | 0.121 | 0.876 |
| sagi_d_test | 10-15% | 58 | Sharpness only | 0.069 | 0.828 |
| sagi_d_test | 10-15% | 58 | MADPHash-lite (reduced) | 0.966 | 0.997 |
| sagi_d_test | over 15% | 375 | IS-MLPH hash | 0.968 | 0.998 |
| sagi_d_test | over 15% | 375 | IS-MLPH decision head | 0.957 | 0.998 |
| sagi_d_test | over 15% | 375 | Blockhash | 0.565 | 0.949 |
| sagi_d_test | over 15% | 375 | rHash | 0.517 | 0.959 |
| sagi_d_test | over 15% | 375 | ISCC | 0.720 | 0.985 |
| sagi_d_test | over 15% | 375 | PhotoDNA approximation | 0.949 | 0.997 |
| sagi_d_test | over 15% | 375 | PDQ | 0.429 | 0.952 |
| sagi_d_test | over 15% | 375 | DINOv2 CLS signs (untrained) | 0.893 | 0.992 |
| sagi_d_test | over 15% | 375 | DINOv2 patch signs (untrained) | 0.765 | 0.986 |
| sagi_d_test | over 15% | 375 | Sharpness only | 0.160 | 0.863 |
| sagi_d_test | over 15% | 375 | MADPHash-lite (reduced) | 1.000 | 1.000 |
| tgif2_external_test | 0-1% | 122 | IS-MLPH hash | 0.082 | 0.575 |
| tgif2_external_test | 0-1% | 122 | IS-MLPH decision head | 0.107 | 0.561 |
| tgif2_external_test | 0-1% | 122 | Blockhash | 0.000 | 0.439 |
| tgif2_external_test | 0-1% | 122 | rHash | 0.000 | 0.396 |
| tgif2_external_test | 0-1% | 122 | ISCC | 0.025 | 0.593 |
| tgif2_external_test | 0-1% | 122 | PhotoDNA approximation | 0.041 | 0.712 |
| tgif2_external_test | 0-1% | 122 | PDQ | 0.016 | 0.585 |
| tgif2_external_test | 0-1% | 122 | DINOv2 CLS signs (untrained) | 0.090 | 0.556 |
| tgif2_external_test | 0-1% | 122 | DINOv2 patch signs (untrained) | 0.000 | 0.177 |
| tgif2_external_test | 0-1% | 122 | Sharpness only | 0.008 | 0.370 |
| tgif2_external_test | 0-1% | 122 | MADPHash-lite (reduced) | 0.270 | 0.624 |
| tgif2_external_test | 1-3% | 252 | IS-MLPH hash | 0.139 | 0.680 |
| tgif2_external_test | 1-3% | 252 | IS-MLPH decision head | 0.159 | 0.689 |
| tgif2_external_test | 1-3% | 252 | Blockhash | 0.000 | 0.525 |
| tgif2_external_test | 1-3% | 252 | rHash | 0.000 | 0.502 |
| tgif2_external_test | 1-3% | 252 | ISCC | 0.056 | 0.728 |
| tgif2_external_test | 1-3% | 252 | PhotoDNA approximation | 0.060 | 0.791 |
| tgif2_external_test | 1-3% | 252 | PDQ | 0.028 | 0.685 |
| tgif2_external_test | 1-3% | 252 | DINOv2 CLS signs (untrained) | 0.210 | 0.674 |
| tgif2_external_test | 1-3% | 252 | DINOv2 patch signs (untrained) | 0.004 | 0.351 |
| tgif2_external_test | 1-3% | 252 | Sharpness only | 0.000 | 0.536 |
| tgif2_external_test | 1-3% | 252 | MADPHash-lite (reduced) | 0.258 | 0.720 |
| tgif2_external_test | 3-5% | 108 | IS-MLPH hash | 0.287 | 0.832 |
| tgif2_external_test | 3-5% | 108 | IS-MLPH decision head | 0.296 | 0.820 |
| tgif2_external_test | 3-5% | 108 | Blockhash | 0.000 | 0.638 |
| tgif2_external_test | 3-5% | 108 | rHash | 0.000 | 0.645 |
| tgif2_external_test | 3-5% | 108 | ISCC | 0.102 | 0.809 |
| tgif2_external_test | 3-5% | 108 | PhotoDNA approximation | 0.139 | 0.852 |
| tgif2_external_test | 3-5% | 108 | PDQ | 0.000 | 0.774 |
| tgif2_external_test | 3-5% | 108 | DINOv2 CLS signs (untrained) | 0.343 | 0.798 |
| tgif2_external_test | 3-5% | 108 | DINOv2 patch signs (untrained) | 0.000 | 0.492 |
| tgif2_external_test | 3-5% | 108 | Sharpness only | 0.000 | 0.537 |
| tgif2_external_test | 3-5% | 108 | MADPHash-lite (reduced) | 0.380 | 0.834 |
| tgif2_external_test | 5-10% | 269 | IS-MLPH hash | 0.413 | 0.866 |
| tgif2_external_test | 5-10% | 269 | IS-MLPH decision head | 0.416 | 0.855 |
| tgif2_external_test | 5-10% | 269 | Blockhash | 0.000 | 0.744 |
| tgif2_external_test | 5-10% | 269 | rHash | 0.000 | 0.727 |
| tgif2_external_test | 5-10% | 269 | ISCC | 0.119 | 0.862 |
| tgif2_external_test | 5-10% | 269 | PhotoDNA approximation | 0.230 | 0.894 |
| tgif2_external_test | 5-10% | 269 | PDQ | 0.045 | 0.808 |
| tgif2_external_test | 5-10% | 269 | DINOv2 CLS signs (untrained) | 0.390 | 0.823 |
| tgif2_external_test | 5-10% | 269 | DINOv2 patch signs (untrained) | 0.000 | 0.652 |
| tgif2_external_test | 5-10% | 269 | Sharpness only | 0.015 | 0.619 |
| tgif2_external_test | 5-10% | 269 | MADPHash-lite (reduced) | 0.665 | 0.934 |
| tgif2_external_test | 10-15% | 97 | IS-MLPH hash | 0.474 | 0.904 |
| tgif2_external_test | 10-15% | 97 | IS-MLPH decision head | 0.495 | 0.894 |
| tgif2_external_test | 10-15% | 97 | Blockhash | 0.000 | 0.797 |
| tgif2_external_test | 10-15% | 97 | rHash | 0.000 | 0.791 |
| tgif2_external_test | 10-15% | 97 | ISCC | 0.144 | 0.908 |
| tgif2_external_test | 10-15% | 97 | PhotoDNA approximation | 0.289 | 0.933 |
| tgif2_external_test | 10-15% | 97 | PDQ | 0.103 | 0.872 |
| tgif2_external_test | 10-15% | 97 | DINOv2 CLS signs (untrained) | 0.433 | 0.866 |
| tgif2_external_test | 10-15% | 97 | DINOv2 patch signs (untrained) | 0.062 | 0.771 |
| tgif2_external_test | 10-15% | 97 | Sharpness only | 0.031 | 0.699 |
| tgif2_external_test | 10-15% | 97 | MADPHash-lite (reduced) | 0.753 | 0.969 |
| tgif2_external_test | over 15% | 144 | IS-MLPH hash | 0.715 | 0.937 |
| tgif2_external_test | over 15% | 144 | IS-MLPH decision head | 0.757 | 0.941 |
| tgif2_external_test | over 15% | 144 | Blockhash | 0.056 | 0.856 |
| tgif2_external_test | over 15% | 144 | rHash | 0.042 | 0.861 |
| tgif2_external_test | over 15% | 144 | ISCC | 0.389 | 0.944 |
| tgif2_external_test | over 15% | 144 | PhotoDNA approximation | 0.632 | 0.960 |
| tgif2_external_test | over 15% | 144 | PDQ | 0.083 | 0.882 |
| tgif2_external_test | over 15% | 144 | DINOv2 CLS signs (untrained) | 0.632 | 0.925 |
| tgif2_external_test | over 15% | 144 | DINOv2 patch signs (untrained) | 0.097 | 0.874 |
| tgif2_external_test | over 15% | 144 | Sharpness only | 0.021 | 0.715 |
| tgif2_external_test | over 15% | 144 | MADPHash-lite (reduced) | 0.944 | 0.996 |

## Classes and localization
Source: `outputs/eval/main/extra.json`

```json
{
  "run": "main",
  "ambiguous_left_out": {
    "magicbrush_later": 135,
    "magicbrush_turn1": 92,
    "opensdi_external_test": 120,
    "sagi_d_test": 175,
    "sagi_d_val": 114,
    "tgif2_external_test": 1811
  },
  "baselines_not_available": [
    "neuralhash"
  ],
  "magicbrush_later": {
    "localization_0.5": {
      "iou": 0.052649844977843,
      "f1": 0.07136043959609327,
      "n": 369
    },
    "edits_without_a_half_covered_cell": 14,
    "benign_or_harmless_with_any_cell_flagged": 0.0,
    "classes_present": [
      "benign",
      "semantic_edit"
    ],
    "macro_f1_over_present_classes": 0.6262159970189167,
    "confusion_rows_true_columns_predicted": [
      [
        2461,
        1119,
        46
      ],
      [
        0,
        0,
        0
      ],
      [
        78,
        179,
        126
      ]
    ]
  },
  "magicbrush_turn1": {
    "localization_0.5": {
      "iou": 0.06671884338402546,
      "f1": 0.08860443093351539,
      "n": 416
    },
    "edits_without_a_half_covered_cell": 27,
    "benign_or_harmless_with_any_cell_flagged": 0.000267022696929239,
    "classes_present": [
      "benign",
      "semantic_edit"
    ],
    "macro_f1_over_present_classes": 0.707224084262883,
    "confusion_rows_true_columns_predicted": [
      [
        2697,
        1012,
        36
      ],
      [
        0,
        0,
        0
      ],
      [
        77,
        167,
        199
      ]
    ]
  },
  "opensdi_external_test": {
    "localization_0.5": {
      "iou": 0.12752274480457096,
      "f1": 0.16204531660779958,
      "n": 278
    },
    "edits_without_a_half_covered_cell": 25,
    "benign_or_harmless_with_any_cell_flagged": 0.00033772374197906115,
    "classes_present": [
      "benign",
      "semantic_edit"
    ],
    "macro_f1_over_present_classes": 0.7026195200561287,
    "confusion_rows_true_columns_predicted": [
      [
        1794,
        1113,
        54
      ],
      [
        0,
        0,
        0
      ],
      [
        46,
        82,
        175
      ]
    ]
  },
  "sagi_d_test": {
    "localization_0.5": {
      "iou": 0.40878846576495637,
      "f1": 0.4944583822773044,
      "n": 501
    },
    "edits_without_a_half_covered_cell": 24,
    "benign_or_harmless_with_any_cell_flagged": 0.0013354700854700855,
    "classes_present": [
      "benign",
      "harmless_regen",
      "semantic_edit"
    ],
    "macro_f1_over_present_classes": 0.6327538725843246,
    "confusion_rows_true_columns_predicted": [
      [
        1869,
        994,
        49
      ],
      [
        429,
        373,
        30
      ],
      [
        11,
        65,
        449
      ]
    ]
  },
  "tgif2_external_test": {
    "localization_0.5": {
      "iou": 0.06786899401164223,
      "f1": 0.0886586206078804,
      "n": 763
    },
    "edits_without_a_half_covered_cell": 229,
    "benign_or_harmless_with_any_cell_flagged": 0.000858000858000858,
    "classes_present": [
      "benign",
      "semantic_edit"
    ],
    "macro_f1_over_present_classes": 0.628007962750523,
    "confusion_rows_true_columns_predicted": [
      [
        1493,
        804,
        34
      ],
      [
        0,
        0,
        0
      ],
      [
        236,
        395,
        361
      ]
    ]
  }
}
```

## Robustness (false-alarm rate)
Source: `outputs/eval/main/robustness.csv`

Lower is better. SAGI-D test photos.

| op | level | method | pairs | photos | rate | low | high |
|---|---|---|---|---|---|---|---|
| jpeg | 100.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 100.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 90.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 85.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| jpeg | 80.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 80.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| jpeg | 75.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 75.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| jpeg | 70.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 70.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| jpeg | 60.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 60.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | IS-MLPH decision head | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| jpeg | 50.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| jpeg | 50.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| jpeg | 50.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 2.0000 | rHash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 2.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 2.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 5.0000 | rHash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 5.0000 | ISCC | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 5.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 5.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | IS-MLPH decision head | 200 | 200 | 0.0150 | 0.0000 | 0.0350 |
| crop | 10.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | rHash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 10.0000 | ISCC | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| crop | 10.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 10.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 10.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 25.0000 | IS-MLPH hash | 200 | 200 | 0.0300 | 0.0100 | 0.0550 |
| crop | 25.0000 | IS-MLPH decision head | 200 | 200 | 0.0550 | 0.0250 | 0.0900 |
| crop | 25.0000 | Blockhash | 200 | 200 | 0.0350 | 0.0100 | 0.0600 |
| crop | 25.0000 | rHash | 200 | 200 | 0.0250 | 0.0050 | 0.0500 |
| crop | 25.0000 | ISCC | 200 | 200 | 0.0200 | 0.0050 | 0.0400 |
| crop | 25.0000 | PhotoDNA approximation | 200 | 200 | 0.0050 | 0.0000 | 0.0151 |
| crop | 25.0000 | PDQ | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| crop | 25.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0300 | 0.0100 | 0.0550 |
| crop | 25.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0150 | 0.0000 | 0.0350 |
| crop | 25.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| crop | 50.0000 | IS-MLPH hash | 200 | 200 | 0.0650 | 0.0350 | 0.0950 |
| crop | 50.0000 | IS-MLPH decision head | 200 | 200 | 0.0800 | 0.0450 | 0.1200 |
| crop | 50.0000 | Blockhash | 200 | 200 | 0.4650 | 0.3950 | 0.5300 |
| crop | 50.0000 | rHash | 200 | 200 | 0.4800 | 0.4150 | 0.5500 |
| crop | 50.0000 | ISCC | 200 | 200 | 0.4200 | 0.3550 | 0.4950 |
| crop | 50.0000 | PhotoDNA approximation | 200 | 200 | 0.7800 | 0.7250 | 0.8400 |
| crop | 50.0000 | PDQ | 200 | 200 | 0.8300 | 0.7750 | 0.8850 |
| crop | 50.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0550 | 0.0250 | 0.0900 |
| crop | 50.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.5600 | 0.4900 | 0.6300 |
| crop | 50.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.7500 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | IS-MLPH hash | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| resize | 0.5000 | IS-MLPH decision head | 200 | 200 | 0.0150 | 0.0000 | 0.0350 |
| resize | 0.5000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.5000 | Sharpness only | 200 | 200 | 0.0500 | 0.0200 | 0.0800 |
| resize | 0.2500 | IS-MLPH hash | 200 | 200 | 0.1250 | 0.0850 | 0.1750 |
| resize | 0.2500 | IS-MLPH decision head | 200 | 200 | 0.1400 | 0.0950 | 0.1900 |
| resize | 0.2500 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.2300 | 0.1700 | 0.2901 |
| resize | 0.2500 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| resize | 0.2500 | Sharpness only | 200 | 200 | 1.0000 | 1.0000 | 1.0000 |
| webp | 90.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| webp | 90.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 90.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| webp | 75.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 75.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | IS-MLPH hash | 200 | 200 | 0.0100 | 0.0000 | 0.0251 |
| webp | 50.0000 | IS-MLPH decision head | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| webp | 50.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| webp | 50.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0150 | 0.0000 | 0.0350 |
| webp | 50.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| webp | 50.0000 | Sharpness only | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| blur | 0.5000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 0.5000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | IS-MLPH hash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| blur | 1.0000 | IS-MLPH decision head | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| blur | 1.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 1.0000 | Sharpness only | 200 | 200 | 0.6800 | 0.6150 | 0.7400 |
| blur | 2.0000 | IS-MLPH hash | 200 | 200 | 0.1550 | 0.1100 | 0.2050 |
| blur | 2.0000 | IS-MLPH decision head | 200 | 200 | 0.1700 | 0.1200 | 0.2200 |
| blur | 2.0000 | Blockhash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | rHash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.2200 | 0.1650 | 0.2850 |
| blur | 2.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| blur | 2.0000 | Sharpness only | 200 | 200 | 1.0000 | 1.0000 | 1.0000 |
| noise | 2.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| noise | 2.0000 | rHash | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| noise | 2.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 2.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | IS-MLPH hash | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | IS-MLPH decision head | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| noise | 4.0000 | rHash | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| noise | 4.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 4.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | IS-MLPH hash | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| noise | 8.0000 | IS-MLPH decision head | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| noise | 8.0000 | Blockhash | 200 | 200 | 0.0050 | 0.0000 | 0.0150 |
| noise | 8.0000 | rHash | 200 | 200 | 0.0100 | 0.0000 | 0.0250 |
| noise | 8.0000 | ISCC | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | PhotoDNA approximation | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | PDQ | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | DINOv2 CLS signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | DINOv2 patch signs (untrained) | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |
| noise | 8.0000 | Sharpness only | 200 | 200 | 0.0000 | 0.0000 | 0.0000 |

## DISC21 distractors (false-match rate)
Source: `outputs/eval/main/distractors.csv`

Lower is better. The licence is not verified. The decision head score is not a distance.

| set | method | pairs | photos | rate | low | high |
|---|---|---|---|---|---|---|
| disc21 | IS-MLPH hash | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | IS-MLPH decision head | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | Blockhash | 3000 | 416 | 0.0067 | 0.0037 | 0.0099 |
| disc21 | rHash | 3000 | 416 | 0.0003 | 0.0000 | 0.0010 |
| disc21 | ISCC | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | PhotoDNA approximation | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | PDQ | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | DINOv2 CLS signs (untrained) | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | DINOv2 patch signs (untrained) | 3000 | 416 | 0.0000 | 0.0000 | 0.0000 |
| disc21 | Sharpness only | 3000 | 416 | 0.5960 | 0.5735 | 0.6190 |

## White-box attack, Variant A
Source: `outputs/eval/main/whitebox.csv`

Low evasion is not proof of security. A small soft_drop means that the attack was weak.

| attack | scored with | edits | missed_before | missed_after | caught_before | newly_evades | new_evasion_rate | mean_score_before | mean_score_after | mean_soft_before | mean_soft_after | soft_drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| is_mlph | IS-MLPH hash | 30 | 7 | 29 | 23 | 22 | 0.9565 | 0.3645 | 0.1114 | 0.3741 | 0.0251 | 0.9330 |
| is_mlph | IS-MLPH decision head | 30 | 7 | 28 | 23 | 21 | 0.9130 | 0.7602 | 0.0973 | 0.3741 | 0.0251 | 0.9330 |
| DINOv2 CLS signs (untrained) | DINOv2 CLS signs (untrained) | 30 | 9 | 29 | 21 | 20 | 0.9524 | 0.2297 | 0.0595 | 0.1810 | 0.0241 | 0.8668 |

## Ablations, hash sizes and the median rule (SAGI-D test, all benign variants)
Each run was trained once with one seed, so small differences are not evidence. `median_rule` uses other labels, so its task differs and its row **must not** be compared directly with the others.

| Run | Bits | Hash TPR [95% CI] | Hash AUC [95% CI] | Head TPR [95% CI] | Head AUC [95% CI] |
|---|---|---|---|---|---|
| main | 640 | 0.857 [0.828, 0.885] | 0.971 [0.961, 0.981] | 0.848 [0.816, 0.878] | 0.970 [0.960, 0.980] |
| ablate_cell16 | 1152 | 0.859 [0.825, 0.888] | 0.974 [0.965, 0.984] | 0.848 [0.814, 0.878] | 0.972 [0.962, 0.982] |
| ablate_concat | 640 | 0.832 [0.796, 0.865] | 0.968 [0.956, 0.978] | 0.844 [0.810, 0.874] | 0.967 [0.955, 0.978] |
| ablate_fixed_margin | 640 | 0.857 [0.825, 0.886] | 0.967 [0.957, 0.977] | 0.836 [0.802, 0.867] | 0.967 [0.956, 0.977] |
| ablate_no_hard | 640 | 0.855 [0.823, 0.885] | 0.968 [0.956, 0.979] | 0.846 [0.813, 0.877] | 0.967 [0.956, 0.978] |
| ablate_no_local | 640 | 0.821 [0.784, 0.854] | 0.965 [0.954, 0.975] | 0.800 [0.765, 0.834] | 0.967 [0.956, 0.977] |
| ablate_no_negative | 640 | 0.861 [0.829, 0.890] | 0.970 [0.959, 0.980] | 0.851 [0.818, 0.882] | 0.969 [0.958, 0.979] |
| ablate_no_object | 640 | 0.830 [0.795, 0.864] | 0.972 [0.962, 0.982] | 0.834 [0.799, 0.867] | 0.971 [0.961, 0.981] |
| ablate_two_class | 640 | 0.842 [0.810, 0.874] | 0.967 [0.955, 0.978] | 0.859 [0.830, 0.887] | 0.970 [0.958, 0.979] |
| bits_1280 | 1280 | 0.869 [0.839, 0.897] | 0.975 [0.965, 0.984] | 0.836 [0.803, 0.869] | 0.974 [0.964, 0.983] |
| bits_256 | 256 | 0.787 [0.749, 0.825] | 0.963 [0.952, 0.974] | 0.823 [0.785, 0.858] | 0.967 [0.956, 0.978] |
| bits_384 | 384 | 0.836 [0.804, 0.867] | 0.967 [0.957, 0.977] | 0.842 [0.807, 0.873] | 0.969 [0.958, 0.979] |
| median_rule | 640 | 0.911 [0.877, 0.941] | 0.987 [0.979, 0.993] | 0.917 [0.887, 0.947] | 0.987 [0.978, 0.993] |

## Missing parts
None.
<!-- AUTO:END -->

# v3 results (measured 2026-12-02 and 2026-12-03)

The v2 results above are unchanged. v3 is a separate version (`is_mlph_v3/`, `scripts_v3/`), chosen on validation
data by a rule committed before training and frozen before any test image was scored (`docs_v3/FROZEN.md`, tag
`v3-frozen`). Full tables with 95% intervals over photos, paired differences, every seed and all baselines:
`outputs/v3/report_new.md` and `outputs/v3/report_old.md` (made by `scripts_v3/report.py` from
`outputs/v3/final_new/` and `final_old/`). Thresholds: at most 1% false alarms on validation images; none was fitted
on test images. v3 numbers are the mean of three seeds (2522, 11, 77).

Final models: **v3 small** = `g8_640+v2_score_weights` (640 bits, the same size as v2) and **v3 large** =
`g16_2048+v2_score_weights` (2,048 bits, the same size as MADPHash-lite). Main score: the head for both.

**One leaked v2 photo:** SAGI-D train `r281b1860t_Q91` is identical to SAGI-D test `r555d6be1t_Q83`. Without its 4 edits,
v2's hash TPR is 0.8580 instead of 0.8571 and its AUC 0.9715 instead of 0.9714. v2's results above are not changed,
and the photo is left out of every v2 and v3 comparison.

## New tests (never used for training, tuning or thresholds)
FragFake, HumanEdit and 500 edits on unused SAGI-D test photos: 25,283 images from 1,592 photos.

| Method | Bits | FragFake | HumanEdit | SAGI-D new | All, TPR [95% CI] | FPR benign | FPR harmless copies | AUC |
|---|---|---|---|---|---|---|---|---|
| v3 large head | 2048 | 0.895 | 0.918 | 0.863 | 0.897 [0.885, 0.907] | 0.012 | 0.060 | 0.981 |
| v3 small head | 640 | 0.712 | 0.706 | 0.753 | 0.718 [0.700, 0.736] | 0.012 | 0.048 | 0.916 |
| v3 large hash | 2048 | 0.472 | 0.270 | 0.560 | 0.415 | 0.011 | 0.070 | 0.810 |
| v3 small hash | 640 | 0.453 | 0.260 | 0.558 | 0.403 | 0.010 | 0.084 | 0.811 |
| v2 hash | 640 | 0.473 | 0.227 | 0.594 | 0.406 [0.383, 0.429] | 0.010 | 0.081 | 0.830 |
| v2 head | 640 | 0.462 | 0.225 | 0.590 | 0.400 | 0.010 | 0.068 | 0.832 |
| MADPHash-lite (reduced) | 2048 | 0.340 | 0.158 | 0.492 | 0.304 | 0.014 | 0.001 | 0.867 |
| PhotoDNA approximation | 1152 | 0.336 | 0.273 | 0.476 | 0.342 | 0.012 | 0.000 | 0.887 |
| Sharpness only | - | 0.000 | 0.006 | 0.010 | 0.004 | 0.013 | 0.000 | 0.667 |

- Paired differences (all sets): v3 large head minus v2 hash, TPR +0.491 [0.469, 0.514]; v3 small head minus v2
  hash, TPR +0.312 [0.292, 0.333]. Both are clearly better on each set. Benign FPR +0.002 [0.000, 0.004] ("worse" for
  the small head, "unclear" for the large head).
- Edits under 3%: 0.608 (v3 large head), 0.314 (v3 small head), 0.057 (v2 hash). Per FragFake editor (v3 large head
  against v2 hash): Flux 0.879 / 0.492, Gemini-IG 0.939 / 0.528, GoT 0.813 / 0.308, Step1X-Edit 0.949 / 0.564.
- Localization, 8x8 grid, same rule for all: IoU 0.599 (v3 large), 0.483 (v3 small), 0.129 (v2).
- Three classes, macro-F1: 0.899 (v3 large), 0.795 (v3 small), 0.548 (v2).
- Unseen harmless copy (SDXL VAE): full copies flagged 0.014 (v3 large head), 0.015 (v2 hash).
- Weak points: the hash code alone is not better than v2's; crops raise v3's false alarms (crop 25: 0.025 for v3
  large head against 0.008 for the v2 hash); harmless copies regenerated in one region with TAESD are flagged 0.135
  by the v3 large head; MADPHash-lite and the classical hashes flag almost no harmless copies.
- With only v2's kinds of benign change, MADPHash-lite finds 0.745 of the edits, the same as the v3 small head
  (0.743, difference -0.002 [-0.020, 0.016]), with a higher AUC (difference for v3 small -0.032 [-0.040, -0.024]),
  but it flags 0.333 of harmless copies against 0.064. The v3 large head finds 0.905 there.

## Old tests (POST-HOC: v2's results on them were known before v3 was designed)
21,373 images from 1,692 photos. With v2's own thresholds, re-scoring v2 gives its published TPR again (0.465, 0.324,
0.535, 0.339, and 0.858 on SAGI-D without the leaked photo).

| Method | Bits | SAGI-D | MagicBrush turn 1 | MagicBrush later | OpenSDI | TGIF2 | All |
|---|---|---|---|---|---|---|---|
| v3 large head | 2048 | 0.961 | 0.935 | 0.949 | 0.945 | 0.842 | 0.908 |
| v3 small head | 640 | 0.896 | 0.737 | 0.799 | 0.733 | 0.651 | 0.745 |
| v2 hash | 640 | 0.820 | 0.415 | 0.272 | 0.495 | 0.292 | 0.437 |
| MADPHash-lite (reduced) | 2048 | 0.614 | 0.246 | 0.157 | 0.267 | 0.082 | 0.246 |

- Labelled edits, main thresholds (benign FPR 0.000 to 0.009). All real edits: 0.791 (v3 large), 0.569 (v3 small),
  0.287 (v2 hash). IoU (8x8): 0.609, 0.499 and 0.170. Macro-F1: 0.858, 0.721 and 0.499. Harmless SD VAE copies:
  0.016 (v3 large head) against 0.014 (v2 hash).

## Validation-only findings (they chose the design and are not results)
- Leaving one training source out lowers detection on that source from 0.841-0.886 to 0.531 (PIPE), from 0.743-0.807
  to 0.524 (UltraEdit) and from 0.899-0.920 to 0.775 (SAGI-D). Generalisation to a source that is not in training is
  still much weaker.
- `feature_attack` (worst-case feature change in training) did not lower the pixel attack's success clearly: 1.000
  against 0.963 at 2/255, difference -0.037 [-0.111, 0.000]. It was not adopted.
- Without TAESD harmless copies in training, harmless-copy false alarms rise from at most 0.045 to 0.203.

## White-box attack on the new tests
30 HumanEdit and SAGI-D edits with masks (one per photo, seed 2522), 10 steps, four attacks, the strongest counts;
settings fixed before the freeze. Edits caught before and after the attack:

| Model | Bits | Head: before / after 2/255 / after 8/255 | Hash: before / after 2/255 / after 8/255 |
|---|---|---|---|
| v2 | 640 | 9 / 1 / 1 | 10 / 1 / 0 |
| v3 small | 640 | 19 / 0 / 0 | 9 / 1 / 0 |
| v3 large | 2,048 | 26 / 1 / 0 | 12 / 4 / 1 |

- **No model resists this attack.** A change of at most 2 out of 255 per colour value removes almost every detection
  of the head, for v2 and for v3. The v3 heads catch more edits before the attack, but not after it.
- The hash attack on v3 did not always lower its own target (on 81% to 95% of the edits), so the few hash detections
  that remain are not evidence of robustness. Every head attack lowered its target on at least 96% of the edits.
- `feature_attack` was the planned defence and failed its validation test, so v3 has no working defence. This weak
  point of v2 is **not** fixed. Results: `outputs/v3/whitebox/final_new*.csv`, log `logs/v3/final_attack_new.log`.


## Size and checks (2026-12-03)
- Project size without `.venv`: 42 GB (data 21 GB, cache 21 GB of which v3 features 13 GB, outputs 434 MB). The first
  version used 29.2 GB; v3 goes over the planned 30 GB because nothing of v2 was deleted.
- 421 tests pass (v2 and v3 together, `run.ps1 test`). All 599 v2 checksums are unchanged.


## v4 work: post-hoc tests of the frozen v3 (from 2026-12-04)
**Post-hoc.** v3's test results were read on 2026-12-03, so nothing here is a new claim, and nothing here chooses v4.
They use v3's saved scores and its new tests only (`docs_v4/PLAN_v4.md`). Code: `scripts_v4/`. Tables:
`outputs/v4/posthoc_v3/`. Intervals resample whole photos (1000 draws).

### R1: other false-alarm levels (new tests, all sets, all benign kinds)
Thresholds for 0.5% and 2% are fitted on validation benign images exactly as v3's 1% ones. Check: the refitted 1%
thresholds equal `frozen.json`, and the 1% rows reproduce all 240 published detection rows exactly.

| Method | TPR at 0.5% | TPR at 1% | TPR at 2% | Test FPR at 0.5% / 1% / 2% |
|---|---|---|---|---|
| v3 large head | 0.871 | 0.897 | 0.919 | 0.005 / 0.012 / 0.022 |
| v3 small head | 0.674 | 0.718 | 0.757 | 0.006 / 0.012 / 0.021 |
| v3 large hash | 0.366 | 0.415 | 0.469 | 0.005 / 0.011 / 0.022 |
| v2 head | 0.349 | 0.400 | 0.450 | 0.005 / 0.010 / 0.019 |
| v2 hash | 0.367 | 0.406 | 0.453 | 0.005 / 0.010 / 0.019 |
| PDQ | 0.037 | 0.050 | 0.079 | 0.006 / 0.010 / 0.023 |
| Sharpness alone | 0.003 | 0.004 | 0.004 | 0.006 / 0.013 / 0.030 |

v3's lead over v2 holds at every level. Harmless AI copies: v3 large flags 0.042 / 0.060 / 0.099 of them at the three
levels, v2's head 0.042 / 0.068 / 0.094. File: `r1_operating_points/detection.csv`.

### R2: pointing (does the strongest map cell touch the edit?)
1,395 HumanEdit and SAGI-D edits with masks. "Hit": the strongest map cell touches the edit. "Near": within one cell.
The IoU column reproduces v3's published localization exactly.

| Edit size | v3 large hit (8x8) | v3 large near (8x8) | v3 large IoU (8x8) | v3 small hit (8x8) | v2 hit (8x8) | v2 IoU (8x8) |
|---|---|---|---|---|---|---|
| all | 0.974 | 0.981 | 0.599 | 0.924 | 0.431 | 0.129 |
| small (under 3%) | 0.881 | 0.907 | 0.321 | 0.703 | 0.039 | 0.001 |
| medium (3-15%) | 0.988 | 0.992 | 0.588 | 0.949 | 0.306 | 0.055 |
| large (over 15%) | 1.000 | 1.000 | 0.743 | 0.993 | 0.780 | 0.288 |

On the 16x16 grid, v3 large hits 0.966 (small edits 0.850). Every v3 difference from v2 is clear. So v3 usually
**finds** a small edit (hit 0.881) but its thresholded map covers it poorly (IoU 0.321): the weak part for small
edits is the size and shape of the map, not finding the place. File: `r2_pointing/pointing.csv`.

### R3: by edit type (frozen 1% thresholds)
v3 large head TPR: HumanEdit Action 0.894, Add 0.942, Counting 0.944, Relation 0.962 (35 edits), Remove 0.911,
Replace 0.893; SAGI-D fully regenerated (fr) 0.831, spliced (sp) 0.892; FragFake 0.875 to 0.927 for its four types.
v2's head is weakest on HumanEdit Action edits (0.058). File: `r3_edit_types/`.

### D2: FragFake against approximate masks (approximate, reported separately)
FragFake has no masks. A cell counts as edited if its CIE Lab difference is well above the image's own median
(rule fitted on validation masks: IoU 0.693; on HumanEdit's true masks, which it was not fitted on: 0.643).
976 of 1,000 edits got a usable mask. GoT recolours whole photos, so its approximate masks are the least reliable
(seen on a private check sheet). On the 8x8 grid: v3 large hit 0.938, IoU 0.578; v3 small hit 0.857, IoU 0.454;
v2 hit 0.481, IoU 0.151. These are agreement with an approximation, not true localization scores.
File: `d2_fragfake_approx/`.

### M1 (a v4 change, validation only): map-based second rule, dropped
Flag if the head is above its threshold or the strongest map cell is above a second threshold, together at 1%
false alarms; the share of the 1% given to the map was chosen on one half of the validation photos and measured on
the other. v3 large: small-edit TPR 0.865 to 0.868 (gains 0.005, -0.001, 0.006 per seed, against a seed range of
0.035), harmless false alarms 0.038 to 0.043. v3 small: no gain. M1 fails the keeping rule (PLAN_v4, section 4) and
stays off. The head already pools the strongest map cell, so a separate map rule adds almost nothing.
File: `outputs/v4/m1_map_rule/verdict.json`.

### R4: base-paper protocol (post-hoc, frozen v3, new-test photos)
Each of 1,592 photos of v3's new test is JPEG-compressed (quality 100 to 50) or cropped (1 to 50 lines) as in the base
paper, and compared with its own original. Thresholds are the frozen ones (`configs_v4`/`configs_v3/frozen.json`);
nothing was chosen here. Control: the settings that also exist in the published runs (jpeg50, jpeg90, crop10, crop25,
crop50) were scored again; head scores differ by up to 1.4 in log-odds on single images, and across all
1,592 photos x 5 settings x 15 scores only 2 flags changed, one photo each (v2 head on crop25; v3 small head, seed 77,
on crop50). The hash
scores differ by at most 0.02. Methods with exactly 0 difference are deterministic.

False-alarm rate on the harmless benign edits (share of the 1,592 photos flagged):

| point | method | jpeg50 | crop10 | crop50 |
|---|---|---|---|---|
| all_benign (1%) | v3 large head | 0.0031 | 0.0082 | 0.0136 |
| all_benign (1%) | v3 small head | 0.0036 | 0.0065 | 0.0438 |
| all_benign (1%) | v2 head | 0.0006 | 0.0019 | 0.0239 |
| all_benign (1%) | PDQ | 0.0000 | 0.0000 | 0.1256 |
| standard | v3 large head | 0.0038 | 0.0124 | 0.0182 |
| standard | PDQ | 0.0000 | 0.0000 | 0.8053 |

Closest edit above the benign scores (share of semantic edits scored above the benign image, 1,592 photos): v3 large
head 0.980 (jpeg50), 0.975 (crop50), 0.932 for every setting at once; v3 small head 0.909, 0.831, 0.777; v2 head 0.829,
0.638, 0.598. Seed range for v3 large head at every setting: 0.925 to 0.936. Files:
`outputs/v4/posthoc_v3/r4_base_protocol/` (`false_alarms.csv`, `closest_edit_above_benign.csv`, `control.csv`).

### A1/A2: pixel attacks on the frozen v3 (post-hoc, Colab L4, 500 edits of v3's new tests)
PGD on the image file, L-infinity 2/255 and 4/255, 100 steps, 5 random starts, frozen 1% thresholds (all benign).
Control: re-scoring the unattacked edits on the GPU changed no flag. Every white-box attack on v3 lowered its own
target on at least 96% of the edits, so all of them count; v2's head attack lowered it on 85% and does not count
(PLAN_v4 rule 5), although it still left only 0.6% caught.

| victim | score | caught before | white-box after (2/255) | white-box after (4/255) |
|---|---|---|---|---|
| v2 | head | 0.354 | 0.006 | 0.004 |
| v3 small | head | 0.662 | 0.000 | 0.000 |
| v3 large | head | 0.896 | 0.002 | 0.000 |
| v3 large | hash | 0.388 | 0.014 | 0.002 |

**Plainly: under a white-box attack with an invisible change (2/255), neither v2 nor v3 catches the edits.**
Transfer (A2, attack made on one model, scored on another, 2/255): v3 large head keeps 0.822 (from v2's attack) and
0.586 (from v3 small's); v3 small head keeps 0.552 (from v2) and 0.296 (from v3 large); v2 head keeps 0.318-0.320.
Files: `outputs/v4/posthoc_v3/a1_a2_pixels/`.

### A3: best-of-8 inpainting on the frozen v3 (post-hoc, 404 SAGI-D photos of v3's new test)
Phase 8's inpainting model redraws the real edit area with the real prompt, 8 seeds; an image counts only if it
passes Phase 8's semantic check (CLIP delta >= tau, no black fill): 2,163 of 3,195 made images (37 blocked by the
safety checker), on 328 photos. "Best of 8" = the photo is caught even by its lowest-scoring counted image.

| method | caught, one image | caught, best of 8 | small (<3%) best of 8 | medium | large |
|---|---|---|---|---|---|
| v3 large head | 0.960 | 0.900 (0.870-0.929) | 0.536 | 0.930 | 0.998 |
| v3 small head | 0.899 | 0.789 | 0.256 | 0.767 | 0.963 |
| v2 head | 0.707 | 0.591 | 0.071 | 0.367 | 0.863 |
| v3 large hash | 0.699 | 0.570 | 0.054 | 0.307 | 0.859 |

File: `outputs/v4/posthoc_v3/a3_best_of_n/best_of_n.csv`.

### A4: guided inpainting against v3 large (post-hoc, same photos and check as A3)
For seeds 0 and 1, the inpainting's latent image is changed for 40 steps to lower v3 large's head score, and must still
pass A3's semantic check. The guidance lowered the exact target score in 94.3% of 762 pairs, so it counts (rule 5).
575 guided images counted (52 blocked), against 537 unguided ones of the same seeds. Caught, worst of the 2 seeds:

| method | unguided | guided | guided, small | guided, medium | guided, large |
|---|---|---|---|---|---|
| v3 large head (target) | 0.937 | 0.563 (0.541-0.585) | 0.362 | 0.568 | 0.628 |
| v3 small head | 0.850 | 0.658 | 0.207 | 0.542 | 0.869 |
| v2 head | 0.661 | 0.558 | 0.034 | 0.352 | 0.838 |
| v3 large hash | 0.644 | 0.413 | 0.023 | 0.193 | 0.655 |

**Plainly: an attacker who knows v3 large and steers the inpainting can hide about 40% of the edits from it while the
edit stays semantic. The guidance is specific to its target: v3 small and v2 lose less.** File:
`outputs/v4/posthoc_v3/a4_guided/guided.csv`.

### A3 and A4 on the frozen v4 (post-hoc photos: the same 404 SAGI-D photos as v3's A3/A4, not fresh)
Run on Colab (commit 246085a) after the v4 freeze. The last resumed session of each part ran on an RTX PRO 6000 instead
of the L4; the code and settings were the same. A3 for v4 scores A3's own saved images, so the 2,163 counted images on
328 photos are identical for every method. In A4, the guidance now targets **v4 large** (seed 2522). It lowered that
target's exact score in 92.6% of 746 pairs, so it counts (rule 5). 573 guided images counted (69 blocked), against 537
unguided ones. "Real edit" is not scored for v4 because the original SAGI-D edits have no v4 features.

**A3, best of 8 (caught even by the lowest-scoring counted image):**

| method | caught, one image | caught, best of 8 | small (<3%) | medium | large |
|---|---|---|---|---|---|
| v3 large head | 0.960 | 0.900 (0.870-0.929) | 0.536 | 0.930 | 0.998 |
| v4 large head | 0.951 | 0.884 (0.852-0.912) | 0.482 | 0.904 | 0.998 |
| v3 small head | 0.899 | 0.789 (0.749-0.825) | 0.256 | 0.767 | 0.963 |
| v4 small head | 0.900 | 0.780 (0.739-0.817) | 0.268 | 0.733 | 0.962 |
| v4 small hash | 0.729 | 0.583 | 0.048 | 0.359 | 0.859 |
| v2 head | 0.707 | 0.591 | 0.071 | 0.367 | 0.863 |

**A4, guidance against v4 large (caught, worst of the 2 seeds):**

| method | unguided | guided | guided, small | guided, medium | guided, large |
|---|---|---|---|---|---|
| v4 large head (target) | 0.926 | 0.532 (0.506-0.557) | 0.259 | 0.541 | 0.620 |
| v3 large head | 0.936 | 0.825 | 0.443 | 0.837 | 0.948 |
| v4 small head | 0.850 | 0.718 | 0.201 | 0.663 | 0.921 |
| v3 small head | 0.850 | 0.653 | 0.184 | 0.559 | 0.860 |
| v2 head | 0.661 | 0.572 | 0.034 | 0.344 | 0.872 |
| v4 large hash | 0.629 | 0.398 | 0.006 | 0.193 | 0.638 |

**Plainly:** v4 is **not** more robust than v3 against these attacks.
- In A3, v4 large catches slightly fewer than v3 large (0.884 against 0.900). On small edits the gap is larger (0.482
  against 0.536). The intervals overlap, so this is not a clear loss, but it is no gain.
- In A4, guidance aimed at v4 large hides about 40% of the edits from it (0.926 to 0.532), as guidance aimed at v3
  large did to v3 (0.937 to 0.563, previous section).
- The guidance is specific to its target. The untargeted v3 large still catches 0.825 of these images, so using two
  different models together would be harder to steer around. That is untested and only a suggestion.
- The v4 small hash (M4, hash distilled from the head) catches more than v3's hash in A3 (0.583 against 0.544 best of 8)
  and in A4 (0.608 against 0.545 guided, worst seed: `outputs/v4/final_attacks/a4_guided_v4/guided.csv`).

Files: `outputs/v4/final_attacks/a3_best_of_n_v4/best_of_n.csv`, `outputs/v4/final_attacks/a4_guided_v4/guided.csv`.
(Their `about.json` still says "on v3 and v2" in its `what` field. It is a label left over in the summary code. The
data are v4's.) A1/A2 (pixel attacks) were not run on v4.

## v4 final test on fresh photos (2026-12-05, once, after the v4 freeze)
25,241 images from 1,589 photos that no version had seen (FragFake, HumanEdit, SAGI-D). The images are 26,830 made and
stored; queries without a counted pair are dropped as in v3. Every threshold comes from `configs_v4/frozen_v4.json`
(1% false alarms on validation benign images). v4 is a post-hoc improvement of v3, but these photos are new to every
version, so this is a fair test of v3 and v4 alike. Intervals resample whole photos (1000 draws). Results:
`outputs/v4/final_fresh/` (logs `logs/v4/final_*.log`).

**Edits caught (all benign kinds, 1% point), mean of 3 seeds:**

| Method | Bits | FragFake | HumanEdit | SAGI-D | All [95% CI] | FPR benign | FPR harmless copies | AUC |
|---|---|---|---|---|---|---|---|---|
| v3 large head | 2048 | 0.889 | 0.930 | 0.892 | 0.905 [0.893, 0.916] | 0.012 | 0.061 | 0.982 |
| v4 large head | 2048 | 0.872 | 0.912 | 0.872 | 0.887 [0.876, 0.900] | 0.011 | 0.046 | 0.976 |
| v3 small head | 640 | 0.691 | 0.717 | 0.772 | 0.718 [0.700, 0.736] | 0.011 | 0.053 | 0.920 |
| v4 small head | 640 | 0.670 | 0.690 | 0.755 | 0.695 [0.677, 0.714] | 0.010 | 0.068 | 0.928 |
| v4 small hash | 640 | 0.476 | 0.361 | 0.649 | 0.469 [0.449, 0.491] | 0.008 | 0.069 | 0.845 |
| v3 small hash | 640 | 0.451 | 0.311 | 0.621 | 0.435 [0.414, 0.457] | 0.009 | 0.090 | 0.828 |
| v2 hash | 640 | 0.445 | 0.307 | 0.647 | 0.436 [0.413, 0.460] | 0.010 | 0.068 | 0.847 |
| PhotoDNA approximation | 1152 | 0.363 | 0.389 | 0.525 | 0.407 | 0.011 | - | 0.900 |
| MADPHash-lite (reduced) | 2048 | 0.349 | 0.211 | 0.529 | 0.336 | 0.015 | - | 0.878 |
| PDQ | - | 0.058 | 0.073 | 0.114 | 0.076 | 0.010 | - | 0.830 |
| Sharpness only | - | 0.000 | 0.004 | 0.006 | 0.003 | 0.013 | - | 0.682 |

Paired differences (all sets, photo resampling):
- **v4 large head minus v3 large head: TPR -0.017 [-0.024, -0.011] (worse)**, AUC -0.006 (worse), harmless-copy false
  alarms -0.015 [-0.021, -0.009] (better), benign FPR unclear.
- **v4 small head minus v3 small head: TPR -0.022 [-0.031, -0.013] (worse)**, AUC +0.009 [0.003, 0.014] (better),
  harmless-copy false alarms +0.014 [0.008, 0.022] (worse), benign FPR -0.001 (better).
- v4 small hash minus v2 hash: TPR +0.033 [0.018, 0.048] (better). v3's hash codes were not better than v2's.
  v4 small hash against v3 small hash: 0.469 against 0.435 (no paired interval computed for this pair).
- v4 against v2 hash: large head +0.451 [0.428, 0.472], small head +0.259 [0.240, 0.278] (both better).
- Seed ranges of TPR: v3 large 0.893-0.912, v4 large 0.879-0.894, v3 small 0.707-0.727, v4 small 0.688-0.701.

**By edit size (TPR):** large edits: v3 large 0.985, v4 large 0.981; medium: 0.951 and 0.919; small (under 3%):
0.582 and 0.560. Small model, small edits: v3 0.302, v4 0.247.

**Localization (IoU, 8x8 grid, 1,399 masked edits):** v3 large 0.622, v4 large 0.603, v3 small 0.501, v4 small 0.473,
v2 0.160. Small edits: v4 large 0.327 [0.285, 0.373] against v3 large 0.311 [0.264, 0.359] (16x16: 0.356 against
0.347); v4 small 0.185 against v3 small 0.256. **Three classes, macro-F1:** v3 large 0.903, v4 large 0.905, v3 small
0.794, v4 small 0.774, v2 0.562.

**Plainly:**
- **v4 does not beat v3.** Both v4 models catch about 2 points fewer edits than v3 of the same size, and these
  differences are outside the uncertainty. **v3 stays the main method.**
- M6 (v4 large): the target, small-edit overlap, rose a little (0.311 to 0.327, 8x8), within the uncertainty, while
  overall overlap and detection fell slightly. Harmless AI copies are flagged less often (0.061 to 0.046).
- M4 (v4 small): the hash code alone now beats v2's hash (+0.033, clear), which v3's hash did not. The cost is the
  head: fewer edits caught, more harmless copies flagged, worse overlap and classes.
- The validation gains of section "Plan A" carried over only partly. Both changes were judged on validation photos and
  were small; the fresh test shows they do not improve the main measure.
- v3 on these fresh photos (0.905 large, 0.718 small) is very close to v3 on its own new test (0.897, 0.718), so v3's
  main result holds on another unseen set.

### Plan A change verdicts (validation only, these chose v4; `outputs/v4/changes/`)
G2 gate: the GPU-retrained v3 (the baseline) differs from v3 by +0.001 (small) and -0.005 (large) in head TPR (limit
0.02), passed. Means of 3 seeds, baseline -> changed:

| Change | Size | Target | Head TPR | Harmless FPR | IoU | Kept |
|---|---|---|---|---|---|---|
| M6 small-edit loss | 640 | small-edit IoU 0.370 -> 0.425 | 0.814 -> 0.816 | 0.036 -> 0.034 | 0.576 -> 0.571 | yes (not used: M4 chosen, combination failed) |
| M6 small-edit loss | 2048 | small-edit IoU 0.426 -> 0.448 | 0.921 -> 0.924 | 0.028 -> 0.030 | 0.650 -> 0.650 | **yes** |
| M4 distil hash | 640 | hash TPR 0.410 -> 0.515 | 0.814 -> 0.808 | 0.036 -> 0.042 | 0.576 -> 0.566 | **yes** |
| M4 distil hash | 2048 | hash TPR 0.396 -> 0.523 | 0.921 -> 0.909 | 0.028 -> 0.035 | 0.650 -> 0.610 | no (TPR and IoU drop) |
| M2 crop search | 640 | crop FPR 0.023 -> 0.027 | 0.814 -> 0.714 | 0.036 -> 0.024 | 0.576 -> 0.405 | no |
| M2 crop search | 2048 | crop FPR 0.023 -> 0.026 | 0.921 -> 0.648 | 0.028 -> 0.020 | 0.650 -> 0.323 | no |
| M4 + M6 | 640 | hash TPR 0.491, small IoU 0.372 | 0.814 -> 0.807 | 0.036 -> 0.041 | 0.576 -> 0.549 | no (IoU drop) |
