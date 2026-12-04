# IS-MLPH v4 plan (written 2026-12-04, before any v4 model was trained or scored)

v4 is a **post-hoc** improvement of the frozen v3 (`v3-frozen`, `a21f8ce`). The v3 test results were read on
2026-12-03, so every v4 change is chosen after seeing them. That is why v4 needs a **fresh test set** that no
version has used, and why every rule below is written down before the first v4 run.

v2 and v3 stay exactly as they are: no file of `is_mlph/`, `scripts/`, `is_mlph_v3/`, `scripts_v3/`,
`configs_v3/` or `docs_v3/` is changed (599 v2 checksums, v3 freeze guard). v4 code lives in `is_mlph_v4/`,
`scripts_v4/`, `configs_v4/`, `tests/v4/` and `colab_v4/`; results in `outputs/v4/`, logs in `logs/v4/`,
features in `cache/v4/`.

## 1. Data roles
| Data | Role in v4 |
|---|---|
| v3 training and validation items (`data/v3/items_clean.parquet`) | Training and choosing (unchanged) |
| New training images made in v4 (M7, M8, M9) | Training only, from training photos only |
| v3 new tests (HumanEdit, SAGI-D fresh, FragFake) | **Used.** Only post-hoc tests of the frozen v3 (R1-R4, A1-A4), labelled post-hoc. Never for choosing v4 |
| v3 old tests | Post-hoc only, as before |
| **Fresh test** (`data/v4/test_fresh.parquet`, split `fresh_test`) | The only v4 claim. Scored **once**, after `FROZEN_v4.md` is committed |
| DISC21 | Never (licence not checked) |

The fresh test has the same three kinds of test and sizes as v3's new tests (HumanEdit 900, SAGI-D 450 photos,
FragFake 250 photos), with other photos and seed 4040. A photo is blocked if v2 used it, any v3 test uses
it, v3 training or validation uses it (as a photo or a donor), or another fresh set took it. HumanEdit
comes only from the 22 parquet files that v3 never sampled. `clean_fresh.py` then removes photos that look
like any of those (PDQ and DINOv2 CLS, v3's wide limits). `is_mlph_v4/guard.py` blocks fresh-test features
until the v4 design is frozen. The fresh photos go to Google Drive only after the freeze.

## 2. Two machines
- Image making (recipes, TAESD) always runs on the CPU, so images are the same on both machines.
- **Gate G1 (CPU against GPU):** before any GPU feature is used, the GPU features of v3's 288 smoke images
  must match v3's CPU features: mean cell cosine >= 0.999, every CLS cosine >= 0.99, every lowest cell cosine
  >= 0.98 (`scripts_v4/compare_features.py`). On this PC, v4's extractor reproduced v3's smoke features with
  99.99% identical int8 values (`outputs/v4/checks/smoke_cpu_vs_v3.csv`).
- **Gate G2 (baseline):** v4 with every switch off, trained on the GPU features, must be close to v3 on
  validation (TPR at 1% FPR within 0.02 of v3 for each size). Otherwise stop and find out why.
- A change is compared only with a baseline trained **on the same machine from the same features**.

## 3. Changes (each a switch, off by default)
| ID | Change | Target metric on validation |
|---|---|---|
| M1 | Map-based second rule (strongest map cell) | TPR on edits under 3% |
| M2 | Crop and scale alignment search at check time | FPR on crop25, crop50, resize25 at the fixed threshold |
| M3 | Colour statistics per cell, plus the attack-bounded colour check | TPR at 1% FPR; white-box share caught |
| M4 | Distil the head into the hash | Hash-only TPR at 1% FPR |
| M5 | Equal sampling of training sources | Left-out-source TPR (diagnostic runs) |
| M6 | Localization loss weighted to small edits | Mean IoU on edits under 3% |
| M7 | More crops, resize25 and made-up edits under 1% | FPR on crops; TPR on edits under 3% |
| M8 | More harmless AI round trips (SDXL VAE stays held out) | False alarms on harmless copies |
| M9 | Real AI inpainting edits for training | TPR on edits under 3%; left-out-source TPR |
| M10 | Robustness tokens in DINOv2 | White-box share caught (adaptive attack) |
| M11 | FARE fine-tuned DINOv2-S (only if M10 fails its rule) | White-box share caught (adaptive attack) |
| M12 | Adversarial training through the robust backbone | White-box share caught (adaptive attack) |
| O1-O4 | 32x32 grid; fine-tuned last blocks; DINOv2-B or DINOv3 (licence first); k-means object branch | Reported as variants, never silently mixed in |

## 4. Rule for keeping a change (fixed now)
Each change is trained with 3 seeds (2522, 11, 77) for the size it is meant for (both sizes if it changes
the hash), against the same-machine baseline, thresholds at 1% benign FPR on validation as in v3. It is kept
only if **all** of these hold on validation:
1. Its target metric improves in all 3 seeds, and the mean gain is larger than the baseline's seed range.
2. Overall TPR at 1% FPR does not fall by more than 0.01.
3. False alarms on harmless copies do not rise by more than 0.01.
4. Mean IoU does not fall by more than 0.01.
5. For attack changes (M3 check, M10-M12): the attack used is adaptive (it knows the defence) and each
   attack lowers its own target on at least 90% of the edits; otherwise the result does not count.
Changes are first tested one at a time. The kept ones are combined, the combination is checked once more
with the same rule, and then `FROZEN_v4.md` and `configs_v4/frozen_v4.json` are committed (tag `v4-frozen`).

## 5. Final tests on the fresh set (settings fixed now)
- Detection, localization and false alarms exactly as in v3's final tests, for v2, v3 and v4.
- White-box (A1): L-infinity 2/255 (main) and 4/255, PGD 100 steps, 5 random starts, v3's four attacks plus
  adaptive versions through every v4 defence, 500 edits with masks (one per photo), seed 4040.
- Transfer (A2): attacks made on v2 and on v3, tested on v4.
- Best-of-N (A3): Phase 8's inpainting model and settings, 8 seeds per photo, small and large masks.
- Guided inpainting (A4): its settings are written into this plan **before** the v4 freeze.
- The fresh test is scored once. A worse result is reported as it is.

## 6. What v4 may not do
- Use v3's test results, or the fresh test, to choose anything.
- Change v2 or v3 files, or v3's reported results.
- Report an ablation as the main model because of a test score.
