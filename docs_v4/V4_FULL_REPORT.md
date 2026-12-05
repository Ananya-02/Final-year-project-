# IS-MLPH v4: full report in simple language

*Made by `scripts_v4/v4_report.py` on 5 December 2026. Every result number is read from the saved result files
when the report is made. No result is estimated or typed by hand. The dates and times in section 4 come from the
run logs.*

## 1. The project in one paragraph

When a photo is edited with AI (something added, removed or replaced), we want to check later **whether** it was
edited and **where**. We do not keep the original photo. We keep only a **short code** (a "perceptual hash") made from
it: 640 bits (80 bytes) for the small model or 2,048 bits (256 bytes) for the large one. Later, the code of the photo
in question is compared with the stored code. The system must catch real edits, stay quiet on harmless changes (JPEG,
resizing, small crops, harmless AI re-encoding), and mark the edited area on a grid.

**Versions:**
- **v2**: the mid-semester method.
- **v3**: the redesigned method, frozen before its tests.
- **v4**: an attempt to improve v3. It is "post-hoc", because it was planned after v3's test results were seen.
  That is why v4 was judged on a **fresh test set** that no version had ever seen.

## 2. How to read the numbers (what "better" means)

| Measure | What it means | Range | Better when |
|---|---|---|---|
| **Edits caught (TPR)** | Share of real edits the method flags | 0 to 1 | **Higher** (1 = every edit caught) |
| **False alarms (FPR)** | Share of harmless photos wrongly flagged | 0 to 1 | **Lower** (0 = never wrong). All methods are set to about 0.01 (1%) on tuning photos, so they are compared at the same strictness. |
| **False alarms on harmless AI copies** | Share of AI re-encodings that keep the content but are wrongly flagged | 0 to 1 | **Lower** |
| **AUC** | How well the scores separate edits from harmless photos at every possible strictness | 0.5 to 1 | **Higher** (1 = perfect, 0.5 = guessing) |
| **Overlap (IoU)** | How well the marked area matches the true edited area | 0 to 1 | **Higher** (1 = exact match) |
| **Three-way score (macro-F1)** | How well each photo is put in the right group: ordinary change, harmless AI copy, or real edit | 0 to 1 | **Higher** |
| **Caught under attack** | Share of edits still caught when an attacker tries to hide them | 0 to 1 | **Higher** |
| **[a, b]** | 95% confidence interval: the true value is very likely in this range | - | Narrow is more certain |
| **v4 minus v3** | The difference, measured on the same photos | - | Above 0 means v4 is higher |

**How the winner is decided (fixed before the report was read):**
- **Rows with a paired interval:** when the interval of "v4 minus v3" does not include 0, the better model wins.
  Otherwise the row is a **tie (unclear)**.
- **Rows with two separate intervals:** a model wins only if the two intervals do not overlap.
- **Rows without intervals:** a model wins if it is better by at least 0.01. Otherwise the row is
  **about equal**. These rows are marked "no interval" and are weaker evidence.

**Which part of the model is compared:** "v3" and "v4" mean the full checker (a small network that compares the two
codes), unless a table says **code only**. Code only means just counting how many bits differ.

## 3. Data

**Training and tuning (the same as v3):** 56,906 training images from
4,726 photos, and 23,057 tuning (validation) images from
891 photos. They come from three public sets of AI edits: SAGI-D (30,912),
PIPE (25,939) and UltraEdit (23,112). Training and tuning photos never overlap. The tuning
photos chose every v4 change and every threshold.

**The fresh test (v4's only real test):** 26,830 images in total, of which 25,241 were compared with
their original photo, from 1,589 photos. None of these photos was used by v2 or v3, or by any
training, tuning or earlier test. Look-alike photos were removed automatically.

| Test set | What it is | Photos | Ordinary changes | Harmless AI copies | Real edits |
|---|---|---|---|---|---|
| FragFake | edits made by 4 AI editing tools | 249 | 3,237 | 449 | 996 |
| HumanEdit | edits requested by people, made with DALL-E 2 | 892 | 11,596 | 1,092 | 892 |
| SAGI-D | inpainting edits by many models | 448 | 5,824 | 648 | 507 |

- **Ordinary changes:** JPEG and WebP compression, resizing, small crops, light blur and noise. They must not be flagged.
- **Harmless AI copies:** the photo is passed through an AI image encoder and decoder, so the content stays the same.
  They must not be flagged.
- **Real edits:** content that changes what the photo shows. They must be flagged.

After images that could not be paired were removed, 25,241 images from 1,589 photos were
scored.

## 4. What was done (execution, in order)

1. **Plan written first (4 December 2026):** `docs_v4/PLAN_v4.md` fixed the data roles, the changes to try and the
   rule for keeping a change, before any v4 model was trained.
2. **Two machines:** the lab PC (CPU) and a Google Colab GPU (NVIDIA L4).
   - **Gate G1:** the GPU's image features had to match the PC's features.
   - The training features (about 80,000 images) were then made on the GPU.
3. **Gate G2 (starting point):** v3 was trained again on the GPU features, 3 times with different random seeds. Its
   edits caught on the tuning photos had to stay within 0.02 of v3.
   - Small: 0.814 against v3's 0.813.
   - Large: 0.921 against 0.925.
   - **Passed.** This retrained v3 is the "baseline" that every change was compared with.
4. **Three changes tried (Plan A)**, each trained 3 times and judged on tuning photos only:
   - **M6:** small edits count 3 times more in training. Target: better marking of small edits.
   - **M4:** the code itself is trained to agree with the full checker. Target: the code alone catches more.
   - **M2:** at check time, 27 small shifts and crops of the stored code are tried. Target: fewer false alarms on crops.
5. **Keeping rule (fixed in advance).** A change is kept only if:
   - its target improves in all 3 runs, by more than the normal run-to-run spread, and
   - it loses at most 0.01 in edits caught, adds at most 0.01 false alarms on harmless AI copies, and loses at most
     0.01 in overlap.
6. **v4 frozen (5 December 2026, 08:23):**
   - **v4 small** (640 bits) = v3 small + M4.
   - **v4 large** (2,048 bits) = v3 large + M6.
   - Thresholds were set on tuning photos. Nothing could change after this point.
7. **Fresh test (5 December 2026):**
   - Image features for all 26,830 fresh images were made on the PC (10:27 to 17:02).
   - The other methods were scored at the same time.
   - v2, v3, v4 and the other methods were then scored **once** (finished at 18:51).
   - A safety check stopped the run once, because a file was not yet saved in git. The run then resumed; no result
     had been read.
8. **Attacks (on the Colab GPU):** realistic AI re-editing (A3) and steered AI re-editing (A4) were run on v3 and v4.
   They used the same 404 photos for both versions. The invisible pixel attacks (A1/A2) were run on v3 only.

## 5. Validation results that chose v4 (tuning photos; average of 3 runs; baseline -> changed)

| Change | Code size | Its target (baseline -> changed) | Edits caught | Harmless false alarms | Overlap | Decision |
|---|---|---|---|---|---|---|
| M6 small-edit training | 640 | small-edit overlap 0.370 -> 0.425 | 0.814 -> 0.816 | 0.036 -> 0.034 | 0.576 -> 0.571 | passed the rule |
| M6 small-edit training | 2048 | small-edit overlap 0.426 -> 0.448 | 0.921 -> 0.924 | 0.028 -> 0.030 | 0.650 -> 0.650 | passed the rule |
| M4 teach the code | 640 | code-only edits caught 0.410 -> 0.515 | 0.814 -> 0.808 | 0.036 -> 0.042 | 0.576 -> 0.566 | passed the rule |
| M4 teach the code | 2048 | code-only edits caught 0.396 -> 0.523 | 0.921 -> 0.909 | 0.028 -> 0.035 | 0.650 -> 0.610 | failed the rule |
| M2 undo crops | 640 | false alarms on crops/resizes 0.023 -> 0.027 | 0.814 -> 0.714 | 0.036 -> 0.024 | 0.576 -> 0.405 | failed the rule |
| M2 undo crops | 2048 | false alarms on crops/resizes 0.023 -> 0.026 | 0.921 -> 0.648 | 0.028 -> 0.020 | 0.650 -> 0.323 | failed the rule |
| M4 + M6 together | 640 | code-only edits caught 0.410 -> 0.491; small-edit overlap 0.370 -> 0.372 | 0.814 -> 0.807 | 0.036 -> 0.041 | 0.576 -> 0.549 | failed the rule |

M6 passed for both sizes. For 640 bits, M4 and M6 together failed, so the single change with the larger gain (M4)
was used. M4 failed for 2,048 bits, because it cost too many caught edits and too much overlap. M2 failed for both
sizes.

## 6. Fresh-test results: every method

All methods were set to about 1% false alarms on tuning photos.

| Method | Edits caught [95% CI] | False alarms, ordinary | False alarms, AI copies | AUC |
|---|---|---|---|---|
| v3 large (2,048 bits) | 0.905 [0.893, 0.916] | 0.012 | 0.061 | 0.982 |
| v4 large (2,048 bits) | 0.887 [0.876, 0.900] | 0.011 | 0.046 | 0.976 |
| v3 small (640 bits) | 0.718 [0.700, 0.736] | 0.011 | 0.053 | 0.920 |
| v4 small (640 bits) | 0.695 [0.677, 0.714] | 0.010 | 0.068 | 0.928 |
| v4 small, code only | 0.469 [0.449, 0.491] | 0.008 | 0.069 | 0.845 |
| v3 large, code only | 0.457 [0.435, 0.478] | 0.011 | 0.070 | 0.831 |
| v3 small, code only | 0.435 [0.414, 0.457] | 0.009 | 0.090 | 0.828 |
| v4 large, code only | 0.435 [0.413, 0.457] | 0.009 | 0.054 | 0.828 |
| v2 (640 bits) | 0.436 [0.413, 0.460] | 0.010 | 0.068 | 0.847 |
| v2, checker | 0.433 [0.411, 0.458] | 0.011 | 0.057 | 0.847 |
| PhotoDNA approximation | 0.407 [0.383, 0.430] | 0.011 | 0.000 | 0.900 |
| MADPHash-lite (base paper, reduced) | 0.336 [0.315, 0.357] | 0.015 | 0.003 | 0.878 |
| ISCC | 0.220 [0.201, 0.240] | 0.005 | 0.000 | 0.869 |
| Blockhash | 0.148 [0.133, 0.165] | 0.012 | 0.002 | 0.782 |
| rHash | 0.122 [0.109, 0.137] | 0.013 | 0.004 | 0.776 |
| PDQ (Meta) | 0.076 [0.065, 0.087] | 0.010 | 0.000 | 0.830 |
| Sharpness only (trivial) | 0.003 [0.001, 0.005] | 0.013 | 0.000 | 0.682 |

**v3 and v4 are far ahead of v2 and of the published methods.** Sections 7 to 15 compare v3 and v4 case by case.

## 7. Case 1: overall (all fresh photos)

| Size | Measure | Better when | v3 | v4 | v4 minus v3 [95% CI] | Winner |
|---|---|---|---|---|---|---|
| large | Edits caught (TPR) | higher | 0.905 | 0.887 | -0.017 [-0.024, -0.011] | **v3** |
| large | False alarms, ordinary changes (FPR) | lower | 0.012 | 0.011 | -0.001 [-0.002, +0.000] | tie (unclear) |
| large | False alarms, harmless AI copies | lower | 0.061 | 0.046 | -0.015 [-0.021, -0.009] | **v4** |
| large | Overall separation (AUC) | higher | 0.982 | 0.976 | -0.006 [-0.009, -0.004] | **v3** |
| small | Edits caught (TPR) | higher | 0.718 | 0.695 | -0.022 [-0.031, -0.013] | **v3** |
| small | False alarms, ordinary changes (FPR) | lower | 0.011 | 0.010 | -0.001 [-0.003, -0.000] | **v4** |
| small | False alarms, harmless AI copies | lower | 0.053 | 0.068 | +0.014 [+0.008, +0.022] | **v3** |
| small | Overall separation (AUC) | higher | 0.920 | 0.928 | +0.009 [+0.003, +0.014] | **v4** |

## 8. Case 2: each test set (edits caught; higher is better)

| Size | Test set | v3 caught | v4 caught | v4 minus v3 [95% CI] | Winner |
|---|---|---|---|---|---|
| large | FragFake | 0.889 | 0.872 | -0.016 [-0.025, -0.007] | **v3** |
| large | HumanEdit | 0.930 | 0.912 | -0.018 [-0.028, -0.006] | **v3** |
| large | SAGI-D | 0.892 | 0.872 | -0.019 [-0.032, -0.008] | **v3** |
| small | FragFake | 0.691 | 0.670 | -0.021 [-0.038, -0.005] | **v3** |
| small | HumanEdit | 0.717 | 0.690 | -0.027 [-0.043, -0.010] | **v3** |
| small | SAGI-D | 0.772 | 0.755 | -0.017 [-0.033, -0.002] | **v3** |

## 9. Case 3: a different strictness (thresholds set only on v2's kinds of ordinary change)

Edits caught; higher is better.

| Size | v3 caught | v4 caught | v4 minus v3 [95% CI] | Winner |
|---|---|---|---|---|
| large | 0.913 | 0.900 | -0.013 [-0.018, -0.007] | **v3** |
| small | 0.748 | 0.732 | -0.015 [-0.024, -0.006] | **v3** |

## 10. Case 4: by size of the edit (edits caught; higher is better)

| Model size | Edit size | Edits | v3 caught | v4 caught | Winner |
|---|---|---|---|---|---|
| large | large (over 15%) | 641 | 0.985 | 0.981 | about equal (no interval) |
| large | medium (3-15%) | 565 | 0.951 | 0.919 | **v3** (no interval) |
| large | small (under 3%) | 193 | 0.582 | 0.560 | **v3** (no interval) |
| small | large (over 15%) | 641 | 0.917 | 0.912 | about equal (no interval) |
| small | medium (3-15%) | 565 | 0.680 | 0.647 | **v3** (no interval) |
| small | small (under 3%) | 193 | 0.302 | 0.247 | **v3** (no interval) |

## 11. Case 5: by AI editing tool (edits caught; higher is better)

| Editing tool | Edits | v3 large | v4 large | Winner (large) | v3 small | v4 small | Winner (small) |
|---|---|---|---|---|---|---|---|
| Flux (FragFake) | 249 | 0.920 | 0.902 | **v3** (no interval) | 0.703 | 0.672 | **v3** (no interval) |
| Gemini-IG (FragFake) | 249 | 0.929 | 0.904 | **v3** (no interval) | 0.732 | 0.710 | **v3** (no interval) |
| GoT (FragFake) | 249 | 0.767 | 0.767 | about equal (no interval) | 0.566 | 0.557 | about equal (no interval) |
| Step1X-Edit (FragFake) | 249 | 0.940 | 0.917 | **v3** (no interval) | 0.762 | 0.740 | **v3** (no interval) |
| DALL-E 2 (HumanEdit) | 892 | 0.930 | 0.912 | **v3** (no interval) | 0.717 | 0.690 | **v3** (no interval) |

The SAGI-D edits come from many small groups of models (most groups have fewer than 20 edits), so they are not
listed one by one. The SAGI-D total is in Case 2.

## 12. Case 6: false alarms by kind of ordinary change (lower is better)

"hard:" changes are stronger than those used to set the thresholds. "v2:" changes are the ones v2 was tested on.

| Change | Photos | v3 large | v4 large | Winner (large) | v3 small | v4 small | Winner (small) |
|---|---|---|---|---|---|---|---|
| hard:blur2 | 1589 | 0.024 | 0.021 | about equal (no interval) | 0.020 | 0.017 | about equal (no interval) |
| hard:crop25 | 1589 | 0.027 | 0.016 | **v4** (no interval) | 0.013 | 0.006 | about equal (no interval) |
| hard:crop50 | 1589 | 0.019 | 0.015 | about equal (no interval) | 0.032 | 0.036 | about equal (no interval) |
| hard:jpeg40 | 1589 | 0.005 | 0.008 | about equal (no interval) | 0.006 | 0.006 | about equal (no interval) |
| hard:noise8 | 1589 | 0.007 | 0.010 | about equal (no interval) | 0.010 | 0.005 | about equal (no interval) |
| hard:resize25 | 1589 | 0.030 | 0.034 | about equal (no interval) | 0.024 | 0.026 | about equal (no interval) |
| v2:crop10 | 1589 | 0.012 | 0.008 | about equal (no interval) | 0.006 | 0.004 | about equal (no interval) |
| v2:crop30 | 1589 | 0.025 | 0.018 | about equal (no interval) | 0.017 | 0.010 | about equal (no interval) |
| v2:jpeg50 | 1589 | 0.002 | 0.005 | about equal (no interval) | 0.004 | 0.004 | about equal (no interval) |
| v2:jpeg90 | 1589 | 0.000 | 0.000 | about equal (no interval) | 0.001 | 0.001 | about equal (no interval) |
| v2:resize_half | 1589 | 0.002 | 0.004 | about equal (no interval) | 0.003 | 0.003 | about equal (no interval) |
| v2:size_match | 1589 | 0.000 | 0.001 | about equal (no interval) | 0.001 | 0.000 | about equal (no interval) |
| v2:webp75 | 1589 | 0.006 | 0.007 | about equal (no interval) | 0.006 | 0.006 | about equal (no interval) |

## 13. Case 7: false alarms on harmless AI copies, by kind (lower is better)

- "full": the whole photo is passed through the encoder.
- "region": only part of the photo is.
- "sdxl" is an encoder never seen in training.

| Change | Photos | v3 large | v4 large | Winner (large) | v3 small | v4 small | Winner (small) |
|---|---|---|---|---|---|---|---|
| ai:sdxl:full | 404 | 0.012 | 0.009 | about equal (no interval) | 0.014 | 0.012 | about equal (no interval) |
| ai:sdxl:spliced | 196 | 0.017 | 0.019 | about equal (no interval) | 0.009 | 0.015 | about equal (no interval) |
| ai:taesd:full | 923 | 0.050 | 0.031 | **v4** (no interval) | 0.044 | 0.068 | **v3** (no interval) |
| ai:taesd:spliced | 666 | 0.119 | 0.096 | **v4** (no interval) | 0.103 | 0.116 | **v3** (no interval) |

## 14. Case 8: the code alone (no checker network)

| Code size | Measure | Better when | v3 code | v4 code | Winner |
|---|---|---|---|---|---|
| 640 bits | Edits caught | higher | 0.435 | 0.469 | **v4** (no interval) |
| 640 bits | False alarms, harmless AI copies | lower | 0.090 | 0.069 | **v4** (no interval) |
| 640 bits | AUC | higher | 0.828 | 0.845 | **v4** (no interval) |
| 2048 bits | Edits caught | higher | 0.457 | 0.435 | **v3** (no interval) |
| 2048 bits | False alarms, harmless AI copies | lower | 0.070 | 0.054 | **v4** (no interval) |
| 2048 bits | AUC | higher | 0.831 | 0.828 | about equal (no interval) |

v4 small code against v2's code (both 640 bits): 0.469 against 0.436, difference +0.033 [+0.018, +0.048], better. v3's codes did not beat v2's code, so this is a real v4 gain.

## 15. Case 9: marking where the edit is (overlap, IoU; higher is better)

These are the 1,399 real edits with a known edited area.

| Model size | Grid | Edit size | v3 overlap [95% CI] | v4 overlap [95% CI] | Winner |
|---|---|---|---|---|---|
| large | 8x8 | all | 0.622 [0.608, 0.637] | 0.603 [0.590, 0.617] | tie (intervals overlap) |
| large | 8x8 | large (over 15%) | 0.730 [0.716, 0.744] | 0.709 [0.695, 0.722] | tie (intervals overlap) |
| large | 8x8 | medium (3-15%) | 0.606 [0.588, 0.624] | 0.576 [0.558, 0.596] | tie (intervals overlap) |
| large | 8x8 | small (under 3%) | 0.311 [0.264, 0.359] | 0.327 [0.285, 0.373] | tie (intervals overlap) |
| large | 16x16 | all | 0.618 [0.606, 0.631] | 0.597 [0.585, 0.610] | tie (intervals overlap) |
| large | 16x16 | large (over 15%) | 0.725 [0.712, 0.738] | 0.706 [0.693, 0.720] | tie (intervals overlap) |
| large | 16x16 | medium (3-15%) | 0.590 [0.575, 0.604] | 0.556 [0.541, 0.571] | **v3** (intervals apart) |
| large | 16x16 | small (under 3%) | 0.347 [0.315, 0.384] | 0.356 [0.323, 0.393] | tie (intervals overlap) |
| small | 8x8 | all | 0.501 [0.487, 0.516] | 0.473 [0.459, 0.489] | tie (intervals overlap) |
| small | 8x8 | large (over 15%) | 0.620 [0.605, 0.635] | 0.601 [0.586, 0.617] | tie (intervals overlap) |
| small | 8x8 | medium (3-15%) | 0.450 [0.432, 0.469] | 0.426 [0.407, 0.445] | tie (intervals overlap) |
| small | 8x8 | small (under 3%) | 0.256 [0.218, 0.297] | 0.185 [0.151, 0.224] | tie (intervals overlap) |
| small | 16x16 | all | 0.460 [0.448, 0.473] | 0.447 [0.435, 0.461] | tie (intervals overlap) |
| small | 16x16 | large (over 15%) | 0.599 [0.586, 0.613] | 0.588 [0.575, 0.603] | tie (intervals overlap) |
| small | 16x16 | medium (3-15%) | 0.409 [0.394, 0.425] | 0.394 [0.379, 0.409] | tie (intervals overlap) |
| small | 16x16 | small (under 3%) | 0.147 [0.125, 0.171] | 0.135 [0.113, 0.159] | tie (intervals overlap) |

## 16. Case 10: putting each photo in the right group (higher is better unless marked lower)

| Model size | Measure | Better when | v3 | v4 | Winner |
|---|---|---|---|---|---|
| large | Three-way score (macro-F1) | higher | 0.903 [0.897, 0.908] | 0.905 [0.899, 0.910] | tie (intervals overlap) |
| large | Ordinary change called ordinary | higher | 0.966 | 0.970 | about equal (no interval) |
| large | Harmless AI copy called harmless copy | higher | 0.843 | 0.852 | about equal (no interval) |
| large | Real edit called real edit | higher | 0.901 | 0.880 | **v3** (no interval) |
| large | Ordinary change mistaken for AI copy | lower | 0.028 | 0.025 | about equal (no interval) |
| large | AI copy mistaken for ordinary change | lower | 0.101 | 0.107 | about equal (no interval) |
| small | Three-way score (macro-F1) | higher | 0.794 [0.788, 0.801] | 0.774 [0.768, 0.781] | **v3** (intervals apart) |
| small | Ordinary change called ordinary | higher | 0.889 | 0.912 | **v4** (no interval) |
| small | Harmless AI copy called harmless copy | higher | 0.829 | 0.687 | **v3** (no interval) |
| small | Real edit called real edit | higher | 0.727 | 0.721 | about equal (no interval) |
| small | Ordinary change mistaken for AI copy | lower | 0.105 | 0.082 | **v4** (no interval) |
| small | AI copy mistaken for ordinary change | lower | 0.115 | 0.236 | **v3** (no interval) |

## 17. Case 11: attacks

### Realistic AI re-editing, best of 8 tries (A3)

- An AI inpainting model redraws the edited area 8 times, and the attacker keeps the try that is least suspicious.
- Only tries that still change the meaning are counted. CLIP checks this automatically.
- 2,163 of 3,195 images were counted, on 328 of
  404 photos.
- These are the same photos as v3's test, not fresh ones.

Caught even with the best try; higher is better.

| Model size | Edit size | v3 caught [95% CI] | v4 caught [95% CI] | Winner |
|---|---|---|---|---|
| large | all | 0.900 [0.870, 0.929] | 0.884 [0.852, 0.912] | tie (intervals overlap) |
| large | large (over 15%) | 0.998 [0.993, 1.000] | 0.998 [0.995, 1.000] | tie (intervals overlap) |
| large | medium (3-15%) | 0.930 [0.885, 0.970] | 0.904 [0.848, 0.952] | tie (intervals overlap) |
| large | small (under 3%) | 0.536 [0.429, 0.661] | 0.482 [0.381, 0.595] | tie (intervals overlap) |
| small | all | 0.789 [0.749, 0.825] | 0.780 [0.739, 0.817] | tie (intervals overlap) |
| small | large (over 15%) | 0.963 [0.941, 0.982] | 0.962 [0.940, 0.980] | tie (intervals overlap) |
| small | medium (3-15%) | 0.767 [0.689, 0.833] | 0.733 [0.656, 0.807] | tie (intervals overlap) |
| small | small (under 3%) | 0.256 [0.161, 0.357] | 0.268 [0.179, 0.369] | tie (intervals overlap) |

### AI re-editing steered against one model (A4)

The inpainting is steered step by step to lower the chosen model's score.
- Without steering, v3 large caught 0.937 and v4 large caught 0.926.
- The steering lowered its target's score in 94.3% (v3) and
  92.6% (v4) of the cases, so it is a real attack.
- The worse of the 2 tries counts. Higher is better.

| Edit size | v3 large, attack aimed at v3 large [95% CI] | v4 large, attack aimed at v4 large [95% CI] | Winner |
|---|---|---|---|
| all | 0.563 [0.541, 0.585] | 0.532 [0.506, 0.557] | tie (intervals overlap) |
| large (over 15%) | 0.628 [0.611, 0.644] | 0.620 [0.597, 0.640] | tie (intervals overlap) |
| medium (3-15%) | 0.568 [0.526, 0.602] | 0.541 [0.496, 0.578] | tie (intervals overlap) |
| small (under 3%) | 0.362 [0.293, 0.431] | 0.259 [0.195, 0.322] | tie (intervals overlap) |

### Invisible pixel attack (A1)

Every pixel is changed by at most 2 out of 255, by an attacker who knows the model exactly. It was run on v3 only,
on 500 edits. v3 large caught 0.896 before the attack and 0.002
after it. It was not run on v4, so there is no comparison.

## 18. Scoreboard and conclusion

Across all the comparison rows above (Cases 1 to 11):
- **v3 won 32** rows.
- **v4 won 12** rows.
- **68** rows were ties or about equal.

The rows are not equally important. The main measure is "edits caught" in Case 1.

**Which model is better, case by case:**
- **Main measure, edits caught:** **v3 is better at both sizes.** The gap is about 2 edits in 100, small but clear.
- **False alarms on harmless AI copies:** **v4 large is better** than v3 large. **v3 small is better** than v4 small.
- **The code alone:** **v4 small is better.** It is the only code that beats v2's code.
- **Marking where the edit is:** **v3 is better or equal.** For small edits, v4 large is slightly ahead, but not
  clearly.
- **Attacks:** v3 and v4 are about equal. Neither resists an attacker who knows the model and steers the AI.

**Conclusion:** v3 stays the main method. v4 is an honest, partly negative result. The changes helped their own
targets on the tuning photos, but they did not raise the main measure on new photos. This is exactly why every claim
here is checked on photos that no version had seen.

**Limitations and future work:**
- The invisible pixel attack on v4 was not run.
- A defence that uses two different models together has not been tested.
- Other planned changes were not tried (M3, M5, M7-M12, O1-O4).
- The project has not yet been tested on our own photos.
- Generalisation to editing tools not seen in training is still weak.

*Files: `outputs/v4/final_fresh/` (fresh test), `outputs/v4/changes/` (validation verdicts),
`outputs/v4/final_attacks/` and `outputs/v4/posthoc_v3/` (attacks), `configs_v4/frozen_v4.json` (the frozen design),
`RESULTS.md` (all results).*
