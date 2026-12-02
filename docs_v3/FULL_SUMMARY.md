# IS-MLPH project: full summary, from the start to today (2 December 2026, about 11:10)

This document explains in simple English what was built, how, with which data and models, what was
measured, and how the new version (v3) compares with the first version (v2) **so far**. Every number comes
from a file that a script wrote. Where a number is only a practice number, it says so.

**The most important point first:** v3 has **no final results yet**. The final tests have not been run.
The v3 numbers below are *validation* numbers. They are good for choosing settings, but they are not proof
that v3 works on new data. Section 9 explains exactly why.

## 1. What the project is
- **Goal:** a short binary code (a "hash") for an image. The code should stay almost the same when someone
  makes harmless changes (JPEG compression, resizing, blur, noise). It should change clearly when someone
  makes a **semantic edit**, for example removing a person or an object with AI inpainting.
- **Three kinds of image pairs:**
  - *benign*: the same photo after an ordinary change
  - *harmless AI copy*: the same photo passed through an AI encoder and decoder (a "VAE round trip"). It
    looks the same but is regenerated.
  - *semantic edit*: an object was really changed, added or removed
- **Extra goal:** show **where** the edit is, using only the two stored hashes (the original's and the
  suspect's), as a map.
- **Base paper:** Steinebach and Yannikos, "Robust Hashing Meets Inpainting", ARES 2025.
- **Machine:** Windows 11, Intel i7-13700, 15.7 GB RAM, **no GPU**. Everything runs on the CPU.

## 2. Version 2 (v2): how it was built
v2 is finished and protected. Its files, results and logs are not changed. It is saved under the git tag
`v2-final`, in a backup folder, and with 599 file checksums.

### 2.1 Workflow of v2
1. **Setup and data audit.** Check the machine, the licences and what each dataset really contains.
2. **Download datasets.** SAGI-D, MagicBrush, OpenSDI, TGIF2 and a DISC21 sample.
3. **Make labelled pairs.** Each photo gets benign copies, harmless AI copies (VAE) and its real edits.
   A CLIP model measures how much the meaning of the edited area changed. Edits below a limit are called
   *ambiguous* and are kept out of training and the main tables (they get their own tables).
4. **Check the labels by eye.** 72 examples were looked at by Claude. **No person has checked any yet.**
5. **Cache features.** A frozen DINOv2 model turns every image into 1 summary vector and 256 patch
   vectors. These are stored so training is fast.
6. **Train the hash network** on SAGI-D training photos only.
7. **Run baselines:** five classical hashes, two untrained DINOv2 hashes, a PhotoDNA approximation,
   a reduced MADPHash, and a sharpness-only check.
8. **Evaluate on five test sets** with fixed thresholds (at most 1% false alarms on validation images).
9. **Extra studies:** ablations (turning parts off), hash sizes, robustness to strong changes, a
   hardest-of-N attacker, a white-box attack, and Phase 8 (new edits made with Stable Diffusion).

### 2.2 v2 models
| Model | Used for |
|---|---|
| DINOv2 ViT-S/14, frozen, 224 x 224 pixels | image features (the backbone) |
| IS-MLPH hash network (443,564 trainable parameters: 433,480 hash network, 10,084 head) | the hash, 640 bits |
| CLIP ViT-B/16 | measuring how much an edit changed the meaning (labels only) |
| Stable Diffusion VAE | making harmless AI copies |
| Stable Diffusion inpainting | Phase 8 new edits |
| k-means on patch features (6 clusters) | pseudo-objects |

- **The 640 bits:** 128 global bits plus an 8 x 8 grid of cells with 8 bits each.
- **The score:** half from the global hash plus half from the 10% most different cells.
- **The head:** a small network that sees **only the two hashes**. It predicts the three classes and an
  8 x 8 edit map.

### 2.3 v2 data (pairs and photos)
| Dataset | Role | Benign pairs | Harmless copies | Semantic edits | Ambiguous | Photos |
|---|---|---|---|---|---|---|
| SAGI-D train | training | 11,627 | 3,322 | 2,247 | 648 | 1,661 |
| SAGI-D val | validation, thresholds | 1,904 | 544 | 367 | 114 | 272 |
| SAGI-D test | test | 2,912 | 832 | 525 | 175 | 416 |
| MagicBrush | test (external) | 7,371 | none | 826 | 227 | 535 |
| OpenSDI | test (external) | 2,961 | none | 303 | 120 | 423 |
| TGIF2 | test (external) | 2,331 | none | 992 | 1,811 | 333 |

- **MagicBrush photo counts:** 535 photos for turn 1. Later turns have 319.
- **DISC21:** about 3,000 pairs for a false-match check. Its licence is **not verified**, so its images
  are never shown.
- Splits are always by source photo, so no photo is in two splits.
- v2 trained on **SAGI-D only**. The other four sets were used only for testing.

### 2.4 v2 results (test sets, measured)
Detection (hash score, 640 bits). TPR means the share of edits caught. "All real edits" also counts the
ambiguous edits as edits.

| Test set | TPR, labelled edits | TPR, all real edits | Edit-map IoU |
|---|---|---|---|
| SAGI-D | 0.857 [0.828, 0.885] | 0.754 | 0.409 |
| MagicBrush, first turns | 0.465 | 0.437 | 0.067 |
| MagicBrush, later turns | 0.324 | 0.282 | 0.053 |
| OpenSDI | 0.535 | 0.437 | 0.128 |
| TGIF2 | 0.339 | 0.184 | 0.068 |

- On SAGI-D the false-alarm rate is 0.008 and the AUC is 0.971.
- **Compared with the reduced MADPHash-lite** (our own version, 2,048 bits, not the official method):
  its TPR on SAGI-D is 0.945, higher than v2's 0.857. On the other four sets it is also higher. But it
  flags 0.178 of the harmless AI copies as edits, against 0.031 for v2.
- **Against sharpness alone** v2 is clearly better in all 20 AUC comparisons, so sharpness is not the
  only thing it uses. Other shortcuts cannot be ruled out.
- **Strong changes:** false alarms were 0.125 after resizing to 25% and back, 0.155 after blur radius 2,
  and 0.065 after cropping about 5% of the long side.
- **Three classes:** the head named 373 of 832 harmless copies correctly. 994 of 2,912 benign changes
  were called harmless. Macro-F1 was 0.633.
- **Hardest-of-N attacker** (the attacker picks the edit that is hardest to catch): the evasion rate was 0.216 on
  SAGI-D and 0.845 on TGIF2.
- **White-box attack** (attacker knows the model): 22 of the 23 edits that were caught before the attack
  were missed afterwards. So v2 is **not** robust against a white-box attacker.
- **Phase 8** (60 SAGI-D test photos, 196 new Stable Diffusion edits from 58 photos): the hash missed
  12 of 196 edits. With the hardest edit of each photo it missed 8 of 58 photos (0.138 [0.052, 0.241]).
  These photos were already in the main test, so this is not a test on new photos.
- **Hash size study** (one seed each): TPR 0.787 at 256 bits, 0.836 at 384, 0.857 at 640, 0.869 at 1,280.
- **Ablations:** removing the local branch gave the lowest TPR (0.821). All ablation intervals overlap
  the main model's. Each had only one seed, so small differences are not evidence.

### 2.5 v2's six weak points
1. Performance drops on datasets other than SAGI-D.
2. Small edits are hard to detect.
3. Localization is weak outside SAGI-D.
4. The three-class head confuses harmless AI copies with normal changes.
5. White-box attacks succeed.
6. MADPHash-lite is better on several detection numbers.

## 3. Version 3 (v3): why and what
**Request:** build a better, separate version. Measure it fairly against v2. Do not delete anything. Do not
claim universal generalisation.

### 3.1 What was found in v2's code
On v2's SAGI-D validation photos the trained v2 hash found *fewer* edits (0.831) than the raw DINOv2
features it is made from (0.888). These are practice numbers, because the threshold was fitted on the same
photos. The likely causes:
- 8 x 8 cells with 8 bits each: a small edit fills only a small part of a cell
- half of the score comes from the global hash, which can hide a small local edit
- the head sees only one distance per cell
- training on SAGI-D only, at 224 pixels, with few kinds of ordinary change and one kind of harmless copy
- no attacked images in training

### 3.2 What v3 changes
| Part | v2 | v3 |
|---|---|---|
| Input size | 224 pixels | 448 pixels (32 x 32 patches pooled to 16 x 16) |
| Grid | 8 x 8 cells | 16 x 16 cells |
| Score | 0.5 global + top 10% of cells | 0.2 global + top 2% of cells |
| Cell mixing | none | small convolution so cells can see their neighbours (attention is also tested) |
| Head | one distance per cell | sees which bits differ in each cell |
| Training data | SAGI-D | SAGI-D + PIPE + UltraEdit + made-up small edits |
| Benign changes | few | JPEG, WebP, resize to 25%, crops from any side, blur up to radius 2.2, noise, colour, combinations |
| Harmless copies | SD VAE | SD VAE and TAESD (SDXL VAE kept out as an unseen test) |
| Losses | v2's | class-balanced, ranking, focal + Dice for the map, distance terms, optional worst-case feature change |
| Seeds | 1 | 3 for the base model, and 3 for each final model |

- **Backbone:** still DINOv2-small (frozen). The bigger one did not help in the practice test.
- **Hash sizes tested:** 640 bits (8 x 8 and 16 x 16 versions), 1,152 bits (base) and 2,048 bits. The
  640-bit size equals v2's. The 2,048-bit size equals MADPHash-lite's. **The hash size is always reported.**
- **Same rule for the head:** it still sees only the two hashes, never the images.

### 3.3 v3 data
| Dataset | Licence | Role | Photos (train / val) |
|---|---|---|---|
| SAGI-D | as in v2 | training, validation | 1,655 / 270 |
| PIPE (object removal) | CC BY 4.0 | training, validation, with masks | 1,699 / 290 |
| UltraEdit | CC BY 4.0 | training, validation, **detection only** (its masks did not fit the edits) | 1,372 / 331 |

- **Images:** 79,963 images are listed. 79,958 are stored as features (5 made-up edits could not be made
  visible). Training uses 51,334 pairs from 4,726 photos. Validation uses 21,995 pairs from 891 photos
  (plus 170 ambiguous edits that are never trained on, so 22,165 scored images).
- **What the validation set contains:** 17,820 benign images, 1,431 harmless AI copies, 1,854 real edits,
  890 made-up edits and 170 ambiguous edits.
- **Made-up edits:** pasted real object shapes, copies inside one photo, and OpenCV fills. They cover 0.3%
  to 12% of the image, and about 60% are under 3%. Half also get an AI round trip inside the mask, so
  AI traces alone do not mean "edit".
- **Cleaning:** every training and validation photo was compared by content with every test photo, old
  and new. 37 photos were removed (465 images).

**New final tests (never used to build anything):**
| Dataset | Licence | Photos | Edits | Notes |
|---|---|---|---|---|
| FragFake | Apache 2.0 | 250 | 1,000 | Gemini-IG, GoT, Step1X-Edit and Flux (250 each). No masks, so detection only |
| HumanEdit | CC BY 4.0 | 895 | 895 | DALL-E 2 edits, with masks. A watermark corner is replaced for every method |
| SAGI-D unused test photos | as in v2 | 447 | 500 | photos never downloaded or scored before |

- Up to 200 photos in each new test also get a copy through the **SDXL VAE**, which is not in training.
- 8 photos were removed from these tests because they matched other photos.
- **Old tests** (v2's five sets): v3 results there are labelled **post-hoc**, because v2's results on them
  were already known before v3 was designed.
- **Not used:** Semi-Truths (licence terms unclear) and the other OpenSDI generators (originals could not
  be matched).

### 3.4 One leaked photo in v2 (found and reported)
The SAGI-D training photo `r281b1860t_Q91` is the same image as the test photo `r555d6be1t_Q83`. Leaving
out its 4 edits changes v2's hash TPR from 0.8571 to 0.8580 and its AUC from 0.9714 to 0.9715. So the leak
did not raise v2's score. It is reported, v2's results are not changed, and that photo is left out of every
v2 versus v3 comparison.

### 3.5 Workflow of v3
1. Save v2 (tag, backup, checksums). Diagnose v2's code. **[done]**
2. Download and check new data. Remove photos close to any test photo. **[done]**
3. Write the rule for choosing the final design, **before the first training run**. **[done]**
4. Extract features for all 79,958 images (12,595 seconds, 0 failed photos, 7.4 GB). **[done]**
5. Score v2 and every baseline on the validation images (4,891 seconds). **[done]**
6. Train 19 jobs, one after another. **[12 of 19 running or done]**
7. Test whether the `feature_attack` change really makes the model harder to attack. **[waiting]**
8. Apply the rule, train the combined changes at both sizes. **[waiting]**
9. Train the two final models with three seeds each. **[waiting]**
10. **Freeze:** write the design, thresholds and model checksums into a committed file. After this,
    nothing may change because of test results. **[waiting]**
11. Only then: score v2, the baselines and v3 on the test images. Evaluate. Run the final attacks. **[waiting]**
12. Write the results, make the v3 PDF, run all tests, check the 599 checksums, back up, commit. **[waiting]**

### 3.6 The rules that keep the comparison fair
- Thresholds always come from validation images, at most 1% false alarms. **No threshold is ever fitted
  on test images.** Three threshold setups are reported: all benign changes (main), only v2's kinds of
  benign change, and v2 at its own original thresholds.
- Every method is scored on exactly the same test images. The evaluation stops if any image is missing.
- 95% intervals resample whole source photos. Paired differences are not corrected for the number of
  comparisons. Every seed is shown on its own.
- **A lock in the code:** test images cannot be scored until the frozen design is committed and the code is
  unchanged. The scripts check this themselves.
- A change is adopted only if: its validation detection is above the **best** of the three base seeds, its
  false-alarm rate on harmless copies is not higher than the **highest** base seed, and its edit-map IoU is
  not lower than the **lowest** base seed.
- `feature_attack` must also make a pixel attack succeed clearly less often (95% paired interval below 0, with
  at least 10 usable edits).
- Baselines are named honestly: MADPHash-lite is our reduced version, the PhotoDNA baseline is an
  approximation, ISCC follows the paper's description. NeuralHash is **not available** (no legitimate
  model files were provided) and is not replaced.

## 4. The 19 training jobs (status at about 11:05)
All finished jobs ended with exit 0. Each job takes about 20 to 60 minutes. "Detection" is the validation
detection of real edits at 1% false alarms, averaged over PIPE, SAGI-D and UltraEdit. **These are
validation numbers used to choose settings, not results.**

| Job | What it tests | Bits | Detection (head) | Harmless-copy false alarms | Edit-map IoU |
|---|---|---|---|---|---|
| g16_1152 seed 2522 | the base model | 1,152 | 0.843 | 0.045 | 0.582 |
| g16_1152 seed 11 | base, another seed | 1,152 | 0.854 | 0.043 | 0.592 |
| g16_1152 seed 77 | base, another seed | 1,152 | 0.858 | 0.028 | 0.615 |
| g8_640 | 8 x 8 cells, 640 bits | 640 | 0.758 | 0.036 | 0.574 |
| g16_640 | 16 x 16 cells, 640 bits | 640 | 0.713 | 0.062 | 0.467 |
| g16_2048 | bigger hash | 2,048 | 0.891 | 0.038 | 0.648 |
| no_mixer | no neighbour mixing | 1,152 | 0.840 | 0.029 | 0.603 |
| attention | attention mixing | 1,152 | 0.833 | 0.028 | 0.581 |
| simple_head | head sees one distance per cell | 1,152 | 0.725 | 0.024 | 0.566 |
| v2_score_weights | v2's score weights | 1,152 | 0.865 | 0.031 | 0.600 |
| no_rank | no ranking loss | 1,152 | 0.835 | 0.036 | 0.608 |
| no_made_up | no made-up edits | 1,152 | in progress | in progress | in progress |

**Still to run:** `no_processed_edits`, `no_taesd`, `feature_attack`, and the four leave-one-source-out
runs (`only_sagid`, `without_pipe`, `without_ultraedit`, `without_sagid`).

**What these numbers suggest (not final):**
- The three base seeds differ by about 0.015 (0.843 to 0.858). Differences smaller than that are not
  treated as real.
- **The richer head clearly matters:** the simple head is far worse (0.725 against 0.843).
- **Bigger hashes help:** 2,048 bits gives 0.891. At 640 bits the 8 x 8 version (0.758) is ahead of the
  16 x 16 version (0.713). Under the fixed rule, `g8_640` would be the 640-bit final model.
- **Neighbour mixing, attention and the ranking loss** are within the seed noise, so none is adopted.
- **`v2_score_weights`** (0.865) is above the best base seed (0.858). Its harmless-copy false-alarm rate
  (0.031) and IoU (0.600) also pass. So it would be adopted so far. **The official check runs after all
  19 jobs finish.** The gain of 0.007 over the best seed is small.

## 5. Comparing v2 with v3 so far
**How fair is this comparison?** It uses the **same validation photos** (891 photos, 1,854 real edits) and
the **same rule** (1% false alarms on all benign validation images) for every method. v2 and the baselines
were not retrained or changed. The v3 model here is the base model (`g16_1152`, seed 2522, 1,152 bits).

**Limits of this comparison.** v3 trained on all three sources and its best epoch was chosen on these same
photos. v2 trained on SAGI-D only and never saw PIPE or UltraEdit. So this table favours v3, and only the
locked new tests can show a fair improvement.

### 5.1 Real-edit detection on validation photos (thresholds: all benign changes)
| Method | Bits | PIPE | SAGI-D | UltraEdit | Mean | AUC |
|---|---|---|---|---|---|---|
| **v3 head** | 1,152 | 0.886 | 0.899 | 0.743 | **0.843** | 0.973 |
| v3 hash | 1,152 | 0.307 | 0.730 | 0.491 | 0.509 | 0.882 |
| v2 head | 640 | 0.197 | 0.770 | 0.536 | 0.501 | 0.876 |
| v2 hash | 640 | 0.178 | 0.793 | 0.496 | 0.489 | 0.875 |
| MADPHash-lite (reduced) | 2,048 | 0.153 | 0.590 | 0.062 | 0.268 | 0.862 |
| PhotoDNA approximation | 1,152 | 0.164 | 0.584 | 0.000 | 0.249 | 0.878 |
| DINOv2 CLS signs (untrained) | 384 | 0.195 | 0.678 | 0.620 | 0.498 | 0.865 |
| PDQ | 256 | 0.000 | 0.095 | 0.000 | 0.032 | 0.825 |
| Sharpness only | none | 0.000 | 0.017 | 0.000 | 0.006 | 0.623 |

### 5.2 By edit size, and false alarms on harmless AI copies (same setup)
| Method | Small (under 3%) | Medium (3-15%) | Large (over 15%) | Harmless-copy false alarms |
|---|---|---|---|---|
| **v3 head** | **0.673** | **0.934** | 0.980 | 0.045 |
| v3 hash | 0.093 | 0.430 | 0.879 | 0.089 |
| v2 head | 0.083 | 0.352 | 0.884 | 0.050 |
| v2 hash | 0.073 | 0.379 | 0.879 | 0.065 |
| MADPHash-lite (reduced) | 0.030 | 0.258 | 0.708 | 0.001 |
| DINOv2 CLS signs | 0.080 | 0.280 | 0.822 | 0.007 |

- Edits per size on validation: 300 small, 454 medium, 552 large. UltraEdit has no masks, so its 548 edits
  have no size.
- The threshold here is strict: it must stay under 1% false alarms even for strong blur, crops and noise,
  and the hash scores of most methods are low in this setup.

### 5.3 The same comparison on v2's kinds of benign change only
This repeats the test using only the kinds of benign change v2 was built for. It is the setup that is
kinder to v2 and the baselines.

| Method | PIPE | SAGI-D | UltraEdit | Mean | Harmless-copy false alarms |
|---|---|---|---|---|---|
| **v3 head** | 0.905 | 0.916 | 0.785 | **0.869** | 0.059 |
| v3 hash | 0.338 | 0.759 | 0.575 | 0.557 | 0.116 |
| v2 head | 0.209 | 0.815 | 0.635 | 0.553 | 0.082 |
| v2 hash | 0.210 | 0.833 | 0.591 | 0.545 | 0.094 |
| MADPHash-lite (reduced) | 0.547 | 0.934 | 0.734 | 0.738 | 0.310 |

### 5.4 What this comparison does and does not show
**Good news for v3 (so far):**
- **The head is much better.** Mean detection is 0.843, against 0.501 for v2's head. Small edits go from
  0.083 to 0.673 and medium edits from 0.352 to 0.934. Harmless-copy false alarms are about the same
  (0.045 against 0.050).
- On **PIPE** (object removal) v2 finds almost nothing (0.197), while the v3 head finds 0.886.
- **Edits under 3%:** v3's head catches 0.673. v2 caught 0.083.
- All 11 finished v3 jobs (0.713 and above) beat v2's own head (0.501) on the same validation edits. The head,
  the data and the training changed together, so no single change gets the credit.

**Honest warnings:**
- **The v3 hash alone is about level with v2's hash** (0.509 against 0.489). The big gain comes from the
  **head**, not from the hash code. The head sees only the two hashes, but the hash is larger (1,152 bits
  against 640), so this is not a same-size comparison. The 640-bit v3 jobs scored 0.713 and 0.758 (head).
- On **SAGI-D**, the one dataset all methods share, the v3 head (0.899) is better than v2 (0.770 and 0.793),
  but in the second setup **MADPHash-lite is still higher** (0.934 against 0.916), although it raises many
  more false alarms on harmless AI copies (0.310 against 0.059).
- On **UltraEdit**, v3's head (0.743) is better than v2's head (0.536), but DINOv2 CLS signs reach 0.620 and
  v3's hash only 0.491.
- **The numbers here are optimistic for v3** (see the limits above).
- No localization, harmless-versus-edit or cross-dataset conclusion can be made yet. Localization on
  the validation photos is only a first look (IoU between 0.57 and 0.65 for most v3 jobs). It is not
  comparable with v2's published IoU, because v3 counts every real edit with a known area and v2 did not.

## 6. Attack tests (validation only, 30 edits, the same for both models)
The attacker knows the model and changes the pixels by at most 2 or 8 out of 255 per colour value, in 10
steps. Four different attacks are tried and the strongest one counts. Each attack was checked to really
lower the score it targets.

| Model | Score | Edits caught before | Caught after the attack (limit 2) | Caught after (limit 8) |
|---|---|---|---|---|
| v2 | hash | 13 | 0 | 0 |
| v2 | head | 13 | 1 | 1 |
| v3 base (1,152 bits) | hash | 17 | 0 | 0 |
| v3 base (1,152 bits) | head | 28 | 0 | 0 |

- **Both models are easily fooled.** Even a change of 2 out of 255 removes nearly every detection. v3 is
  **not robust** to white-box attacks so far. This weak point of v2 has **not** been fixed yet.
- The `feature_attack` job is v3's defence. It will be adopted only if it passes the fixed test above. If
  it fails, v3 will be reported as still vulnerable.
- The attack is on validation edits that have masks (PIPE and SAGI-D), 30 edits in total, so it gives a
  rough picture only.

## 7. What is left, and the time (estimates, not measurements)
| Step | Estimate |
|---|---|
| Remaining training (7 jobs, about 40 min each) | about 5 hours |
| Robustness test of `feature_attack` (overlaps with training) | about 1.5 hours |
| Apply the rule, train combined changes at both sizes | about 1 hour |
| Final models, seeds 11 and 77 (4 jobs) | about 2.5 hours |
| Freeze and commit the design | about 0.5 hour |
| Test features and scores for v2 and the baselines (about 50,000 images) | about 4 hours |
| v3 predictions, evaluation and report tables | about 1 to 1.5 hours |
| Final attacks | about 2 hours |
| Documents, v3 PDF, all tests, checksums, backup | about 1.5 hours |

**Total: about 16 to 20 hours from now.** Closing VS Code or the chat may stop the jobs. Training can
resume, but a running attack would have to start again.

## 8. What only you can do
- Check the **DISC21 licence** with your supervisor before sharing any PDF that uses it.
- Ask one or two people to fill in the **blind label review** (192 pairs, `outputs/v3/review/review.html`).
  They must not open `answer_key.csv`. **No person has checked any labels yet.**
- Find your own 43 originals and 172 inpaintings and put them in `data/own/`.
- Add formal citations for the datasets and models.
- Get your supervisor's agreement before using any image that shows a child's face
  (`localization_examples.png` and some Phase 8 images). No photos are in this PDF.
- Turn Windows updates back on after everything finishes, if you paused them.

## 9. Why you must not quote v3 numbers yet
- Validation photos chose the epochs and the thresholds, so validation numbers are optimistic.
- v2 never saw PIPE or UltraEdit, so the comparison favours v3.
- The final tests (FragFake, HumanEdit, new SAGI-D photos) have not been touched. They will be scored
  once, after the design is frozen, and nothing will be changed because of them.
- v2's old test sets are post-hoc for v3: v2's results on them were already known.
- Nothing here claims that IS-MLPH is the best image hash or that it works on every image source or edit
  tool.

## 10. Glossary
- **Hash:** a short code that stands for an image.
- **TPR:** the share of edits that the method catches. **FPR:** the share of harmless images that it wrongly
  flags.
- **AUC:** how well the score separates edits from harmless images (1.0 is perfect, 0.5 is guessing).
- **IoU:** how well the predicted edit map overlaps the true edited area (1.0 is perfect).
- **Validation / test:** validation photos are for choosing settings. Test photos are looked at once at the
  end.
- **Seed:** the random starting point of training. Several seeds show how much results move by chance.
- **Post-hoc:** a result looked at after the method was already shaped by earlier results.
- **White-box attack:** an attacker who knows the model and uses it to change pixels slightly so that the
  edit is missed.
- **Ablation:** turning one part off to see what it was worth.
