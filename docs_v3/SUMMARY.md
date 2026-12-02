# IS-MLPH v3: an improved version, measured against v2

This summary covers the second version of the project (v3). The first version (v2), its results and its
PDF (`IS-MLPH_Project_Summary.pdf`) are unchanged. v2 is kept as the baseline, under the git tag `v2-final`
with 599 checksums. Every result number in this PDF comes from a file written by a script. The result
tables after this text were made by `scripts_v3/report.py` from the measured CSV files.

## 1. Why v3 was made
v2 showed six weak points:
- It works much worse on datasets other than SAGI-D.
- It misses small edits.
- Its edit maps are weak outside SAGI-D.
- Its three-class head mixes up harmless AI copies and ordinary changes.
- White-box attacks defeat it.
- Our reduced MADPHash-lite beats it on several detection numbers.

The goal of v3 is better detection, robustness and generalisation to datasets that were not used to build
it. Every claim below is measured against v2 under the same rules. v3 is not claimed to be the best image
hash, and it is not claimed to work on every kind of image or edit.

## 2. What was found in v2's code
On v2's SAGI-D validation photos, the trained v2 hash found fewer edits than the raw DINOv2 features it is
made from: 0.831 against 0.888 at a 1% false-alarm rate. The threshold was fitted on the same photos, so these
numbers compare settings and are not results. They come from `docs_v3/DIAGNOSIS.md`. The likely causes in the
code are:
- **The grid:** v2 has 8x8 cells with 8 bits each, so a small edit fills only a small part of one cell.
- **The score:** half of v2's hash score comes from the global hash, which hides small local edits.
- **The head:** it sees only one distance per cell.
- **The training data:** v2 trains only on SAGI-D at 224 pixels, with few kinds of ordinary change. It has
  one kind of harmless AI copy (the SD VAE) and never sees attacked images.
- **The input size:** 448-pixel inputs found more edits (0.932 against 0.888 at 224 pixels) but raised false
  alarms on blur and crops. v3 therefore trains with those changes. No trained 224 against 448 comparison was
  run, so this is not a controlled test of input size.

## 3. Data and its roles
| Role | Data | Notes |
|---|---|---|
| Training and validation | SAGI-D, PIPE (CC BY 4.0), UltraEdit (CC BY 4.0) | UltraEdit is used for detection only, because its masks did not match the edits in several checked pairs |
| New final tests | FragFake (Apache 2.0), HumanEdit (CC BY 4.0), SAGI-D test photos never used before | Scored only after the design was frozen and committed |
| Old tests (post-hoc) | v2's SAGI-D, MagicBrush, OpenSDI and TGIF2 tests | v2's results on them were already known, so v3 results there are post-hoc |

- **Size:** training and validation have 79,963 listed images, with 79,958 stored. Five made-up edits could
  not be made visible. Training uses 51,334 pairs from 4,726 photos. Validation uses 21,995 pairs from
  891 photos.
- **Split:** every version of one photo stays in one split. 37 training or validation photos that looked
  like a test photo were removed. That check compared image content as well as ids.
- **New tests:** FragFake has 250 photos and 1,000 edits from Gemini-IG, GoT, Step1X-Edit and Flux. None of
  these tools is in v3's training data. Flux edits are also in the old tests. HumanEdit has 895 photos with
  one edit each (DALL-E 2), and the SAGI-D test photos never used before give 447 photos with 500 edits.
- **Unseen harmless copy:** up to 200 photos in each new test also get a round trip through the SDXL VAE,
  which is not in training.
- **One leaked v2 photo:** the SAGI-D training photo `r281b1860t_Q91` is identical to the test photo
  `r555d6be1t_Q83`. Leaving out its 4 edits changes v2's hash TPR from 0.8571 to 0.8580. This is reported,
  and the photo is left out of every v2 and v3 comparison.
- **Not used:** Semi-Truths, whose terms could not be confirmed, and the other OpenSDI generators, whose
  pairs could not be matched to their originals. The DISC21 licence is still not verified. The user's own
  images are missing.

## 4. What changed in the method
Each change has a switch, so it can be tested on its own.
- **Input:** DINOv2-small at 448 pixels instead of 224. The 32x32 patch grid is pooled to 16x16 and stored
  as int8.
- **Hash:** 16x16 cells instead of 8x8. The global hash also uses the mean of all patches. Each cell can use
  its neighbours (a small convolution, the default), the whole image (attention) or neither.
- **Hash score:** the top 2% of cells and a global weight of 0.2, instead of v2's top 10% and 0.5.
- **Head:** it still sees only the two hashes, but now sees which bits differ in each cell, not only how many.
- **Training images:** more kinds of ordinary change (JPEG, WebP, resizing to 25%, crops from any side, blur
  up to radius 2.2, noise, colour and combinations). Edits also get processed copies, so image quality alone
  does not show an edit. Made-up small edits (0.3% to 12% of the image) are pasted objects, copies inside one
  photo and OpenCV fills. Half of them get an AI round trip inside the mask. Harmless AI copies come from the
  SD VAE and TAESD.
- **Losses:** class-balanced cross-entropy, a ranking loss against the hardest non-edits of each photo,
  focal and Dice losses for the edit map, and distance terms within and between photos. An optional
  worst-case change of the features (`feature_attack`) is a stand-in for adversarial training.
- **Labels:** edits below the CLIP limit are ambiguous. They are not used as harmless or semantic in
  training, and the tests report them separately.

## 5. Rules for a fair comparison
- **Thresholds:** every method gets thresholds with at most 1% false alarms on validation images. No
  threshold is fitted on test images. There are three setups:
  - all benign validation images, including the strong changes (the main one)
  - only the kinds of benign image that v2 used
  - v2 and the baselines at their original v2 thresholds
- **Same images:** every method is scored on exactly the same test images. The evaluation stops if any method
  is missing an image.
- **Statistics:** 95% intervals resample whole photos. The paired differences are not corrected for the
  number of comparisons. Each seed is shown on its own.
- **Lock:** test images can be scored only after `docs_v3/FROZEN.md` is committed and the code is unchanged.
  The scripts check this themselves.
- **Hash size:** it is always stated. One final model has 640 bits like v2, and the other has 2,048 bits like
  MADPHash-lite.
- **Baselines:** MADPHash-lite is our own reduced version, not the official method. The PhotoDNA baseline is
  an approximation. NeuralHash is not available, because no legitimate model files were provided.

## 6. How the design was chosen
The rule was committed before the first training run. It is in `docs_v3/PLAN.md`.
- Every run is compared on validation data only, at its best epoch.
- The base model (`g16_1152`) was trained with three seeds to measure the noise between runs.
- A change is adopted only if it beats the best base seed on validation detection, without more false alarms
  on harmless copies and without a lower IoU.
- `feature_attack` must also make the pixel attack succeed clearly less often.

**Validation numbers of the screening** (best epoch, seed 2522 unless stated; they chose settings and are not results):

| Run | Bits | Detection (head) | Harmless-copy false alarms | IoU | Decision |
|---|---|---|---|---|---|
| g16_1152, seeds 2522 / 11 / 77 | 1,152 | 0.843 / 0.854 / 0.858 | 0.045 / 0.043 / 0.028 | 0.582 / 0.592 / 0.615 | base range |
| v2_score_weights | 1,152 | 0.865 | 0.031 | 0.600 | **adopted** |
| no_taesd | 1,152 | 0.866 | 0.203 | 0.590 | fails (harmless copies) |
| feature_attack | 1,152 | 0.845 | 0.027 | 0.617 | within range, but fails the attack test |
| no_mixer / attention / no_rank | 1,152 | 0.840 / 0.833 / 0.835 | 0.029 / 0.028 / 0.036 | 0.603 / 0.581 / 0.608 | not better |
| simple_head | 1,152 | 0.725 | 0.024 | 0.566 | worse: the richer head matters |
| no_made_up / no_processed_edits | 1,152 | 0.837 / 0.834 | 0.025 / 0.056 | 0.599 / 0.569 | not better |
| g8_640 / g16_640 | 640 | 0.758 / 0.713 | 0.036 / 0.062 | 0.574 / 0.467 | g8_640 chosen for 640 bits |
| g16_2048 | 2,048 | 0.891 | 0.038 | 0.648 | 2,048-bit size |

- **Attack test of `feature_attack`** (head score, 2/255, 27 validation edits caught by both models): attack success
  1.000 for the base model and 0.963 for `feature_attack`. The difference is -0.037, with a 95% interval of
  [-0.111, 0.000], which includes 0, so it was **not adopted**.
- **Combinations:** `g8_640+v2_score_weights` (0.767 against 0.758) and `g16_2048+v2_score_weights` (0.904 against
  0.891) both beat their size without changes, so they are the two final models. Their validation TPR on edits
  under 3% is lower than without the change (0.457 against 0.523, and 0.757 against 0.773).
- **Leaving one training source out** (diagnostic, rule 8): detection on the source that was left out falls from
  0.841-0.886 to 0.531 (PIPE), from 0.743-0.807 to 0.524 (UltraEdit) and from 0.899-0.920 to 0.775 (SAGI-D).
- The design, thresholds and model checksums were frozen and committed on 2 December at 18:30 (`a21f8ce`, tag
  `v3-frozen`), before any test image was scored.

## 7. Results on the new tests (never used to build or tune anything)
FragFake (1,000 edits from four editors that are not in training), HumanEdit (895 DALL-E 2 edits) and 500 edits
on SAGI-D photos never used before. 25,283 images from 1,592 photos. Every method was scored on the same images.
The v3 numbers are the mean of three seeds. Intervals are 95% over photos. The full tables are in the
"new tests" part of this PDF.

**Main setup** (thresholds: at most 1% false alarms on all benign validation images, including strong changes):

| Method | Bits | FragFake | HumanEdit | SAGI-D new | All | False alarms, benign | False alarms, harmless AI copies | AUC (all) |
|---|---|---|---|---|---|---|---|---|
| v3 large, head | 2,048 | 0.895 | 0.918 | 0.863 | **0.897** [0.885, 0.907] | 0.012 | 0.060 | 0.981 |
| v3 small, head | 640 | 0.712 | 0.706 | 0.753 | **0.718** [0.700, 0.736] | 0.012 | 0.048 | 0.916 |
| v3 large, hash only | 2,048 | 0.472 | 0.270 | 0.560 | 0.415 | 0.011 | 0.070 | 0.810 |
| v3 small, hash only | 640 | 0.453 | 0.260 | 0.558 | 0.403 | 0.010 | 0.084 | 0.811 |
| v2 hash | 640 | 0.473 | 0.227 | 0.594 | 0.406 [0.383, 0.429] | 0.010 | 0.081 | 0.830 |
| v2 head | 640 | 0.462 | 0.225 | 0.590 | 0.400 | 0.010 | 0.068 | 0.832 |
| MADPHash-lite (reduced) | 2,048 | 0.340 | 0.158 | 0.492 | 0.304 | 0.014 | 0.001 | 0.867 |
| PhotoDNA approximation | 1,152 | 0.336 | 0.273 | 0.476 | 0.342 | 0.012 | 0.000 | 0.887 |
| DINOv2 CLS signs | 384 | 0.473 | 0.288 | 0.532 | 0.416 | 0.010 | 0.014 | 0.813 |
| Sharpness only | none | 0.000 | 0.006 | 0.010 | 0.004 | 0.013 | 0.000 | 0.667 |

**What improved, with paired 95% intervals over photos (all sets, main setup):**
- **Detection:** the v3 large head finds 0.491 [0.469, 0.514] more edits than the v2 hash, and the v3 small head,
  with the same 640 bits as v2, finds 0.312 [0.292, 0.333] more. Both are clearly better on each of the three
  sets. The large head's AUC is clearly higher than v2's, MADPHash-lite's and the PhotoDNA approximation's on
  every set. The small head's is too, except against the PhotoDNA approximation on one set (no clear difference).
- **Different editors:** v3 large head TPR is 0.879 (Flux), 0.939 (Gemini-IG), 0.813 (GoT) and 0.949 (Step1X-Edit),
  against 0.492, 0.528, 0.308 and 0.564 for the v2 hash.
- **Small edits (under 3%, 229 edits):** 0.608 (v3 large head) and 0.314 (v3 small head), against 0.057 (v2 hash).
  Medium edits: 0.928 and 0.718 against 0.231.
- **Localization** (same rule for every method, 1,395 edits with masks): mean IoU on the 8x8 grid 0.599 (v3 large)
  and 0.483 (v3 small) against 0.129 (v2), clearly better on both sets. On edits under 3% it is 0.321 and 0.249
  against 0.001.
- **Three classes** (benign, harmless AI copy, edit; v2's kinds of benign image): macro-F1 0.899 (v3 large) and
  0.795 (v3 small) against 0.548 (v2). Benign changes called harmless: 0.027 and 0.101 against 0.288.
- **Unseen harmless copy (SDXL VAE, not in training):** the v3 large head flags 0.014 of full SDXL copies and
  0.023 of partly regenerated ones, against 0.015 and 0.000 for the v2 hash.
- **Seeds:** the three seeds of the v3 large head range from 0.893 to 0.905 (all sets). The gain is not one
  lucky seed.
- **Shortcut check:** sharpness alone finds 0.004 of the edits at these thresholds, so v3's gain is not that cue.

**What did not improve or got worse:**
- **The hash code alone is not better than v2's.** The v3 hash finds 0.415 (2,048 bits) and 0.403 (640 bits)
  against 0.406 for v2. The whole gain comes from the trained head, which still sees only the two hashes.
- **False alarms on benign changes are slightly higher:** 0.012 against 0.010 for v2. The difference is 0.002
  (interval 0.000 to 0.004), "worse" for the small head and "unclear" for the large head. Crops are a weak point:
  crop 25 gives 0.025 (v3 large) against 0.008 (v2), and crop 50 gives 0.044 (v3 small) against 0.023 (v2).
- **Harmless AI copies:** v3 flags fewer than v2 (0.060 against 0.081 for the v2 hash, clearly better), but clearly
  more than MADPHash-lite, the PhotoDNA approximation and the classical hashes, which flag almost none. Copies that are
  regenerated only in one region with TAESD are flagged 0.135 of the time by the v3 large head.
- **In the setup that is kinder to the baselines** (only v2's kinds of benign change), MADPHash-lite finds 0.745 of
  the edits, the same as the v3 small head (0.743; difference -0.002, interval [-0.020, 0.016]). Its AUC is clearly
  higher than the v3 small head's (difference -0.032 [-0.040, -0.024]), but it flags 0.333 of the harmless copies
  against 0.064. The v3 large head stays clearly better than MADPHash-lite there too (0.905 against 0.745).
- The benign-change false-alarm rate of v3 on the test is 0.012, slightly above the 1% target that was set on
  validation.

## 8. Results on v2's old tests (POST-HOC)
v2's results on these photos were known before v3 was designed, and they shaped v3. So these numbers are not proof
that v3 works on new data. They are reported because they are the numbers the first version was judged on.
21,373 images from 1,692 photos; the leaked SAGI-D photo is left out.

**Check that the comparison is fair:** with v2's own thresholds, re-scoring v2 here gives its published TPR again:
0.465 (MagicBrush turn 1), 0.324 (later turns), 0.535 (OpenSDI), 0.339 (TGIF2) and 0.858 on SAGI-D (0.857 published,
0.858 without the leaked photo).

**TPR of labelled edits** (main setup; the false-alarm rate on benign changes is between 0.000 and 0.009 for these rows):

| Method | Bits | SAGI-D | MagicBrush turn 1 | MagicBrush later | OpenSDI | TGIF2 | All |
|---|---|---|---|---|---|---|---|
| v3 large, head | 2,048 | 0.961 | 0.935 | 0.949 | 0.945 | 0.842 | **0.908** |
| v3 small, head | 640 | 0.896 | 0.737 | 0.799 | 0.733 | 0.651 | **0.745** |
| v3 large, hash only | 2,048 | 0.807 | 0.385 | 0.287 | 0.485 | 0.198 | 0.395 |
| v2 hash | 640 | 0.820 | 0.415 | 0.272 | 0.495 | 0.292 | 0.437 |
| MADPHash-lite (reduced) | 2,048 | 0.614 | 0.246 | 0.157 | 0.267 | 0.082 | 0.246 |

- **All real edits** (the ambiguous edits count as edits, the harder view): v3 large head 0.791 and v3 small head
  0.569, against 0.287 for the v2 hash. TGIF2 is the hardest: 0.690 against 0.155.
- **With every method at its own v2 threshold** (v3 at its threshold for v2's kinds of benign change): v3 large head
  0.917, v3 small head 0.768, v2 hash 0.483, MADPHash-lite 0.684 (labelled edits, all sets). MADPHash-lite is higher
  than the v3 small head on SAGI-D (0.946 against 0.904) in this setup.
- **Localization** (same rule for all, 8x8 grid): mean IoU 0.609 (v3 large) and 0.499 (v3 small) against 0.170
  (v2). Outside SAGI-D v2 stays between 0.095 and 0.177, while v3 large reaches 0.513 to 0.652.
- **Three classes:** macro-F1 0.858 (v3 large) and 0.721 (v3 small) against 0.499 (v2).
- **Harmless AI copies** (SAGI-D, SD VAE copies): 0.016 (v3 large head) against 0.014 (v2 hash). No improvement here.
- **The hash code alone** is again not better than v2's (0.395 and 0.403 against 0.437 in the main setup).

## 9. White-box attack
**Final white-box attack on the new tests** (fixed before the freeze: 30 HumanEdit and SAGI-D edits with masks, one per
photo, 10 steps, four attacks, the strongest one counts; seed 2522 of each v3 model). Edits caught before and after:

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


## 10. Answer to v2's six weak points (new tests unless stated)
| v2 weak point | Result for v3 |
|---|---|
| 1. Worse on other datasets | **Improved.** On three new test sets the 2,048-bit head finds 0.863 to 0.918 of the edits and the 640-bit head 0.706 to 0.753, against 0.227 to 0.594 for v2, at a similar benign false-alarm rate. But on a training source left out of training (validation), detection still drops a lot. |
| 2. Small edits missed | **Improved, not solved.** Edits under 3%: 0.608 and 0.314 against 0.057. |
| 3. Weak localization outside SAGI-D | **Improved.** IoU 0.599 and 0.483 against 0.129 (same rule for all). |
| 4. Harmless copies confused with normal changes | **Improved.** Macro-F1 0.899 and 0.795 against 0.548; benign changes called harmless 0.027 and 0.101 against 0.288. Harmless copies are still flagged as edits more often than by MADPHash-lite and classical hashes. |
| 5. White-box attacks succeed | **Not fixed.** The defence failed its test, and the final attack removes almost every detection. |
| 6. MADPHash-lite better on several numbers | **Mostly reversed in the main setup;** with only v2's kinds of benign change it ties the 640-bit head on TPR and has a higher AUC, but flags 0.333 of harmless copies against 0.064. |

Not every claim is allowed: the gain comes from the trained head, not from a better hash code; the 2,048-bit model is
larger than v2; and these are three test sets and the editing tools in them, not every image source or editor.

## 11. Limits
- No person has checked the labels yet. The blind review page with 192 pairs is ready on this PC
  (`outputs/v3/review/review.html`).
- The validation photos also chose the epochs and thresholds, so validation numbers are not results.
- The old tests are post-hoc for v3.
- The final attack used 30 edits; it shows weakness clearly, but its rates are rough.
- The white-box attack uses the model's own gradients. A model that resisted it could still be weak against
  other attacks.
- FragFake has no masks, so its edit sizes are unknown and it has no localization result.
- v3's benign false-alarm rate on the test (0.012) is slightly above the 1% target set on validation.

## 12. What only the user can do
- Check the DISC21 licence with the supervisor before sharing anything that uses it.
- Ask one or two people to fill in the blind label review. They must not open `answer_key.csv`.
- Add the missing own images (43 + 172) to `data/own/`.
- Add formal citations for the datasets and models.
- Get the supervisor's agreement before any image showing a child's face is used.
