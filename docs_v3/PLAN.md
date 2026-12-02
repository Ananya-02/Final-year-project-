# IS-MLPH v3: plan and rules

Written on 2026-12-01, before any v3 training and before any v3 test image was scored. The v2 model, its
results and its logs are not changed (git tag `v2-final`, backup and checksums in `archive/v2_final/`).
All v3 code is in `is_mlph_v3/` and `scripts_v3/`. Its results go to `outputs/v3/`.

## Roles of the data (fixed before training)
- **Training:** SAGI-D train, parts of UltraEdit region-based (CC BY 4.0) and PIPE (CC BY 4.0), and edits
  made in this project from training photos.
- **Choosing the model, settings and thresholds:** SAGI-D val and held-out photos of the training sources.
  Leaving out one training source at a time estimates how well the method works on a new source.
- **New final tests:** HumanEdit (CC BY 4.0) and SAGI-D test photos that were never downloaded or scored
  before. Semi-Truths is added only if its terms allow this use. They are scored only after the design,
  settings and thresholds are written down and committed. Nothing is changed because of their results.
- **Old tests** (SAGI-D, MagicBrush, OpenSDI, TGIF2): their v2 results have been seen, and those results
  led to this work. v3 results on them are **post-hoc**. They are never used for training, tuning or
  thresholds, and they are not proof that v3 works on new data.
- Photos in any test set (old or new) are removed from training and validation, by id where there is
  one and by image content where there is not.

## Fair comparison
- v2 and v3 get the same test pairs and the same rule: at most 1% false alarms on validation images.
  v2 is also reported with thresholds from the v3 validation images, so that a better threshold is not
  counted as a better model.
- Hash size is always reported. A larger hash is not called better than a 640-bit hash without saying so.
- Several seeds, 95% intervals over source photos, and paired differences. Results that get worse are
  reported too.

## Facts that differ from the list of limitations
- The ablations and hash sizes were finished in v2 (7 ablations, 16-bit cells, 3 other sizes, and the
  median label rule). They had one seed each.
- 72 label examples were viewed by Claude. **No person has checked any of them.** A review process is
  still needed, and only a person can finish it.

## Dataset check (2026-12-01, still before any training or scoring)
- **Semi-Truths is not used.** Its page only says "cc", without a version or conditions, and it reuses
  photos from several other datasets. Its terms could not be confirmed.
- **FragFake (Apache 2.0) is added as a new final test:** Gemini-IG, GoT, Step1X-Edit and Flux edits of
  COCO photos, with the originals. None of these four edit tools is in the training data. Its MagicBrush and
  UltraEdit edits are not used, because those names are in other parts of this project. It has no masks,
  so it tests detection only. Some of its edits may have failed, so results are given for all edits and
  for the edits above the CLIP limit.
- Photos for the new tests must not be in any other set used by this project, old or new.
- Sampling uses fixed seeds and never a model score. At most one kind of new data file is kept on disk for
  each image. Benign, harmless and made-up edits are created in memory while features are extracted.
- **Disk space:** the first version already uses 29.2 GB and must not be deleted, so more data will pass the
  original target of about 30 GB. New downloads are capped at 8 GB and v3 features at 12 GB. D: had 449 GB
  free. The final size is reported.
- **Checked by eye before any scoring** (10 pairs per new test set): the pairs and masks fit together. All 10
  HumanEdit edits had the DALL-E watermark in the bottom-right corner, and their originals did not. This is a
  shortcut, so that corner of every edit is replaced by the same corner of its reference, for every method.
- HumanEdit files are sorted by edit type, so its sample comes from 12 evenly spaced files.
- SAGI-D test photos are stored at canonical size (lossless) with their original sizes. `size_match` is
  therefore made from the canonical photo, which differs slightly from v2. It is the same for every method.
- **OpenSDI's other generators are not used.** The key check stopped at the 8th of 52 files because of a
  different key format, so it is not known which original belongs to each edit.
- **UltraEdit masks are not used.** In the 10 pairs viewed, some masks did not match the change (for example,
  only the glasses changed but the mask covered the whole person). In some pairs, more changed outside the
  mask than inside it. UltraEdit is used for detection only.
- **PIPE masks are used.** In the 10 pairs viewed, they matched the removed object, with little change
  outside. Some masks have another shape than the image, but their relative positions fit.

## Training images (fixed before training)
- **Image versions** (`is_mlph_v3/augment.py`, `recipes.py`): more kinds of ordinary changes than in v2 (JPEG,
  WebP, resizing to 25%, crops from any side, blur up to radius 2.2, noise, colour and combinations). Edits
  also get processed copies, so image quality alone does not show whether an image was edited.
- **Made-up edits:** real object shapes are pasted, copied inside one photo, or filled with OpenCV. They
  cover 0.3% to 12% of the image, and about 60% of them are under 3%. Edits with a change too small to see
  are refused. Half of them get an AI round trip inside the mask, so AI traces alone do not mean "edit".
- **Harmless AI copies:** SD VAE (as in v2) and TAESD (MIT, revision 614f7681) in training. The SDXL VAE (MIT,
  revision 6f5909a7) is **kept out of training and tuning**, as a harmless change that the model has not seen.
- **Ambiguous edits** (below the CLIP limit) are not called harmless or semantic in training.

## Data problems found by comparing images (2026-12-01, before any v3 training)
- **Training photos close to a test photo:** `clean_items.py` compared all 5,654 training and validation
  photos with all 3,825 test photos (old and new), and training with validation. It removed 37 photos and
  465 images (80,428 -> 79,963), including made-up edits that used a removed photo. The limits are wide on
  purpose. Of the 12 test matches viewed, several are the same scene and a few are only similar photos.
- **One photo leaked in v2:** the SAGI-D training photo `r281b1860t_Q91` is identical to the SAGI-D test photo
  `r555d6be1t_Q83` (PDQ 0, CLS cosine 1.000). RAISE gives them different ids, so the id check missed it. Without
  that photo (4 of the 525 edits), v2's saved scores give: hash TPR 0.8571 -> 0.8580, FPR 0.0079 -> 0.0079,
  AUC 0.9714 -> 0.9715; head TPR 0.8476 -> 0.8484; MADPHash-lite TPR 0.9448 -> 0.9463. The effect is very
  small and did not raise v2's score. v2's results are not changed. v3 leaves this photo out of training, and
  it is left out of every v2 and v3 comparison.
- **HumanEdit ids:** 54 of its 900 photos have COCO ids, not Unsplash ids. The ids are corrected. One of these
  photos is also in SAGI-D train, so it leaves the new test.
- **Are the new tests really new?** `clean_tests.py` also compares the new test photos with every v2 photo and
  with each other. A match by id or image leaves the new test. A match with a v2 training or validation
  photo also leaves it, because it would give v2 an unfair advantage. The downloaded files stay as they are.
- **Result of that check:** 8 photos left the new tests. 3 HumanEdit photos were second copies, saved as
  `(1)` and `(2)`. 3 photos match v2 training or validation photos, and 2 match old test photos. Left: FragFake
  250 photos (1,000 edits), HumanEdit 895 photos and edits, SAGI-D 447 photos (500 edits). The new and
  old tests share no photo ids.
- **Final evaluation rules:** `is_mlph_v3/compare.py` fits thresholds and the map cut-off on validation images
  only. `score_others.py` refuses test images until `docs_v3/FROZEN.md` exists, and the final evaluation will
  also check that it is committed and unchanged. Paired intervals resample whole photos. They are not corrected
  for the number of comparisons and do not cover differences between training runs, so each seed is shown too.
- **Feature limit:** the estimate for all stored features is now about 13 GB, so the limit of 12 GB
  becomes 14 GB. D: had 449 GB free.


## How the final design is chosen (2026-12-02, after feature extraction and before the first training run)
Only validation numbers are used, at each run's best epoch. The main number is `head_selection`: the mean
over the datasets of the TPR on real edits. Its threshold allows at most 1% false alarms on all benign
validation images, including the strong changes (blur 2, resize 25%, crops, noise, JPEG 40).
1. **Noise:** `g16_1152` is trained with all three seeds (2522, 11, 77). This gives the range of the base
   model. The other runs use seed 2522, so a smaller difference than this range is not treated as real.
2. **A change is adopted only if** its `head_selection` is above the **highest** of the three base seeds, its
   false-alarm rate on harmless copies is not above the **highest** base seed, and its IoU is not below the
   **lowest** base seed. Every other change is only reported.
3. **`feature_attack` has another rule,** because it is there for robustness. It is adopted only if the pixel
   attack on validation edits succeeds clearly less often than on the base model (same edits, 95% paired
   interval below 0), and all three numbers stay within or better than the base range.
4. **Two final models, whose sizes are always reported:** the better of `g8_640` and `g16_640` by
   `head_selection` (for v2, also 640 bits), and `g16_2048` (for MADPHash-lite, also 2,048 bits).
5. If changes are adopted, they are put together and trained at both sizes with seed 2522. At each size, the
   combination is kept only if its `head_selection` is higher than that of the same size without changes.
6. Both final models are trained with all three seeds, and every seed is reported. No seed is picked.
7. The main score of a final model (hash or head) is the one with the higher mean validation selection over
   its seeds. Both are reported.
8. The `unseen_source` runs show how well the method works on a source it has not seen. They do not choose
   the design. Each one is compared with `g16_1152` on the validation photos of the source left out. These
   photos also help to choose the epoch and threshold, so this is not a test on completely unseen data.

**Corrections and limits (also 2026-12-02, before training):**
- FragFake results are given **for all edits only**. The CLIP limit (tau) comes from mask crops, and FragFake
  has no masks, so the limit cannot be used there. This replaces the earlier sentence about it.
- The validation images do not include v2's `size_match` variant, but both tests do. Thresholds are fitted
  the same way for every method, and the false-alarm rate on `size_match` is reported separately.
- White-box attacks: in a 2-edit trial on an almost untrained model, the head attack hardly changed v3's
  score. Before any robustness result is used, stronger attacks are added (smooth codes instead of the sign
  step, and hash and head together). An edit counts as missed if **any** attack works, and every attack must be
  shown to lower its own target. Weak gradients must not look like robustness.
- Timing with nothing else running: 0.92 s per step with 15 threads for `g16_1152`. Three runs at once were
  only about 12% faster, so runs are trained one at a time. No run of the fixed list is left out.


## Attack test settings (2026-12-02, fixed before the `feature_attack` run was trained)
- **What the small trials showed (validation, seed 2522, no results to report):** on 3 edits at 8/255, all four
  attacks lowered their target on the trained v3 model for every edit, and every detection was evaded. The earlier
  problem with the head attack came from an almost untrained model. On the 5 edits of 14 that v2 caught, every
  attack lowered its target, already at 2/255. v2 and v3 both look weak against this attack. The scores before
  the attack are the same as in normal scoring.
- **Validation settings:** 30 random edits with masks (one per photo, seed 2522), limits 2/255 and 8/255, 10 steps,
  four attacks, and the lowest score of any attack. An edit that both scores of a model already miss is not
  attacked and stays missed. Both the success rate and the share of all edits still caught are reported.
- **Exact test for rule 3:** head score at 2/255, the smaller limit. Both models are attacked on the same 30 edits.
  Only edits that both models catch before the attack count. The difference (`feature_attack` minus the base model,
  both seed 2522) must have a 95% paired interval over photos that is below 0. Fewer than 10 such edits is not
  enough evidence, so then it is not adopted. The result at 8/255 is also reported.
- **Final attacks:** the same settings on 30 edits with masks from the new tests, for v2 and for seed 2522 of both
  final models. FragFake has no masks and is not attacked. If time allows more edits or seeds, that is decided
  before the first final attack is run.

## Design chosen by the fixed rule (2026-12-02, 15:25, validation only, before any test image was scored)
- All 19 runs ended with exit 0 (`logs/v3/experiments.log`). `scripts_v3/screen.py` wrote `outputs/v3/screening.csv`
  and `design.json`. Base range (`g16_1152`, seeds 2522, 11, 77): head_selection 0.843 to 0.858, harmless-copy
  false alarms at most 0.045, IoU at least 0.582.
- **Adopted by rule 2:** only `v2_score_weights` (0.865, harmless 0.031, IoU 0.600). `no_taesd` had 0.866 but
  harmless-copy false alarms of 0.203, so it fails. Every other change is below the best base seed.
- **Rule 3, `feature_attack`: not adopted.** Its three numbers are within the base range (0.845, 0.027, 0.617),
  but the fixed attack test did not show a clear gain: head score at 2/255, 27 edits caught by both models,
  attack success 1.000 (base) against 0.963, difference -0.037 with 95% interval [-0.111, 0.000], which includes 0.
  At 8/255 both are 1.000. (`outputs/v3/whitebox/rule3.json`.) v3 is therefore **not** claimed to resist this attack.
- **Rule 4:** `g8_640` (0.758) is better than `g16_640` (0.713), so the two final sizes are `g8_640` and `g16_2048`.
- **Rule 5:** `configs_v3/combined.yaml` lists `g8_640+v2_score_weights` and `g16_2048+v2_score_weights`, trained with
  `scripts_v3/train_combined.py` and seed 2522. Each is kept only if its head_selection beats its size without changes
  (0.758 and 0.891).
- **Unseen sources (rule 8, diagnostics only):** on the validation photos of the source that was left out,
  head TPR falls from 0.841-0.886 (base seeds) to 0.531 without PIPE, from 0.743-0.807 to 0.524 without UltraEdit,
  and from 0.899-0.920 to 0.775 without SAGI-D. Trained on SAGI-D only: PIPE 0.478, UltraEdit 0.553. This suggests that
  generalisation to a source that is not in training is still much weaker. These photos also chose the epoch and
  threshold, so they are not a fully unseen test.
- **Rule 5 result (16:24):** `g16_2048+v2_score_weights` 0.904 against `g16_2048` 0.891, and `g8_640+v2_score_weights`
  0.767 against `g8_640` 0.758, so both combinations are kept. **Final models: `g8_640+v2_score_weights` (640 bits) and
  `g16_2048+v2_score_weights` (2,048 bits)**, each trained with seeds 2522, 11 and 77. Reported regression: their
  validation TPR on edits under 3% is lower (0.457 against 0.523, and 0.757 against 0.773). The rule is not changed.
