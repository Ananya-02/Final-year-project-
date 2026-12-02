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

**[Not measured yet: the screening table and the chosen design are added from `outputs/v3/screening.csv`,
`design.json` and `rule3.json`.]**

## 7. Results
**[Not measured yet. This section is written only after the frozen models were scored on the test images.
The tables after this text are the measured values.]**

## 8. Limits
- No person has checked the labels yet. The blind review page with 192 pairs is ready on this PC
  (`outputs/v3/review/review.html`).
- The validation photos also chose the epochs and thresholds, so validation numbers are not results.
- The old tests are post-hoc for v3.
- The white-box attack uses the model's own gradients. A model that resists it can still be weak against
  other attacks.

## 9. What only the user can do
- Check the DISC21 licence with the supervisor before sharing anything that uses it.
- Ask one or two people to fill in the blind label review. They must not open `answer_key.csv`.
- Add the missing own images (43 + 172) to `data/own/`.
- Add formal citations for the datasets and models.
- Get the supervisor's agreement before any image showing a child's face is used.
