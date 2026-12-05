# Decisions and deviations

## Machine (measured 2026-11-30)
- The spec describes an AMD Ryzen laptop with 32 GB RAM. This PC has an **Intel i7-13700
  (16 cores, 24 threads), 15.7 GB RAM (about 6 GB free when checked), Intel UHD 770, no CUDA**.
- Free disk at the start: C: 393 GB, D: 476.1 GB. The project still targets under about 30 GB.
- Consequence: feature caches are read in small parts instead of being loaded into RAM whole.
- Device Guard reported user-mode code integrity status 0 (not enforced for normal programs).
  No package was blocked. No security setting was changed.
- Python and Git were missing. Python 3.12.10 and Git 2.56.1 were installed with winget,
  `--scope user`. Git's installer said it would ask for administrator rights, but Git is in
  the user folder.
- Installed and import-checked: torch 2.15.0+cpu, transformers 5.24.1, cv2 5.1.0, pdqhash.

## Process
- The spec asks for review stops after Phase 0 and after the Phase 2 smoke test. The user also wrote
  "DO NOT ASK ME ANYTHING", so the work continues through these points. Results are still recorded.
- Grouping the 95,839-row SAGI-D index with PowerShell `Group-Object` gave no result before the user
  interrupted it. The pandas version took 0.21 s. Heavy data work is done in Python.

## Datasets (availability checks, 2026-11-30)
- **Own set (43 originals, 172 inpaintings): not found.** A filename search covered Downloads, Desktop,
  Documents, Pictures and D:. The mid-sem numbers are not reused as measured results. If the images are
  placed in `data/own/`, the reproduction can be run on them.
- **SAGI-D:** Kaggle `giakop/sagi-d`, version 8, CC BY 4.0, 194.8 GB in full. Hand-built image URLs
  returned 404. The official `kagglehub` client downloads single files without a login.
  The index has 95,839 edits of 77,885 sources, and no source is in more than one split.
  70,360 sources have one edit and 7,525 have 2 to 4, so hardest-of-N is limited to N of 4 or less
  here. Multi-edit sources are over-sampled (`multi_variant_share`), so the subset does not have the
  natural SAGI-D distribution.
- **SAGI-D smoke test (20 edits):** 60 files, 0 failures, 79.9 MB, 62.3 s. The estimate for 5,000 edits
  was 17.2 GB and 3.72 h, so the caps were cut to 2,900 train / 500 val / 700 test. A 15 GB limit is
  enforced in code (files in flight can exceed it slightly). Files from the first smoke test that are
  not in the new `selection.csv` stay on disk but are not used.
- **TGIF/TGIF2:** CC BY-SA 4.0. WebDAV returned 401 and was not pursued. The public share links return
  ZIP streams without a listed size, at about 1.9 MB/s. The `tgif-images` ZIP starts with
  `orig_training.tar.gz` and the `tgif-flux` ZIP with `flux1filldev-fr_testing.tar.gz`. Only early
  archives are practical to reach, and the parts used must be listed in `data/DATASETS.md`.
- **SAGI-D full copy:** the user started a full download in their Downloads folder, then chose to
  cancel it and rely on this project's capped download. Nothing in Downloads is used or changed.
- **OpenSDI test, FLUX split:** CC BY-SA 4.0. 5,000 partial-fake and 5,000 partial-real ids, of which
  427 are in both. `check_opensdi_pairs.py` compared each pair outside the edit mask at 64x64
  (mean absolute difference, 0-255). 423 pairs could be scored: same-id median 0.48, maximum 13.00;
  shuffled control median 75.61, minimum 38.41. The ranges do not overlap, so the 423 pairs are
  treated as the same photo. 4 pairs were excluded because the mask leaves 5% or less of the image to
  compare. All 423 are FLUX edits, so this set cannot compare generators, and it is far below the
  planned 3,000 images.
- **MagicBrush:** CC BY 4.0. Its card says benchmark data must not be used for training, so the test
  split is used for testing only. Downloaded: 1,053 test rows, 3.07 GB. Its edits can start from an
  earlier edit (turn 2 and later), so rows are grouped by `img_id`.
- **DISC21: licence NOT verified.** Official direct links are on the dataset page that the authors'
  GitHub repository points to. They work without a login and support partial downloads
  (`references_0.zip`: 8,793,906,998 bytes). The licence link on that page returns 404. Meta's page
  says that the YFCC100M source images were filtered to "the broadest licenses", without naming one.
  Other images come from Casual Conversations, which may have its own terms. The GitHub repository is
  CC BY-NC 4.0, and nothing found says whether that covers the images.
  Decision: the spec names DISC21 and Meta offers it to researchers, so about 3,000 reference images are
  used **on this PC only, as test distractors**. They are never used for training or tuning, and they
  are kept out of git, figures and the report. **The user and their supervisor must check the licence before
  submission or publication.** If it cannot be confirmed, delete `data/disc21`, its cached features and
  the DISC21 results. The two Hugging Face copies (`kampau/disc21-*`) listed no images and had no licence
  tag, so they are not used.

## Risk: image size as a shortcut (open, must be fixed before training)
In the smoke test every mask had the size of its edit, but only 5 of 20 triplets had one common size.
Several originals were much larger than their edits. A model could learn "smaller means edited".
Planned:
1. Put references, benign variants and edits through the same resize steps.
2. Give benign variants the same range of size changes that the edits have.
3. Report a control that predicts the label from image size alone.
4. Check alignment where the shapes differ slightly (for example 427x640 and 424x640) before using
   those masks for localization.

Status: step 1 is in `is_mlph/data/images.py` (`canonical()`, long side at most 512, never enlarged).
Step 2: each reference has a 7th benign variant, `size_match`, resized to the size of one of its edits
before `canonical()`. The spec asks for six, and this one is extra. If that edit has the size of the
reference, a repeatable scale from 0.4 to 0.9 is used. Only the first edit of each reference is matched,
so other edit sizes are not covered. The earlier variants are unchanged (tested), so the cached features
stay valid. Step 3: the control has run on partial data (see `RESULTS.md`) and must be repeated on the
final manifest. **The risk is reduced, not removed.** Rules that follow from it:
- Train with all 7 benign variants, and report detection against `size_match` separately.
- Report the sharpness-only score as a baseline on the same test pairs. If IS-MLPH does not clearly beat
  it, do not claim that it detects the edit itself.

For step 4, no pair in the partial manifest differs in shape by more than 2%
(largest log aspect difference 0.015). Equal shape does not prove the content lines up, so step 4 is
still open too. Share of edits with the same size as their reference: SAGI-D 0.276 (first 225 edits),
MagicBrush turn 1 0.004, MagicBrush later turns 1.000, OpenSDI 1.000.

## Labels: the median rule is not used for the main labels
The spec's default is semantic_edit if semantic_delta >= the median SAGI-D delta, else harmless_regen.
All 20 SAGI-D **training** edits of the CLIP smoke test were viewed (`outputs/checks/
semantic_delta_smoke.jpg`, raw median 0.1865). The highest deltas were clear changes, but so were many
low ones: a car was removed (0.042, the lowest), a skier was replaced (0.080), food became a strawberry
(0.182), and a dog became a cat (0.189, just above the median). With this rule, real content changes
would be trained and scored as harmless. 20 edits show the problem, but not how often it happens.

VAE smoke test (4 SAGI-D training photos, `outputs/checks/vae_smoke.jpg`): the main content was kept.
Small text changed in the full copies (a scrambled watermark, and a number plate that looks different),
so this class means "AI processing without a deliberate edit", not "nothing changed". Whole-image CLIP
deltas were 0.0267, 0.0089, 0.0423 and 0.0349. They are not comparable with the mask-crop deltas of the
edits, and they are not used for tau. The removed-car edit scored 0.0422 on its mask crop, so even a tau
set from mask crops may leave out real edits. `scripts/make_harmless.py` makes one full and one spliced
copy per SAGI-D photo. The full run was estimated at 3.86 h.

The approach, in four parts (only the copies in part 1 are being made so far, the rest is not built):
1. **harmless_regen** = Stable Diffusion VAE round trips of original photos (no prompt, no content
   edit): some of the full image, and some spliced into the mask of a real edit, so that AI traces
   inside a mask do not imply semantic_edit. The VAE can change small faces and text, so examples are
   checked by eye. Each copy stays in the split of its photo.
2. **tau** comes from the CLIP deltas of the harmless SAGI-D training copies (planned: 95th percentile).
   Like the edits, these deltas must use the mask box crop. The smoke test uses the whole image, so its
   values must not be used for tau.
3. Edits at or above tau are **semantic_edit**. Edits below tau are **ambiguous**. They are left out of
   training, tuning and the 3-class scores, and their number is reported.
4. The median rule is reported separately for comparison, as a sensitivity check.

Limits: a VAE round trip is a narrower kind of harmless regeneration than a full diffusion
regeneration, so results on this class must be described that way. TGIF2 random-mask edits can also
change content, so they are not automatically harmless either. CLIP can miss real changes, so the
semantic_edit labels are still imperfect.

## Object branch: token clusters for every image, no MobileSAM
The spec uses MobileSAM masks on reference images only (at most 2,000). A hash must be computed in the
same way for every image. With masks on references only, references and queries would be processed
differently, and the model could react to that instead of the edit. MobileSAM on every image would be
consistent, but it would take much longer on this CPU, so it was not installed and its speed was not
measured. The spec's fallback is used for **every** image instead: k-means with K=6 on that image's own
DINOv2 patch tokens (`is_mlph/data/objects.py`), without random choices. Only one object source exists,
so the "SAM masks vs token clusters" ablation is not run. The "no object branch" ablation is kept.

## Training choices that differ from the spec
- **Compact features:** the fixed part of the normalisation, the 8x8 averages and the object averages
  are computed once when training starts. They are kept in RAM and not stored on disk. Tests show the
  same hash values as the full calculation, apart from rounding (fp16 can flip a bit very close to 0).
- **Hardest-of-N:** the hardest edit is chosen at every step with the current weights, instead of every
  few epochs. This is possible because all semantic edits of a photo (at most 4) are in the same batch.
- **Extra loss term:** `negative` keeps the hashes of different photos at least `negative_margin` apart,
  because no other term directly does this. It has its own ablation (`ablate_no_negative`).
- **Benign limit in L_hard:** the hardest edit is compared with the largest benign distance of the same
  photo, among the benign variants sampled for that batch.
- **Localization target:** only semantic edits have one. Benign and harmless pairs have an all-zero
  target, so AI traces without a content change count as false alarms.
- **Model selection:** the best epoch has the highest validation TPR at 1% FPR of the head score, with
  AUC as the tie-break. That threshold is fitted on the same validation pairs, so the validation score
  is optimistic and must not be reported as a result. `train.py` does not load test rows.

## Label check on partial data (the final labels still need their own check)
Partial rule, from 520 harmless copies and 1,192 edits in SAGI-D train: tau 0.0790 (raw), median 0.1366.
932 training edits were semantic_edit and 260 were ambiguous. The median rule would call 596 of the
1,192 edits harmless_regen. These numbers will change with the final data.

36 training examples were viewed, 12 on each of three sheets picked by fixed rules
(`outputs/checks/labels_partial_*.jpg`). The other three sheets were not viewed at this stage.
- **semantic_edit, closest to tau:** all 12 show a visible change. Some change mainly the scenery or
  background, so "semantic_edit" does not always mean that a main object changed.
- **ambiguous, closest to tau:** many are real content changes (a different tie, different luggage, a
  mountain covered in forest). They are left out and are not called harmless. Leaving out real edits
  can make the test easier than real use, so the number left out is reported for every set.
- **harmless copies with the highest deltas (0.10 to 0.18):** the main content was kept in all 12. Small
  details such as label text and faces changed. All are above tau, so CLIP alone would call them
  semantic. They keep their label because of how they were made.
No cut-off on this score separates the two groups completely. The labels are therefore still imperfect.

## Failed edits filled with black
- **TGIF2 pair check:** all 2,997 edits of 333 photos have an original, a mask and matching sizes. The
  mean difference outside the mask (0-255, at 128x128) is at most 0.18 for real pairs and at least
  26.39 for mismatched pairs, so the files match. This says nothing about the area inside the mask.
- On the contact sheet (`outputs/checks/tgif2_pairs.jpg`), 4 of 12 edits had a solid black masked area.
  All 4 were in the rows with the largest outside differences, so they do not show how common it is.
  The cause is unknown. A black box is easy to detect and would make the scores too high.
- **Rule** (`is_mlph/data/quality.py`): a real edit is removed if at least 80% of the inner masked area
  is black in the query and at most 50% of it is black in the reference. It uses pixels only and never
  a model score. `build_manifest.py` applies it to every dataset and prints the number removed.
  Harmless copies are not checked.
- **How the cut-off was set:** the first version (95%) failed its own soft-edge test before any TGIF2
  edit was counted. It now ignores the outer ring of the mask. With 95% it found 191 edits. No edit was
  between 50% and 80%. Three versions of photo 377113 were at 91.4%. They were viewed and are solid
  black shapes, so the cut-off was moved to 80%. This used TGIF2 **test** images, but no model had been
  evaluated on them. Edits that fail in another way are not found by this rule.

## Alignment check (step 4 of the size risk)
Done on 300 SAGI-D training pairs (see `RESULTS.md`). The largest shift was 1.97 px, where one map cell is
32 px, so no pair is removed. Fully regenerated edits also change the area outside their mask (median
difference 7.8, against 0.2 for spliced edits). This affects the localization, size and sharpness
results. The check used partial data and no test pairs.

## Overlap between datasets
- `is_mlph/data/sources.py` gives each photo one id in all datasets. SAGI-D has no photo in two splits,
  even when the RAISE `_Q<number>` suffix is ignored.
- 4 train and 2 val edits in the SAGI-D subset use photos from the MagicBrush test set. They are
  removed in `build_manifest.py`. One SAGI-D test photo is also in MagicBrush. It is kept, because
  neither copy is used for training or tuning.
- `check_leakage()` uses these ids, not file paths, and stops the build if it finds an overlap.

## MagicBrush
- `mask_img` is an RGBA copy of the photo. The **transparent** area is the edit, not the white area.
- The edited images viewed have a small coloured watermark in the bottom-right corner, and the
  first-turn originals viewed do not. It could work as a shortcut, so turn 1 and later turns are
  reported separately. In later turns the reference is an earlier edit, so both images should have it
  (seen in the two later-turn rows viewed, not checked for all rows).
- The contact sheet showed 5 rows. They are examples, not proof for the whole set.

## OpenSDI: contact sheet
- 8 pairs were viewed: the 4 with the largest difference and 4 random ones. All show the same photo.
  Some masks cover nearly the whole image, so results are grouped by edited area.

## Feature cache
- The default model has 443,564 trainable parameters (hash network 433,480, decision head 10,084).
- DINOv2-S speed on 20 images, with a download running: 13.45 images/s for the model step in the first
  smoke test, and 22.63 images/s for the full extraction script. These were two short runs on
  different images, so the difference is not a like-for-like speed-up.
- Features for the partial manifest are extracted first. Later runs add only new ids. **The cache does
  not notice code changes.** If `images.py` or the preprocessing in `backbone.py` changes, delete the
  cache folder and extract again.

## Baselines
- Blockhash, rHash and ISCC follow the base paper's short descriptions. ISCC is not iscc-core.
- PhotoDNA is proprietary. `PhotoDNAApprox` is a Sobel approximation written without the mid-sem code.
  Its distances must not be compared with the slide values or the base paper's PhotoDNA values.

## Optional Phase 8: CPU diffusion attacker
Written before any test image was made. It runs only after everything else works, and may be skipped.
- Model: `stable-diffusion-v1-5/stable-diffusion-inpainting`, pinned to one revision (licence
  creativeml-openrail-m, no login needed). Settings are in `configs/default.yaml` under `diffusion`:
  384x384, 10 DPM-Solver multistep steps, guidance 7.5, at most 60 SAGI-D test photos and 4 seeds.
- It uses the real mask and prompt of one random semantic edit per photo. 11.4% of the rows in the full
  SAGI-D index have no prompt. In this subset, 664 of the 700 test edits (380 photos) have one, before
  the labels are applied.
- Timing uses one **training** photo. More than 240 s per image means the phase is skipped. If all the
  images would take more than 6 h, fewer photos are used.
- The result is put back into the photo inside the mask only. Images are made as 384x384 squares, so the
  edited area is resampled, and this can change its sharpness.
- The model's safety checker stays on. Blocked images are counted and not used. Black-filled images and
  images with a CLIP delta below tau do not count as semantic edits.
- Thresholds and tau are read from the saved files. For each method, the attacker picks the image with
  the lowest score. It does not steer the generation, so this is weaker than an attack that optimises
  the latents.
- **How it ran (2026-12-01, after stage 2):** with the settings above, unchanged, on 60 photos x 4
  seeds. 4 images were blocked and not replaced. The photos had already been used in the main test, so
  this is not a test on new photos. After the results were seen, only checks and descriptions were
  added (mask sizes, flagged images below tau, and viewing the missed edits). They are labelled in
  `RESULTS.md`. Nothing in the method was changed.

## Final labels, and a separate table for the ambiguous edits
- Final rule (SAGI-D train only): tau 0.0802 (raw), from 3,322 harmless copies and 2,895 edits.
- I looked at all six label sheets (72 training examples). What I saw is in `data/labels_checked.txt`,
  which is not in git. All 24 semantic examples showed a visible change. The 12 random harmless copies
  kept their main content. The 12 with the highest scores had smeared small faces or garbled text. Many
  of the 24 ambiguous examples were real edits, such as a removed child. Claude looked at the sheets,
  and no person has checked them. tau and the rule were not changed afterwards.
- Ambiguous share of the edits: SAGI-D train 22.4%, val 23.7%, test 25.0%, MagicBrush 21.6%, OpenSDI
  28.4%, **TGIF2 64.6%** (segm 79.9%, bbox 59.8%, random 53.4%). In TGIF2, the main tables therefore
  cover only 992 of the 2,803 edits. Every edit has a CLIP score, so none was left out for lack of one.
- Leaving out edits can make the test easier. Before any model was trained on the final data or tested
  on final test data, `evaluate.py` got an extra table (`all_edits.csv`): detection of the ambiguous
  edits only and of all real edits, for every method, with the same negatives and thresholds. Training,
  thresholds and the main tables did not change. On the practice data (validation photos), the IS-MLPH
  scores and the detection table were identical before and after this change.

## First test results seen (2026-12-01, about 14:53)
- The main model's test results were first read after `eval_main` finished. Nothing in the model, training
  settings, label rule or thresholds was changed because of them. The remaining stage 2 runs had already
  been fixed in `run.ps1` and `configs/`, so they continue unchanged, and the best one on the test data is
  **not** chosen as a new main model.
- Any change to the method from here on is a **post-hoc** change. Choosing it on validation data alone does
  not make the current test sets untouched again. Such a run must be labelled as post-hoc, and a new claim
  needs test photos that have not been evaluated before. The main results stay in the report.
- After the results were seen, the summary got a paired AUC comparison with **every** baseline, because
  comparing only with sharpness would hide that some baselines do better. It is labelled as added later.

## v3 (2026-12-01 to 2026-12-03)
Every v3 decision, with its date and reason, is in `docs_v3/PLAN.md` (data roles, the design rule committed before
training, the attack test committed before `feature_attack` was trained, and the design chosen by the rule).
`docs_v3/FROZEN.md` records the frozen models and thresholds. Deviations found later:
- Two v3 test files were renamed (`test_v3_report.py`, `test_v3_training.py`) because their names clashed with v2
  tests when `run.ps1 test` collects the whole folder. No v2 file changed.
- The v3 IoU counts every real edit with a known area (the most edited cell when none is half edited), so it is not
  v2's published IoU rule. v2 and v3 are compared with the same rule in the v3 tables.

## v4 (from 2026-12-04, post-hoc)
Every v4 rule is in `docs_v4/PLAN_v4.md`, written before any v4 model was trained or scored.
- v4 is post-hoc: it is chosen after the v3 test results were read. Its only claim will come from a fresh test set
  (HumanEdit from the 22 parquet files v3 never sampled, unused SAGI-D test photos, unused FragFake photos, seed
  4040), scored once after `FROZEN_v4.md` is committed. v3's new tests are used only for post-hoc tests of v3.
- Features may be made on Colab (L4 GPU). Images are always made on the CPU, so both machines use the same images.
  GPU features must pass gate G1 against v3's CPU features, and every change is compared with a baseline trained
  on the same machine from the same features.
- The colour statistics of each cell are stored as raw numbers (32x32 cells, mean and std of R, G, B), so the bit
  coding of M3 can be chosen on validation later without making the images again.
- Gate G1 passed on the Colab L4 (2026-12-04). There, `cv2` is 4.14.0 (Colab's preinstalled OpenCV takes priority
  over the pinned headless 5.1.0) while the PC has 5.1.0, and torch is 2.14.1+cu130 against 2.15.0+cpu. G1 was
  measured in exactly that Colab setup and matched v3's CPU features (99.99% identical int8 values), so the
  setup is kept unchanged for the GPU training features. The versions are in the G1 manifest.
- `SHA256SUMS.txt` was first written with Windows line endings, which stopped the first Colab setup before
  unzipping (no result was produced). Fixed in f6d5e48; the zips themselves were not changed.
- Post-hoc tests of the frozen v3 that need new images (R4, A1-A4) are allowed by `guard_posthoc_v3`: v3's own guard
  must pass, only v3's test splits, never the fresh test, and features only in `posthoc_v3_*` stores, which v4
  training refuses (`refuse_posthoc`). v3's recipes cannot make every base-paper setting, so `is_mlph_v4/recipes.py`
  adds `base:jpeg<Q>` and `base:crop<N>` with the same functions; the shared settings reproduce v3's images exactly.
- R4 re-extracts features with the v4 extractor (batch 32 instead of v3's 8). This changes 0.01% of int8 values by one
  step and moves v3's head score by up to 0.19 (mean 0.01); in the smoke control no flag changed at the threshold.
- M1 (map-based second rule) was developed on v3's validation predictions only, choosing its one setting on one half
  of the photos and measuring on the other. It failed the keeping rule and stays off.
- D2's mask rule was fitted on validation masks (PIPE, SAGI-D). HumanEdit preferred other settings (0.716 against 0.643),
  but the rule was not changed, because that would choose it on test masks.
- A1/A2 attack the canonical image (the file) rather than the model input, so that one adversarial image can be scored
  by every model (transfer). The first draft of the PGD did not keep the unchanged edit as a candidate; this was found
  in the CPU smoke test (v2's objective rose) and fixed before any Colab run, with a unit test.
- A3 uses Phase 8's model and settings with 8 seeds on the 404 SAGI-D photos of v3's new test that have a prompt.
  HumanEdit's instructions were not saved, so HumanEdit is not part of A3. The prompts stay off GitHub (Drive upload).
- v2's DINOv2 is replaced by the pinned version in v4's attack code; it is the only version that was ever cached here.

### Plan A (2026-12-04, chosen by the user because of the end-semester deadline)
- Only M6 (small-edit localization loss), M4 (hash distillation) and M2 (check-time crop alignment) are tested before
  the v4 freeze. M3, M5 and M7-M12 are left for later work. Their settings were written into `configs_v4/changes.yaml`
  before any of them was trained or scored.
- If two kept changes fail together, only the single kept change with the larger target gain is used (fixed in
  `scripts_v4/run_plan_a.py` before any verdict).
- The final fresh test runs A3 and A4 on v4 (Colab), but not A1/A2 (about 15 GPU hours). This departs from
  PLAN_v4.md section 5; pixel attacks on v4 are reported as not done.
- The fresh test features are made on the PC CPU (about 5 images/s), not on Colab, after the freeze commit.
- A first M2 check on the small size ran while the third small baseline (seed 77) was still training; that result was
  deleted unread by any rule and M2 is judged again by the runner on the finished models. On the two finished seeds,
  M2 lowered head TPR from about 0.80 to 0.71.
- The freeze script refits v3's thresholds and map cut-offs together with v4's and stops unless v3's come out equal to
  its frozen values (checked on 2026-12-04: equal).
- After the v4 freeze (2026-12-05 08:23), the fresh test's first extraction stopped because `scripts_v4/extract.py`
  refused every SDXL copy. It now loads the SDXL round trip when the images are test images (the v4 freeze guard has
  passed), as v3's extractor does. This changes only which images can be made, not the method, models or thresholds;
  the commit is after the tag `v4-frozen`.
- A3 and A4 on v4 (2026-12-05, after the v4 freeze, before any v4 attack ran) use the same 404 SAGI-D photos of v3's
  new test as the v3 runs, not fresh photos: the fresh SAGI-D photos have no saved prompts, and the same photos make
  v3 and v4 directly comparable. v4 never trained or chose anything on these photos (the post-hoc stores are refused
  by v4 training), but they are not new photos, so these are reported as "same photos as v3's A3/A4", not as fresh.
  A3 for v4 scores A3's own saved images (identical counted images for v3 and v4). A4 for v4 targets the frozen v4 large
  model of the same seed (`target_v4` in `configs_v4/attacks.yaml`); all other A4 settings are unchanged.
- The fresh test's `predict` step stopped once (2026-12-05 17:02) because the v4 guard found an uncommitted file in
  `scripts_v4/` (`teacher_pdf.py`, a documentation script added during the run). It was committed (8177d4e, method
  unchanged) and the run resumed at 18:07 from the stored features. No fresh-test score had been read.
- Fresh test result (2026-12-05 18:51): v4 catches fewer edits than v3 at both sizes. As fixed in PLAN_v4, a worse
  result is reported as it is: **v3 stays the main method**, v4 is reported as a post-hoc experiment with its gains
  (fewer harmless-copy alarms for v4 large, a hash code that beats v2's for v4 small) and losses. Nothing is changed
  or re-chosen after this result.
