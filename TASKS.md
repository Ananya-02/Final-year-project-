# Tasks

A ticked box means the step is finished. Code that is written but has not run on the final data is not ticked.

## Phase 0: setup, reproduction, data audit
- [x] Python, Git, .venv, packages, repository layout, first commits
- [x] Classical baselines and tests
- [x] MagicBrush test split (1,053 edits) and OpenSDI pairs (423), both checked
- [x] Photo overlap check, manifest builder and leakage tests
- [x] Base-paper style JPEG/crop test on 200 SAGI-D training photos (the own set is missing)
- [x] `run.ps1`, `README.md`, `data/DATASETS.md`, `RESULTS.md`
- [x] SAGI-D subset: all 10,573 selected files, every image in the folder opened without errors
- [x] TGIF2 subset: 2,997 edits, pairs checked, black-filled edits found (removed in the final manifest)
- [x] DISC21 sample: 3,000 images, all readable
- [ ] DISC21 licence: must be checked by the user and their supervisor
- [x] Final manifest: 42,159 rows, leakage check passed, 23 overlap and 195 black-filled edits removed
- [x] Content alignment check on 300 SAGI-D training pairs
- [x] Final size and sharpness control (stage 1)

## Phase 1: caches and labels
- [x] Feature cache, token clusters, CLIP deltas and label rule: code and tests
- [x] Harmless VAE copies: all 2,373 photos, 0 problems (`logs/make_harmless.log`)
- [x] Trial of features, CLIP, labels and 2 training epochs on partial data; partial label sheets viewed
- [x] Practice run of the evaluation scripts on validation photos (`logs/practice_run.log`): all 5 steps
      passed. Its scores are not results. White-box now also reports the smooth distance it lowers.
- [x] Final features, CLIP deltas and labels (stage 1)
- [x] All six label sheets viewed by Claude (72 training examples), `data/labels_checked.txt` written;
      no person has checked them

## Phases 2 and 3: model and training
- [x] Model, losses and resumable training: code and tests on made-up data
- [x] Measured training speed: main model 224 s for 15 epochs (early stop, best epoch 7)
- [x] Main model (stage 2)

## Phase 4: baselines
- [x] Scoring code: 5 classical hashes, 2 DINOv2 sign hashes, sharpness
- [x] Final baseline scores (stage 1)
- [x] NeuralHash: not available, recorded
- [x] MADPHash-lite (optional, reduced reimplementation): trained and scored in stage 2

## Phases 5 and 6: evaluation and ablations (stage 2)
- [x] Code and tests: detection, ambiguous edits, area, hardest-of-N, localization, robustness, distractors, white-box
- [x] Main model tests run: detection, ambiguous edits, area, hardest-of-N, localization, robustness,
      distractors and white-box
- [x] 7 ablations and the 16-bit cell run
- [x] 3 other hash sizes (256, 384 and 1280 bits)
- [x] Sensitivity check with the median label rule

## Phase 7: reporting
- [x] Figure code, with the layout checked on made-up data
- [x] Results tables are made from the saved files (`scripts/summarise_results.py`, last step of stage 2)
- [x] Summary PDF script (`scripts/make_summary_pdf.py`) and a first PDF, made before stage 2 ended
- [x] Summary PDF made again from the final results, including Phase 8
- [x] Final figures: all 8 looked at, labels and headings fixed, made again
- [x] `RESULTS.md` with all measured values (no missing parts) and how to read them
- [x] All tests after stage 2: 226 passed

## Phase 8 (optional)
- [x] Code and tests (`scripts/diffusion_attack.py`)
- [x] Timed one training photo: 25.9 s (limit 240 s), so 60 photos x 4 seeds fit
- [x] First 20 images checked (files, sizes, inside and outside the mask, black fill) and 10 of them viewed.
      No hash scores were calculated and no settings were changed.
- [x] All 240 images processed (236 made, 4 blocked) and scored. The evasion rates and counts were
      recalculated separately and match.
- [x] Results and limits in `RESULTS.md`, `README.md` and the summary PDF

## v3 (in progress, rules in `docs_v3/PLAN.md`)
- [x] v2 saved (git tag `v2-final`, backup, 599 checksums) and its weak points found in the code
- [x] New training data (PIPE, UltraEdit) and new tests (FragFake, HumanEdit, SAGI-D unused test photos)
- [x] Photos close to any test photo removed from training and validation. One leaked v2 photo measured
- [x] Features of all training and validation images (79,958 stored, 5 made-up edits not made)
- [x] Model, training, attack, label review and comparison code, with tests
- [x] Rule for choosing the final design, committed before the first training run
- [ ] 19 training runs (`scripts_v3/run_experiments.py`), started on 2026-12-02 at 02:34. Until they end, do not
      change `train.py`, `training.py`, `model.py`, `store.py` or `is_mlph/`: each run loads the code when it starts
- [ ] Validation scores of v2 and every baseline (`score_others.py`, log `logs/v3/score_val.log`). The
      20-photo smoke test passed
- [x] Stronger white-box attacks (4 per model, worst case) and a check that each one lowers its target: code and tests
- [ ] The same attacks run on validation edits with trained models, and checked before any robustness claim
- [x] Guard for every test script (`is_mlph_v3/frozen.py`): the design and the code must be committed and
      unchanged. Tried on the real test lists: refused. SDXL VAE revision fixed
- [x] `screen.py` (the design rule), `predict.py`, `freeze.py` and `evaluate.py`, with tests
- [ ] Design chosen by the rule, final models trained with 3 seeds, thresholds set, `FROZEN.md` committed
- [ ] Test features and scores for every method on the same images, then the evaluation and the attacks
- [x] Blind label review page made: 192 pairs, `outputs/v3/review/review.html` (stays on this PC)
- [ ] **Needs people:** one or better two reviewers fill it in, without opening `answer_key.csv`
- [ ] Results and documents, a separate v3 PDF, all tests, checksums, project size and backup of `outputs/`
