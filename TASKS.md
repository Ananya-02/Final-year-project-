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
- [x] 19 training runs (`scripts_v3/run_experiments.py`), 02:34 to 15:24 on 2026-12-02, all exit 0
- [x] Validation scores of v2 and every baseline (`cache/v3/scores_val`, 22,165 images, complete).
      Validation thresholds at 1% FPR in `outputs/v3/thresholds.json` (`val_cuts.py`)
- [x] Stronger white-box attacks (4 per model, worst case) and a check that each one lowers its target: code and tests
- [x] Attack settings and the exact `feature_attack` test committed before that run was trained (`ebf8a2e`)
- [x] Validation attack on v2 and `g16_1152_s2522` (30 edits, 2/255 and 8/255, `outputs/v3/whitebox/val_base*`):
      every attack lowered its own target; nothing the head caught survived for v3 (28 of 28), 1 of 13 for v2.
      Validation only, not a result
- [x] Rule 3 test of `feature_attack` (`outputs/v3/whitebox/rule3.json`): no clear gain, not adopted
- [x] Design chosen by the fixed rule (`screen.py`, recorded at the end of `docs_v3/PLAN.md`): `v2_score_weights`
      adopted; final sizes `g8_640` and `g16_2048`
- [x] Combinations (`train_combined.py`, `configs_v3/combined.yaml`), then seeds 11 and 77 of both final models
- [x] All 420 tests pass (v2 and v3 together), 599 v2 checksums OK, design frozen and committed (`a21f8ce`, tag
      `v3-frozen`) on 2026-12-02 at 18:30, before any test image was scored
- [x] `scripts_v3/final_tests.sh`: new tests, post-hoc old tests and the final attack, all exit 0 (2026-12-02 18:31
      to 2026-12-03 01:27, `logs/v3/final_steps.log`)
- [x] Guard for every test script (`is_mlph_v3/frozen.py`): the design and the code must be committed and
      unchanged. Tried on the real test lists: refused. SDXL VAE revision fixed
- [x] `screen.py` (the design rule), `predict.py`, `freeze.py` and `evaluate.py`, with tests
- [x] Design chosen by the rule, final models trained with 3 seeds, thresholds set, `FROZEN.md` committed
- [x] Test features and scores for every method on the same images, then the evaluation and the attacks
- [x] Blind label review page made: 192 pairs, `outputs/v3/review/review.html` (stays on this PC)
- [ ] **Needs people:** one or better two reviewers fill it in, without opening `answer_key.csv`
- [x] Results and documents (RESULTS, README, DECISIONS, CLAUDE, DATASETS, `docs_v3/SUMMARY.md`), the separate
      `IS-MLPH_v3_Summary.pdf`, 421 tests pass, 599 v2 checksums OK, project 42 GB without `.venv` (data 21 GB,
      cache 21 GB of which v3 13 GB), results pushed to GitHub (photos, review page and `last.pt` stay local)

## v4: post-hoc improvements (started 2026-12-04)
Plan: `docs_v4/PLAN_v4.md`. Steps for the PC and Colab L4: `docs_v4/STEPS.md`.
- [x] Phase 0: v4 folders, plan, `configs_v4/v4.yaml` (all switches off), 9 v4 tests
- [x] `scripts_v4/extract.py` (CPU or GPU, plus colour statistics); on this PC it reproduces v3's smoke features
      (288 images, 99.99% identical int8 values, `outputs/v4/checks/smoke_cpu_vs_v3.csv`)
- [x] Zips for Google Drive in `upload_drive/` (train 10.82 GB, new tests 1.35 GB, smoke 0.03 GB, SHA-256 checked)
- [x] Colab notebooks `colab_v4/00_setup_and_gate_G1.ipynb` and `01_extract_train_features.ipynb`
- [x] Fresh test (D1): 1,600 photos downloaded (HumanEdit 900, SAGI-D 450, FragFake 250), 11 removed by
      `clean_fresh.py` (`outputs/v4/checks/fresh_removed.csv`), `data/v4/test_fresh.parquet`: 26,830 images of
      1,589 photos. Never scored; the v4 guard refuses its features before the freeze (checked)
- [x] Gate G1 on Colab L4 (2026-12-04, commit f6d5e48): 288 smoke images, all four checks PASS. Mean cell cosine
      1.000000, lowest CLS cosine 0.99998, lowest cell cosine 0.99989, identical int8 values 0.99988, largest
      int8 step 1 (`outputs/v4/colab/G1_smoke/`). Speed test: 11 images/s, estimate 2.0 h for all 79,963
      (the GPU did about 58 images/s; image making on Colab's CPU is the limit)
- [x] GPU training features E1 (Colab L4, 2,394 s for the last 22,873 images): SHA-256 checked, unpacked to
      `cache/v4/train_448_gpu/`. 79,958 stored, the same 5 not made as v3. 2,000 random images against v3's CPU
      features: 99.984% identical int8 values, lowest CLS cosine 0.99996, lowest cell cosine 0.99958
- [ ] Gate G2: 6 baseline runs on the PC (`scripts_v4/run_g2.sh`, logs `logs/v4/train_train_448_gpu_*.log`)
- [x] R1-R3 post-hoc tables (`outputs/v4/posthoc_v3/r1_*`, `r2_*`, `r3_*`); the 1% rows and the IoU reproduce
      v3's published tables exactly
- [x] M1 map rule on v3 validation (halves): fails the keeping rule for both sizes, switch stays off
- [x] D2 approximate FragFake masks (rule fitted on validation masks, IoU 0.643 on HumanEdit's true masks)
- [x] R4 base-paper protocol done 2026-12-04 (RESULTS.md)
- [x] A1/A2 pixel attack code (`scripts_v4/attack_pixels.py`, `attack_summary.py`), CPU smoke test, notebook 02
- [x] A1/A2 on the L4 (notebook 02), back 2026-12-05, in RESULTS.md
- [x] v4 training script and gate G2 (self-check: v3 against itself differs by exactly 0)
- [x] A3 code (`scripts_v4/attack_inpaint.py`, `configs_v4/attacks.yaml`), 1-photo CPU smoke test, notebook 03
- [x] A3 on the L4 (notebook 03), back 2026-12-05, in RESULTS.md
- [x] A4 guided inpainting: settings (`configs_v4/attacks.yaml`), `scripts_v4/attack_guided.py`, 1-photo CPU smoke
      test (2 steps lowered v3 large's exact head 15.8 -> 4.0 and 16.3 -> 9.3, still counted), notebook 04
- [x] A4 on the L4 (notebook 04), back 2026-12-05, in RESULTS.md
- [x] Plan A code (2026-12-04): M6, M4, M2 (`is_mlph_v4/changes.py`, `configs_v4/changes.yaml`), judge by the fixed rule
      (`scripts_v4/judge.py`), runner `scripts_v4/run_plan_a.py`, freeze `scripts_v4/freeze_v4.py`, fresh test
      `scripts_v4/final_fresh.py` and `scripts_v4/run_final.sh`
- [x] Plan A on the PC (run by Claude as a scheduled task): G2, M6, M4, M2 judged; v4 frozen 2026-12-05 08:23
- [x] After the freeze: A3 and A4 on v4 (Colab notebook 05, back 2026-12-05), in RESULTS.md. Summary PDF after the fresh test
- [x] v4 fresh test (2026-12-05 18:51, `outputs/v4/final_fresh/`), in RESULTS.md with the Plan A verdicts:
      v4 does not beat v3; v3 stays the main method
- [x] Plain-language summary for the presentation: `docs_v4/RESULTS_FOR_TEACHER.md`, PDF `outputs/v4/RESULTS_FOR_TEACHER.pdf`
- [ ] Future work (end-sem slide): A1/A2 on v4, two-model defence against steered attacks, M3, M5, M7-M12, O1-O4, D4,
      own images, DISC21 licence
