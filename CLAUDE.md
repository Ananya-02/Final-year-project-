# IS-MLPH v2: notes for a new session

M.Tech project: a compact binary perceptual hash (default 640 bits: 128 global + 8x8 cells x 8 bits)
that stays close under benign edits, separates harmless regeneration from semantic inpainting, and
localizes the edit from the two stored hashes alone. Base paper: `base_paper.pdf`. Slides: `mid_sem.pdf`.

## Rules
- Never invent, estimate or copy result numbers. `RESULTS.md` holds measured values only.
- Split by source image only. Test sets are never used for training or threshold tuning.
- Settings go in `configs/*.yaml`. Deviations go in `DECISIONS.md`. Progress goes in `TASKS.md`.
- Long jobs run in the background with a log in `logs/`, can resume, and get a 20-image smoke test first.
- The user does not want to be asked questions, except for things that cannot be resolved here
  (missing data, licences, credentials, model files).

## Machine
Windows 11, i7-13700, 15.7 GB RAM, no GPU. Use `.venv\Scripts\python.exe`. Git is at
`%LOCALAPPDATA%\Programs\Git\cmd\git.exe` and may not be on PATH in an open terminal.

## Post-hoc rule
The first test results were read on 2026-12-01 at about 14:53. Any later change to the method is post-hoc
and must be labelled that way, even if it is chosen on validation data. A new claim needs test photos that
have not been evaluated. Never pick an ablation as the new main model because of its test score. The main
results stay in the report. See the end of `DECISIONS.md`.

## Status: stages 1 and 2 and Phase 8 are done
Stage 2 ended on 2026-12-01 at 17:15 with all 34 steps at exit 0. The log copies are in
`logs/stage2_final/`. `RESULTS.md` has no missing parts, all 226 tests passed, and the figures were
looked at. Phase 8 ended at 19:12 (`logs/diffusion_*.log`), and its results are in `RESULTS.md`. Do not run
stage 2 or Phase 8 again unless the user asks. **v3 is in progress, see below.** Some items need the user
(DISC21 licence, label check, own images). After any new result, update the documents and the summary
PDF (`scripts/make_summary_pdf.py`, check its text). Do not put `localization_examples.png` in a report
without asking the user, because it shows a child's face. Some Phase 8 images show one too.

### If stage 2 ever has to be run again and it stops
1. Check that nothing is running: look for python.exe and run.ps1 processes of this project.
2. Copy `logs/` first, because a restart overwrites the old logs. Keep every log in place.
3. Run `run.ps1 stage2` in the background -> `logs/stage2.log`. Trained epochs and saved scores are
   reused, but the evaluations run again. Do not run stage 1 or the downloads again.
4. Look at every failure notice straight away.

### After any new run
- Run all tests, look at every figure, and check the AUTO block of `RESULTS.md` and any sharpness warning.
- Report weak results plainly. Read `all_edits.csv`, because the main tables leave out ambiguous edits
  (64.6% of the TGIF2 edits).
- Phase 8 reuses photos from the main test, so it is not a test on new photos. Do not compare it
  directly with the main hardest-of-N test.

### Keep in mind
- Never run two copies of one script. Never use test results to choose settings.
- The median label rule is not used for the main labels, only for a separate sensitivity run.
- MagicBrush masks: the transparent area is the edit. Report turn 1 separately (watermark).
- Sharpness alone is a baseline that IS-MLPH must clearly beat. See "Risk: image size as a shortcut".
- The DISC21 licence is not verified. Never show its images.
- The user's own 43 + 172 images are missing (expected in `data/own/`).

## v3: a separate, improved version (started 2026-12-01)
**Status 2026-12-03:** the design was frozen on 2026-12-02 at 18:30 (`a21f8ce`, tag `v3-frozen`) and the final
tests ran with `scripts_v3/final_tests.sh` (logs `logs/v3/final_*.log`). Results: `RESULTS.md` section "v3 results",
`outputs/v3/report_new.md`, `report_old.md` (old tests are post-hoc) and `docs_v3/SUMMARY.md`. **Nothing may change
the frozen design now.** Any later change is post-hoc and needs test photos that have not been evaluated. The repo is
pushed to `origin` (GitHub, owned by the user); dataset photos, `outputs/v3/review/`, `last.pt` files and
`base_paper.pdf` must never be pushed.
The user asked for a better version, measured fairly against v2, without asking them for anything and
without stopping before the final results. **Read `docs_v3/PLAN.md` first.** It has the data roles, the fixed
rule for choosing the design and the final evaluation rules. `docs_v3/DIAGNOSIS.md` explains why v2 is weak.
- **Never change v2's files:** 599 checksums in `archive/v2_final/SHA256SUMS.txt`. Check them with
  `sha256sum -c archive/v2_final/SHA256SUMS.txt 2>/dev/null | grep -c ': OK$'` (must print 599). v3 code is in
  `is_mlph_v3/`, `scripts_v3/`, `configs_v3/` and `tests/v3/`. Its results go to `outputs/v3/`, its logs to `logs/v3/`.
- **Training and validation only, until `docs_v3/FROZEN.md` is committed.** Before that, no method may be
  scored or attacked on the new tests (FragFake, HumanEdit, SAGI-D unused test photos), v3 may not be
  scored on the old tests, and no test features may be made. Nothing is changed because of test results.
  v3 results on the old tests are post-hoc.
- **Features are done:** `cache/v3/train_448` has all 79,963 images of `data/v3/items_clean.parquet` (5 made-up
  edits could not be made). Do not make them again.
- **Training:** `python scripts_v3/run_experiments.py` trains 19 models (17 runs, the base with 3 seeds),
  with logs in `logs/v3/experiments.log` and `logs/v3/train_*.log`. If it stopped, check that no training
  process is running, then run the same command. It skips finished runs. `--list` shows the state.
- **One leaked photo in v2:** SAGI-D train `r281b1860t_Q91` is identical to test `r555d6be1t_Q83`. The effect on
  v2's results is very small. It must be reported, and that photo is left out of v2 and v3 comparisons.
- **Before any robustness claim:** the head attack hardly lowered v3's score in a small trial. Stronger
  attacks are needed, and each must be shown to lower its own target.
- The next steps are in `TASKS.md`.

## v4: post-hoc improvements (started 2026-12-04)
**Read `docs_v4/PLAN_v4.md` and `docs_v4/STEPS.md` first.** v4 code is in `is_mlph_v4/`, `scripts_v4/`, `configs_v4/`,
`tests/v4/` and `colab_v4/`; results in `outputs/v4/`, logs in `logs/v4/`, features in `cache/v4/`. Work is on the git
branch `v4-dev`; `main` and the tag `v3-frozen` keep v3.
- Two lanes: the PC (CPU) and the user's Colab Pro L4. The user runs the notebooks and brings `MyDrive/ismlph/results/<job>/`
  back to `outputs/v4/colab/<job>/`. Check every gate (G1 CPU against GPU, G2 baseline) before using GPU results.
- The fresh test (`data/v4/test_fresh.parquet`) is never scored, looked at by a model, or uploaded before the v4 freeze
  (`is_mlph_v4/guard.py`). v3's new tests may be used only for post-hoc tests of the frozen v3.
- Keep or drop each change only by the fixed rule in PLAN_v4.md, section 4. Never change v2 or v3 files.
- `upload_drive/` holds dataset photos in zips: never push it.

## Phases
0 setup and data audit, 1 caches, 2 model, 3 training, 4 baselines, 5 evaluation, 6 ablations,
7 reporting, 8 optional diffusion attacker. See `TASKS.md`.
