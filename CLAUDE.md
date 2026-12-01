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
stage 2 or Phase 8 again unless the user asks. No planned run is left. The open items need the user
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

## Phases
0 setup and data audit, 1 caches, 2 model, 3 training, 4 baselines, 5 evaluation, 6 ablations,
7 reporting, 8 optional diffusion attacker. See `TASKS.md`.
