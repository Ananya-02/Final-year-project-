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

## Status: final data is being built, no IS-MLPH results yet
Done: all code and its tests, MagicBrush, OpenSDI, TGIF2 and DISC21 data, a trial of every step on
partial data, and a practice run of the evaluation scripts on validation photos. Their scores are NOT
results. The SAGI-D download is complete and checked (10,573 files), so do not run it again unless
`logs/sagid_download.log` has lost its DONE line. The harmless copies are complete (2,373 photos, 0 problems). Left: stage 1, the label check, stage 2, then the write-up.

### If everything stopped (closed session, restart or sleep)
1. Check that nothing is running: look for python.exe and run.ps1 processes of this project.
2. Copy the old logs, because a restart overwrites them.
3. Before the download restarts, run `scripts/check_after_crash.py --minutes 30`. It moves half-written
   images away. The downloader skips every file that is not empty, so it would keep damaged ones.
4. Run in the background, each with its own log (stage 1 looks for these exact log names):
   - `scripts/download_sagid.py` -> `logs/sagid_download.log`
   - `scripts/make_harmless.py --follow` -> `logs/make_harmless.log`
   - then `run.ps1 stage1` -> `logs/stage1.log`. It needs a DONE line in both logs, so start it while
     those jobs are running or after they have finished.
5. Check failure notices: a background job that fails must be looked at straight away.

### After stage 1
- Run `scripts/view_labels.py` and look at all six sheets (training photos only). If the labels look
  right, describe the check in `data/labels_checked.txt` and run `run.ps1 stage2`. If not, fix them first.
- Read `logs/final_manifest.log` for overlap and black-fill counts, and `logs/final_shortcuts.log`.
- After stage 2: run all tests, look at the figures, and write measured values in `RESULTS.md`.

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
