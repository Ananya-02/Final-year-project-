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

## Status: Phase 0 in progress, no results yet
- `scripts/download_sagid.py` downloads the capped SAGI-D subset. Check `logs/sagid_download.log`, and
  make sure no copy is running before you rerun it. Finished files are skipped.
- When that download is done: run `scripts/build_manifest.py`, then `scripts/extract_features.py`.
  Features for the partial manifest go in the same cache (`logs/extract_partial.log`), and ids that
  are already cached are skipped. Never run two copies of `extract_features.py` at the same time.
- `scripts/make_harmless.py --follow` makes the harmless VAE copies (`logs/make_harmless.log`). It can
  be rerun, but check that no copy is already running. Read "Labels: the median rule is not used" in
  `DECISIONS.md` before any labelling. Do not train until the labels are done.
- MagicBrush masks: the transparent area is the edit. Report turn 1 separately (watermark).
- Read "Risk: image size as a shortcut" in `DECISIONS.md` before building features or training.
- The user's own 43 + 172 images are missing (expected in `data/own/`).

## Phases
0 setup and data audit, 1 caches, 2 model, 3 training, 4 baselines, 5 evaluation, 6 ablations,
7 reporting, 8 optional diffusion attacker. See `TASKS.md`.
