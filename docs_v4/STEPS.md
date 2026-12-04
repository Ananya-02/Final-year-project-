# IS-MLPH v4: what to do, step by step (PC and Colab L4 side by side)

The rules behind every step are in `docs_v4/PLAN_v4.md`. Item IDs (M1, A1, ...) are explained there.

## Folders
| Where | What |
|---|---|
| PC `upload_drive/` | The three zips and `SHA256SUMS.txt` to upload. Never pushed to GitHub |
| Drive `MyDrive/ismlph/upload/` | Put the three zips and `SHA256SUMS.txt` here |
| Drive `MyDrive/ismlph/cache/v4/` | Feature stores made on Colab |
| Drive `MyDrive/ismlph/results/<job>/` | Everything you bring back to the PC |
| Drive `MyDrive/ismlph/logs/` | Colab logs |
| PC `outputs/v4/colab/<job>/` | Where each downloaded results folder goes |
| PC `cache/v4/<store>/` | Where a downloaded feature store is unpacked |

## Phase 0: done on the PC (2026-12-04)
- v4 folders, `PLAN_v4.md`, `configs_v4/v4.yaml` (all switches off), v4 tests.
- `scripts_v4/extract.py`: v3's images and features plus colour statistics, on CPU or GPU. On this PC it
  reproduced v3's smoke features (99.99% identical values).
- Fresh test set downloaded to `data/v4/fresh/` (never scored), cleaned and listed in
  `data/v4/test_fresh.parquet`.
- Zips built in `upload_drive/`, code pushed to the GitHub branch `v4-dev`.

## Phase 1
### Colab (you)
1. Open drive.google.com, make the folder `MyDrive/ismlph/upload/`.
2. Upload `ismlph_smoke.zip`, `ismlph_train.zip`, `ismlph_newtest.zip` and `SHA256SUMS.txt` from the PC
   folder `upload_drive/` into it. (About 12.2 GB. Drive needs about 30 GB free in total, because the
   feature store and its download zip add about 17 GB. The free Drive plan has only 15 GB.)
3. In Colab: File > Upload notebook > `colab_v4/00_setup_and_gate_G1.ipynb` (from the project folder).
   Runtime > Change runtime type > L4 GPU. Run all cells from top to bottom.
4. Look at the end of the gate cell. **Four lines must say PASS.** Note the ESTIMATE line of the speed test.
5. Download `MyDrive/ismlph/results/G1_smoke/` and put it in the project as `outputs/v4/colab/G1_smoke/`.
   Tell Claude "G1 is back". If any line said FAIL, stop here.
6. If all PASS: upload and run `colab_v4/01_extract_train_features.ipynb`. It runs for hours. If Colab
   disconnects, open it again and run all cells again: it continues where it stopped.
7. When its check cell prints "still to do 0", the last cell makes
   `MyDrive/ismlph/results/E1_train_features/train_448_gpu.zip`. Download it to the PC (one large file).

### PC (Claude, while Colab works; nothing needs the GPU)
- Done: R1 (0.5%, 1%, 2% false alarms), R2 (pointing on 8x8 and 16x16), R3 (by edit type), D2 (approximate
  FragFake masks), all post-hoc, in `outputs/v4/posthoc_v3/`. M1 map rule: fails the keeping rule, dropped.
- R4 base-paper protocol (JPEG 50-100, crops of 1-50 lines) on the frozen v3: running on the CPU.
- Notebook 02 (attacks A1 and A2) is ready. Notebooks for A3/A4 and the GPU baseline follow.

## Phase 2
### Handoff
Put `train_448_gpu.zip` in the project folder and tell Claude "E1 is back". Claude checks the SHA-256,
unpacks it to `cache/v4/train_448_gpu/` and checks that all 79,963 items are there.

### PC (Claude)
- Gate G2: train the v4 baseline (all switches off, 3 seeds, both sizes) on the GPU features and compare with
  v3 on validation. Must be within 0.02 TPR. If not, stop and find out why.
- Then one change at a time against that baseline: M3 colour bits, M4 distillation, M5 equal sources,
  M6 small-edit loss. Each kept or dropped by the fixed rule (PLAN_v4.md, section 4).

### Colab (you)
- Notebook 02 (`colab_v4/02_attacks_A1_A2_pixels.ipynb`), after notebook 01: pixel attacks A1 (white-box) and
  A2 (transfer) on v2 and the frozen v3, 500 edits. Run the speed test cell first; if its ESTIMATE is above
  30 hours, tell Claude. It resumes across sessions. Bring back `results/A1_pixels/` as
  `outputs/v4/colab/A1_pixels/` and tell Claude "A1 is back". Post-hoc tests of v3, not v4 results.
- Notebook 03 (`colab_v4/03_attack_A3_best_of_n.ipynb`), after notebook 02: A3 best-of-N inpainting on 404
  SAGI-D photos. First upload `upload_drive/a3_jobs.parquet` (prompts, stays off GitHub) to
  `MyDrive/ismlph/upload/`. Bring back `results/A3_best_of_n/` (not `a3_images/`) as
  `outputs/v4/colab/A3_best_of_n/` and tell Claude "A3 is back".
- Notebook 04 (`colab_v4/04_attack_A4_guided.ipynb`), after notebook 03: A4 guided inpainting on the same photos
  (uses the same `a3_jobs.parquet`). Bring back `results/A4_guided/` as `outputs/v4/colab/A4_guided/` and tell
  Claude "A4 is back".
- Notebook 03: GPU baseline (all switches off, 3 seeds), needed for the GPU-only changes.
- Bring back each `results/<job>/` folder as in Phase 1.

## Phase 3
- Colab: M10 robustness tokens, then features with the tokens, training and an adaptive attack. Then the new
  training images for M7, M8 and M9, and their features (one zip back to the PC).
- PC: M2 alignment search, O4 k-means object branch, D4 bits-against-detection curve, then M7-M9 training runs
  on the features from Colab.

## Phase 4
- Colab: M11 FARE (only if M10 failed its rule), M12 adversarial training; optional O1-O3.
- PC: write all post-hoc v3 results into `RESULTS.md` and the v4 progress into `TASKS.md`.

## Phase 5: freeze
- PC: combine only the changes that passed, check the combination with the same rule, commit `FROZEN_v4.md`
  and `configs_v4/frozen_v4.json`, tag `v4-frozen`, push.
- Colab: if the backbone changed, extract features with the final backbone.

## Phase 6: final test (once)
1. PC: Claude builds `ismlph_fresh.zip` (only now). You upload it to `MyDrive/ismlph/upload/`.
2. Colab: features of the fresh test and the fixed attacks (A1-A4) for v2, v3 and v4.
3. PC: scoring, tables, reports and the PDF. A worse result is reported as it is.

## If something goes wrong
- A change fails its rule: its switch stays off (or its branch and cache folder are deleted).
- Colab disconnects: run the same notebook again; every job resumes.
- A gate fails (G1 or G2): stop that lane and bring the results folder back to the PC.
- `v3-frozen` and every v3 result stay untouched the whole time.
