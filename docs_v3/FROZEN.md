# v3: frozen design

Written by `scripts_v3/freeze.py` from validation images only, before any final test.
Committed before any test image was scored. The exact values are in `configs_v3/frozen.json`.
Nothing here is changed because of a test result.

- **v3_small** (640 bits): g8_640+v2_score_weights_s2522, g8_640+v2_score_weights_s11, g8_640+v2_score_weights_s77. Main score: head.
- **v3_large** (2048 bits): g16_2048+v2_score_weights_s2522, g16_2048+v2_score_weights_s11, g16_2048+v2_score_weights_s77. Main score: head.
- Thresholds: at most 1% false alarms on validation images, (a) over all benign images, including the strong changes, and (b) over the kinds that v2 used. v2 and the baselines are also shown with their original v2 thresholds.
- Validation images for the thresholds: {'benign': 17820, 'benign_standard': 5346, 'edits_for_maps': 1306}.
- Map cut-offs for the 8x8 and 16x16 grids are fitted on the 1,306 validation edits with a known area, for v3 and v2.
- Each checkpoint's SHA-256 is in `frozen.json`. `predict.py`, `evaluate.py` and `whitebox.py` refuse a model file
  that differs.

## How these models were chosen (all validation, fixed rule in `docs_v3/PLAN.md`)
- 19 screening runs, then `v2_score_weights` adopted (rule 2). `feature_attack` not adopted: the fixed pixel-attack
  test showed no clear gain (rule 3). Final sizes `g8_640` and `g16_2048` (rule 4). Both combinations beat their
  size without changes (rule 5), so they are the final models. All three seeds are reported, none is picked (rule 6).
- Main score: the head for both models, because its mean validation selection over the seeds is higher (rule 7).
  The hash score is reported too.

## What happens next, unchanged by any result
`scripts_v3/final_tests.sh "g8_640+v2_score_weights" "g16_2048+v2_score_weights"`:
1. New tests (FragFake, HumanEdit, unused SAGI-D test photos): 20-photo smoke tests, features, scores of v2 and
   every baseline, v3 predictions, `evaluate.py --set new`, `report.py --set new`.
2. Old tests (v2's five sets), **post-hoc**: the same steps with `--set old`.
3. Final white-box attack: 30 edits with masks from the new tests (one per photo, seed 2522), limits 2/255 and 8/255,
   10 steps, four attacks and the worst case, for v2 and seed 2522 of both final models. No other edits or seeds.
- Reported: every seed, 95% intervals over photos, paired differences with v2 and the baselines, three threshold
  setups, edits by size and by tool, false alarms by benign change and harmless copy (including the unseen SDXL VAE
  and `size_match`), localization on both grids, the three classes, failures and regressions.
