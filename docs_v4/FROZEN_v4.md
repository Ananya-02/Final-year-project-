# v4: frozen design (post-hoc improvement of v3, Plan A)

Written by `scripts_v4/freeze_v4.py` from validation images only, before the fresh test was used.
The exact values are in `configs_v4/frozen_v4.json`. Nothing here is changed because of a test result.

Changes tested one at a time against the G2 baseline (rule: `docs_v4/PLAN_v4.md`, section 4;
settings: `configs_v4/changes.yaml`; verdicts: `outputs/v4/changes/`):

- M6_small_edit_iou_loss: g8_640 kept, g16_2048 kept
- M4_distil_hash: g8_640 kept, g16_2048 dropped
- M2_alignment_search: g8_640 dropped, g16_2048 dropped

- **v4_small** (640 bits): changes ['M4_distil_hash']; seeds v4~g8_640+v2_score_weights_s2522, v4~g8_640+v2_score_weights_s11, v4~g8_640+v2_score_weights_s77. Main score: head.
- **v4_large** (2048 bits): changes ['M6_small_edit_iou_loss']; seeds v4~g16_2048+v2_score_weights_s2522, v4~g16_2048+v2_score_weights_s11, v4~g16_2048+v2_score_weights_s77. Main score: head.
- v3 and v2 keep their frozen thresholds (checked equal when fitted again).
- Validation images for the thresholds: {'benign': 17820, 'benign_standard': 5346, 'edits_for_maps': 1306}.
