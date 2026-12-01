# IS-MLPH v3: plan and rules

Written on 2026-12-01, before any v3 training and before any v3 test image was scored. The v2 model, its
results and its logs are not changed (git tag `v2-final`, backup and checksums in `archive/v2_final/`).
All v3 code is in `is_mlph_v3/` and `scripts_v3/`. Its results go to `outputs/v3/`.

## Roles of the data (fixed before training)
- **Training:** SAGI-D train, parts of UltraEdit region-based (CC BY 4.0) and PIPE (CC BY 4.0), and edits
  made in this project from training photos.
- **Choosing the model, settings and thresholds:** SAGI-D val and held-out photos of the training sources.
  Leaving out one training source at a time estimates how well the method works on a new source.
- **New final tests:** HumanEdit (CC BY 4.0) and SAGI-D test photos that were never downloaded or scored
  before. Semi-Truths is added only if its terms allow this use. They are scored only after the design,
  settings and thresholds are written down and committed. Nothing is changed because of their results.
- **Old tests** (SAGI-D, MagicBrush, OpenSDI, TGIF2): their v2 results have been seen, and those results
  led to this work. v3 results on them are **post-hoc**. They are never used for training, tuning or
  thresholds, and they are not proof that v3 works on new data.
- Photos in any test set (old or new) are removed from training and validation, by id where there is
  one and by image content where there is not.

## Fair comparison
- v2 and v3 get the same test pairs and the same rule: at most 1% false alarms on validation images.
  v2 is also reported with thresholds from the v3 validation images, so that a better threshold is not
  counted as a better model.
- Hash size is always reported. A larger hash is not called better than a 640-bit hash without saying so.
- Several seeds, 95% intervals over source photos, and paired differences. Results that get worse are
  reported too.

## Facts that differ from the list of limitations
- The ablations and hash sizes were finished in v2 (7 ablations, 16-bit cells, 3 other sizes, and the
  median label rule). They had one seed each.
- 72 label examples were viewed by Claude. **No person has checked any of them.** A review process is
  still needed, and only a person can finish it.
