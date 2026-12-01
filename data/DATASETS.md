# Datasets

Checked on 2026-11-30. All datasets are used on this PC only. No images are in git. "Pending" means the
download or final check had not finished when this was written. Final counts come from
`logs/final_manifest.log` and go in `RESULTS.md`.

| Dataset | Role | Source | Licence | Status |
|---|---|---|---|---|
| SAGI-D | train, val, test | Kaggle `giakop/sagi-d`, version 8 | CC BY 4.0 | downloaded: 4,100 selected edits (10,573 files), all images readable |
| TGIF2 | external test | public share linked by `IDLabMedia/tgif-dataset` | CC BY-SA 4.0 | downloaded, 2,997 edits of 333 photos before failed edits are removed |
| MagicBrush | external test | `osunlp/MagicBrush`, test split only | CC BY 4.0 | done, 1,053 edits of 535 photos |
| OpenSDI | external test | `nebula/OpenSDI_test`, FLUX split | CC BY-SA 4.0 | done, 423 pairs |
| DISC21 | distractors, test only | official `references_0.zip` | **NOT VERIFIED** | downloaded, 3,000 images, all opened without errors |
| Own set | reproduction | 43 originals and 172 inpaintings | user's own | **not found** |
| TGIF (2024) | not used | same share as TGIF2 | CC BY-SA 4.0 | only its object masks are used, for TGIF2 |

## Details and limits
- **SAGI-D:** the full set is 194.8 GB. The subset is planned as 2,900 train, 500 val and 700 test edits.
  Photos with 2 to 4 edits are over-sampled, so this is not the natural SAGI-D distribution. Every edit
  has at most 3 alternatives for the attacker. 6 train/val edits whose photo is in the MagicBrush test
  set are removed. Photos that are in the TGIF2 test subset are also removed from train and val.
- **TGIF2:** FLUX.1 Fill spliced edits only, with `segm`, `bbox` and `random` masks and 3 variations
  each, for 333 of the 343 test photos. At most 2,997 edits and 9 per photo. Random-mask edits are not
  assumed to be harmless. Fully regenerated images and other generators are not included. All 2,997
  pairs passed the check outside the mask. Edits whose masked area is simply black are failed edits and
  are removed when the manifest is built (see `DECISIONS.md`), so the number used is below 2,997.
- **MagicBrush:** its card says benchmark data must not be used for training. The transparent part of
  `mask_img` is the edited area. In the examples viewed, edited images had a watermark and the
  first-turn originals did not, so turn 1 and later turns are reported separately.
- **OpenSDI:** 427 ids are in both the real and fake partial groups. 423 pairs passed the check outside
  the mask and 4 could not be scored. All are FLUX edits, so they **cannot** be used to compare
  generators. The planned size was about 3,000 images.
- **DISC21:** the licence link on the official page returns 404, so the terms are unknown. Some images
  come from Casual Conversations, which may have its own terms. About 3,000 reference images are used
  as unrelated photos, for testing only, and they are never shown in figures or the report. **Check the
  licence with the supervisor before submission or publication.** If it cannot be confirmed, delete
  `data/disc21` and the DISC21 results.
- **Own set:** a filename search of Downloads, Desktop, Documents, Pictures and D: did not find it. The
  mid-sem numbers are not reused as results. If the images are added to `data/own/`, code to load and
  evaluate them still has to be written.

## Harmless regeneration
Made in this project from SAGI-D photos with `stabilityai/sd-vae-ft-mse`: one full VAE round trip and
one copy that is changed only inside a real edit's mask. There is no prompt and no deliberate edit, but
fine details such as small text can change. Check the model's own licence before sharing these images.

## Removed files
After all 4,428 extracted images were opened and checked, the 6 MagicBrush and 7 OpenSDI parquet files
(6.57 GB) were removed. `download_magicbrush.py` and `check_opensdi_pairs.py` can download them again.
