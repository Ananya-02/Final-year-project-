# Datasets

Sources and licences were checked on 2026-11-30. All datasets are used on this PC only. No images are in
git. The final counts below come from `logs/final_manifest.log` (2026-12-01).

| Dataset | Role | Source | Licence | Status |
|---|---|---|---|---|
| SAGI-D | train, val, test | Kaggle `giakop/sagi-d`, version 8 | CC BY 4.0 | 4,100 edits selected (10,573 files, all images readable), 4,076 used |
| TGIF2 | external test | public share linked by `IDLabMedia/tgif-dataset` | CC BY-SA 4.0 | 2,997 edits of 333 photos downloaded, 2,803 used |
| MagicBrush | external test | `osunlp/MagicBrush`, test split only | CC BY 4.0 | done, 1,053 edits of 535 photos |
| OpenSDI | external test | `nebula/OpenSDI_test`, FLUX split | CC BY-SA 4.0 | done, 423 pairs |
| DISC21 | distractors, test only | official `references_0.zip` | **NOT VERIFIED** | downloaded, 3,000 images, all opened without errors |
| Own set | reproduction | 43 originals and 172 inpaintings | user's own | **not found** |
| TGIF (2024) | not used | same share as TGIF2 | CC BY-SA 4.0 | only its object masks are used, for TGIF2 |

## Details and limits
- **SAGI-D:** the full set is 194.8 GB. The final subset has 2,895 train, 481 val and 700 test edits
  of 1,661, 272 and 416 photos, and 4,698 harmless copies.
  Photos with 2 to 4 edits are over-sampled, so this is not the natural SAGI-D distribution. Every edit
  has at most 3 alternatives for the attacker. 23 train/val edits whose photo is in an external
  test set are removed, and 1 black-filled train edit is removed as a failed edit.
- **TGIF2:** FLUX.1 Fill spliced edits only, with `segm`, `bbox` and `random` masks and 3 variations
  each, for 333 of the 343 test photos. 2,997 edits were downloaded, at most 9 per photo. Random-mask edits are not
  assumed to be harmless. Fully regenerated images and other generators are not included. All 2,997
  pairs passed the check outside the mask. Edits whose masked area is simply black are failed edits and
  are removed when the manifest is built (see `DECISIONS.md`): 194 edits, so 2,803 are used.
- **MagicBrush:** its card says benchmark data must not be used for training. The transparent part of
  `mask_img` is the edited area. In the examples viewed, edited images had a watermark and the
  first-turn originals did not, so turn 1 and later turns are reported separately.
- **OpenSDI:** 427 ids are in both the real and fake partial groups. 423 pairs passed the check outside
  the mask and 4 could not be scored. All are FLUX edits, so they **cannot** be used to compare
  generators. The plan was about 3,000 images, so this set is much smaller.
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

## Phase 8 images
`data/diffusion/` has 236 edits of 60 SAGI-D test photos, made in this project with
`stable-diffusion-v1-5/stable-diffusion-inpainting` (licence creativeml-openrail-m) and real SAGI-D
masks and prompts. They are used only in the Phase 8 test and never for training. Some show people,
including a child. Check the licence and the content before sharing any of them.

## Removed files
After all 4,428 extracted images were opened and checked, the 6 MagicBrush and 7 OpenSDI parquet files
(6.57 GB) were removed. `download_magicbrush.py` and `check_opensdi_pairs.py` can download them again.

## v3 data (added 2026-12-01; details and checks in `docs_v3/PLAN.md`)
| Dataset | Licence | Use in v3 | Size used |
|---|---|---|---|
| PIPE (object removal, with masks) | CC BY 4.0 | training and validation | 1,699 train / 290 val photos |
| UltraEdit, region-based | CC BY 4.0 | training and validation, detection only (masks did not fit the edits) | 1,372 / 331 photos |
| SAGI-D (v2's train/val photos) | as in v2 | training and validation | 1,655 / 270 photos |
| FragFake (Gemini-IG, GoT, Step1X-Edit, Flux edits of COCO photos) | Apache 2.0 | new final test, no masks | 250 photos, 1,000 edits |
| HumanEdit (DALL-E 2 edits, with masks) | CC BY 4.0 | new final test | 895 photos and edits |
| SAGI-D test photos never used before | as in v2 | new final test | 447 photos, 500 edits |
| TAESD (revision 614f7681) | MIT | harmless AI copies in training | model |
| SDXL VAE (revision 6f5909a7) | MIT | unseen harmless copies in the new tests only | model |

- 37 training or validation photos close to any test photo were removed (465 images). 8 photos left the new tests.
- HumanEdit: 54 ids were corrected, and the DALL-E watermark corner of each edit is replaced by its reference's corner.
- Not used: Semi-Truths (terms unclear) and the other OpenSDI generators (originals could not be matched).
- Formal citations for these datasets and models still have to be added by the author.
