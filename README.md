# IS-MLPH v2: Inpainting-Sensitive Multi-Level Perceptual Hashing

A compact binary image hash (default 640 bits: 128 global + 8x8 cells x 8 bits) designed to stay close
under benign changes, to separate harmless regeneration from semantic inpainting, and to locate the
edit from the two stored hashes alone. These are design goals. Whether they are met is decided by the
measured values in `RESULTS.md`.

Base paper: M. Steinebach and Y. Yannikos, "Robust Hashing Meets Inpainting", ARES 2025.

## Where to look
| File | Content |
|---|---|
| `RESULTS.md` | measured values only, with data and scripts |
| `DECISIONS.md` | every choice and change from the plan, with the reason |
| `data/DATASETS.md` | sources, licences, status and limits |
| `TASKS.md`, `CLAUDE.md` | progress and notes for continuing the work |
| `configs/default.yaml` | all default settings (`ablate_*` and `bits_*` files change one part) |

## How it works
1. Every image goes through the same resize step (`is_mlph/data/images.py`). A frozen DINOv2 ViT-S/14 at
   224x224 then gives 1 CLS token and 256 patch tokens, which are cached.
2. Each image's own patch tokens are grouped into 6 clusters, used as pseudo-objects.
3. Global, object and local features are combined with a learned gate and turned into bits.
4. A small head sees only the two hashes. It compares them with a 3x3 shift tolerance and predicts
   three classes (benign, harmless regeneration, semantic edit) and an 8x8 map of the edited area.

## Labels
The plan called the lower half of the SAGI-D edits (by CLIP score) "harmless". Looking at training
examples showed real content changes in that half, such as a removed car. Harmless examples are now VAE
copies, the cut-off comes from the SAGI-D training copies, and edits below it are left out as ambiguous.
The median rule is run separately, with its own labels, model and evaluation (`median_rule`). Its pairs
are labelled differently, so its row must not be compared directly with the others. See `DECISIONS.md`.

## Set up (Windows PowerShell, Python 3.12, no GPU)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pdqhash
.\run.ps1 test
```
If scripts are blocked, use `powershell -ExecutionPolicy Bypass -File .\run.ps1 test`. Do not change the
system policy.

## Reproduce
`run.ps1` sends logs to `logs\`. Finished downloads, features, scores and training epochs are reused.
Never run two copies of the same script.

```powershell
New-Item -ItemType Directory -Force logs, data\sagi_d | Out-Null

# 1. SAGI-D index (31 MB), then the external sets
curl.exe -L -o data\sagi_d\sagid.csv https://www.kaggle.com/api/v1/datasets/download/giakop/sagi-d/sagid.csv
.\.venv\Scripts\python.exe scripts\download_magicbrush.py
.\.venv\Scripts\python.exe scripts\extract_magicbrush.py
.\.venv\Scripts\python.exe scripts\check_opensdi_pairs.py
.\.venv\Scripts\python.exe scripts\extract_opensdi_pairs.py

# 2. Long downloads and the VAE copies. Stage 1 looks for these exact log names.
#    Read the DISC21 licence note in data\DATASETS.md before you run its line.
.\.venv\Scripts\python.exe -u scripts\download_sagid.py > logs\sagid_download.log
.\.venv\Scripts\python.exe -u scripts\make_harmless.py > logs\make_harmless.log
.\.venv\Scripts\python.exe -u scripts\download_tgif2.py > logs\tgif2_download.log
.\.venv\Scripts\python.exe -u scripts\download_disc21.py > logs\disc21_download.log

# 3. Final data, labels and baseline scores
.\run.ps1 stage1

# 4. Look at labelled examples and describe the check in data\labels_checked.txt.
#    Stage 2 does not start without that file.
.\run.ps1 stage2
```

Make the summary PDF from the saved results (PDF files are not in git):
```powershell
.\.venv\Scripts\python.exe scripts\make_summary_pdf.py
```
The result tables are read from saved files, but some explanations and fixed values are written in
the script. Check its text after any new run.

The base-paper style test needs `data\manifest.parquet` from stage 1:
```powershell
.\.venv\Scripts\python.exe scripts\reproduce_base.py --manifest data/manifest.parquet
```
The numbers in `RESULTS.md` for this test came from a partial manifest, so a run on the final data
picks different photos and gives different values.

## Rules used for the evaluation
- Splits are by source photo, with one id per photo across the datasets (`is_mlph/data/sources.py`).
- Thresholds come from SAGI-D validation benign pairs (1% FPR) and stay fixed for every test set.
- 95% intervals resample whole source photos (bootstrap).
- "Sharpness only" is a baseline. If the hash does not clearly beat it, the result does not show that the
  hash detects the edit itself.

## LIMITATIONS
- **Own images:** the 43 originals and 172 inpaintings were not found, so the mid-sem results are not
  reproduced. The base-paper style test uses SAGI-D training photos instead.
- **Hardware:** CPU only. The backbone is DINOv2 ViT-S at 224x224, and all datasets are capped subsets.
- **Labels:** CLIP scores are not human labels. Ambiguous edits are left out of training and the main tables,
  which can make the test easier than real use. Many of those viewed were real edits. 64.6% of the
  TGIF2 edits are ambiguous. `all_edits.csv` reports them separately and with all real edits. VAE copies are a narrow kind of harmless regeneration, and they can change
  fine details such as small text.
- **Masks:** fully regenerated SAGI-D edits also change pixels outside the mask. Their mask shows the
  intended edit and not every changed pixel, which affects the localization results.
- **Failed edits:** edits whose masked area is simply black are removed with a pixel rule (see
  `DECISIONS.md`). Other kinds of failed edits are not removed. VAE copies are not checked by this rule.
- **Shortcuts:** edits can differ from benign copies in size and sharpness. This is measured and reduced,
  but not removed. MagicBrush turn 1 may also contain a watermark cue.
- **Attacker:** the main test picks from existing edits (SAGI-D N is at most 4, TGIF2 at most 9 per
  photo). Only the small Phase 8 test makes new ones. The base paper aimed for 16 variants per image. Many SAGI-D photos have one edit,
  so there is nothing to choose from.
- **White-box:** only Variant A (PGD on pixels at 224x224, at most 30 images) is included. Variant B,
  which optimises diffusion latents through the decoder, is not feasible on this CPU and is future work.
- **Generators:** OpenSDI and TGIF2 contain only FLUX edits here. Results on them do not show how well the
  method works across generators in general.
- **Baselines:** NeuralHash is not available, because no legitimate model files were provided.
  MADPHash-lite is a reduced reimplementation from a short description. The original paper and code
  were not checked, its settings are not tuned, and it stores 2048 bits. It says nothing about the
  published MADPHash. The PhotoDNA baseline is an approximation and not Microsoft's algorithm. ISCC follows the base paper's description and is not `iscc-core`.
- **Object branch:** it uses token clusters for every image. MobileSAM was not used, so there is no
  comparison with SAM masks.
- **DISC21:** the licence is not verified. See `data/DATASETS.md`.
- **Optional diffusion attacker (Phase 8):** run on 60 SAGI-D test photos that were already used in the
  main test, with 196 semantic edits from 58 photos. It reuses real masks (mostly large) and prompts,
  does not steer the generation, has no new unedited or harmless images, and does not include
  MADPHash-lite. On the hardest edits, IS-MLPH misses as many photos as DINOv2 CLS signs. See `RESULTS.md`.
