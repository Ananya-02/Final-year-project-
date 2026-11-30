# Tasks

## Phase 0: setup, reproduction, data audit (in progress)
- [x] Python, Git, .venv, packages, repository layout
- [x] SAGI-D access check and 20-edit smoke test
- [x] Downloader and its offline tests written
- [ ] SAGI-D capped download complete (check `logs/sagid_download.log`)
- [x] Classical baselines and their tests written (Blockhash, rHash, ISCC, PhotoDNA approximation, PDQ)
- [x] OpenSDI: numeric check of the 427 shared ids (423 usable pairs)
- [x] OpenSDI: looked at the contact sheet `outputs/checks/opensdi_pairs.jpg` (8 pairs)
- [x] MagicBrush test split (1,053 rows), mask format found (transparent = edited)
- [x] Photo overlap check across SAGI-D and MagicBrush, manifest builder and leakage tests written
- [x] Partial manifest (`data/manifest_partial.parquet`)
- [ ] TGIF/TGIF2 capped stream
- [ ] DISC21 source, or a recorded fallback
- [x] `size_match` benign variant; size and sharpness control on the partial manifest
- [ ] Repeat the control on the final manifest; content alignment check
- [ ] Final manifest (`data/manifest.parquet`), after the SAGI-D download finishes
- [ ] JPEG and crop distance tables. The own set is missing, so any other images used must be named.
- [ ] `run.ps1`, `data/DATASETS.md`, `RESULTS.md`, first git commit

## Later phases (not started)
- [ ] Phase 1: feature, object and CLIP caches (the 20-image DINOv2 smoke test is done)
- [ ] Phase 2: model (code and tests are done; CPU training speed is not measured yet)
- [ ] Phase 3: training
- [ ] Phase 4: remaining baselines
- [ ] Phase 5: evaluation
- [ ] Phase 6: ablations
- [ ] Phase 7: reporting
- [ ] Phase 8 (optional): CPU diffusion attacker
