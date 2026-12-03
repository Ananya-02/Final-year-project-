# IS-MLPH: what is new, and how it compares with related work

This document places the IS-MLPH project among published work. It answers three questions in simple words:

- What is the project trying to do that others have not done?
- Which published works are similar, and how exactly do they differ?
- What can honestly be claimed as novel, and what cannot?

**How this was made.** The literature search was done on 3 December 2026 with web searches. For several papers only
the abstract, the publisher page or a summary could be read, not the full text. Those papers are marked
**(abstract only)**. A statement such as "it does not localize" is then based on the abstract and should be
checked in the full paper before it goes into the thesis. All IS-MLPH numbers come from this project's measured
results (`RESULTS.md`, `outputs/v3/final_new/`). Nothing is estimated.

---

# 1. The project in one paragraph

IS-MLPH turns every image into a short binary code: 640 bits, or 2,048 bits for the large version. The code has a
global part and a part for each cell of a grid. Only the code of the original image is stored. When a copy turns up
later, its code is computed, and a small trained "head" compares the **two codes only**. It never sees the photos.
The head answers three things:

- **Was the picture changed in a meaningful way** (an object added, removed or replaced), or only in a harmless way?
- **If it was harmless, which kind:** an ordinary change (JPEG, resize, crop, blur) or a **harmless AI re-drawing**
  of the same content?
- **Where is the change?** It gives a map of edited cells.

The work starts from the finding of Steinebach and Yannikos (ARES 2025) that classic perceptual hashes miss
AI inpainting but over-react to cropping. They end with a call for "semantically aware image hashing solutions".
IS-MLPH is an attempt to build and measure such a hash.

# 2. The research field in simple words

Several research areas meet in this project. Each one solves part of the problem.

| Area | What it does | Example works | What it lacks for our problem |
|---|---|---|---|
| Classic perceptual hashing | One short code per image. It survives JPEG and resizing | pHash, Blockhash, PDQ, PhotoDNA, ISCC | Misses small local AI edits; no location |
| Authentication hashing with localization (older) | Hand-made global and local features, so the hash can point to a tampered block | Roy & Sun 2007; Zhao et al. 2013 | Built for classic tampering (copy-paste, splicing), not for AI edits; not learned |
| Deep (learned) perceptual hashing | A neural network makes the code | NeuralHash, OSCAR-Net, DINOHash, MADPHash | Mostly one global code; mostly no localization |
| Reference-based image comparison | Finds the original in a database, then compares the **pixels** of both images to locate edits | Deep Image Comparator, SImProv (Adobe/Surrey) | Needs the original image at check time |
| Proactive watermarking | Hides a signal in the image *before* sharing. Damage to the signal shows where it was edited | EditGuard, Watermark Anything, OmniGuard | The image must be watermarked in advance; it is changed |
| Passive forensics | Looks at **one** image only and asks "was any part of this AI-made?" | TruFor, IID-Net, FragFake VLMs, SAGI detectors | No reference, so it cannot say what changed compared with the original. It also tends to flag harmless AI re-drawing |
| Laundering studies | Shows that passing a real photo through an AI autoencoder makes it look "synthetic" | Mandelli et al. 2024 | A detection study on single images, not a hash |

IS-MLPH sits between **perceptual hashing** (store only a small code) and **reference-based comparison** (say what
changed and where). That position is the source of its novelty.

---

# 3. The closest works, one by one

## 3.1 Robust Hashing Meets Inpainting (Steinebach & Yannikos, ARES 2025): the base paper

- **What it does:** it tests Blockhash, rHash, ISCC and PhotoDNA against AI inpainting. It shows that these hashes
  miss inpainting edits but react strongly to harmless cropping. It warns of risks for hash-based content detection,
  for example in CSAM scanning, and calls for semantically aware hashing.
- **How IS-MLPH differs:** the base paper **measures the problem**, and IS-MLPH **builds a solution and measures
  it**. On the new tests, classic hashes catch few edits at the same 1% false-alarm target: PDQ 0.050, rHash 0.088,
  Blockhash 0.111, ISCC 0.167, PhotoDNA approximation 0.342. IS-MLPH catches 0.718 (640 bits) and 0.897 (2,048 bits).
- **Same as IS-MLPH:** the problem statement and the kinds of hash tested.

## 3.2 OSCAR-Net (Nguyen, Bui, Swaminathan & Collomosse, ICCV 2021): the most similar idea

- **What it does:** it builds a learned 64-bit hash from an object-centric scene graph. The objects in the image
  are the nodes, and their relations are the edges, with three streams (global, objects, relations). It is trained
  with contrastive learning so that the hash ignores benign changes but changes when small, important details are
  manipulated. The manipulations were Photoshop edits.
- **Very similar:** the goal, "invariant to benign changes, sensitive to small semantic manipulations", and the
  multi-level (global plus object) idea. Your mid-sem diagram with global, object and local levels is close in
  spirit to OSCAR-Net.
- **How IS-MLPH differs:**
  - OSCAR-Net gives **one global code** and does not localize the edit. IS-MLPH stores a code per grid cell and
    gives an **edit map from the two codes**.
  - OSCAR-Net was built for retrieval and attribution (find the original). IS-MLPH makes a **decision with three
    answers**, including "harmless AI copy".
  - OSCAR-Net was tested on **Photoshop** edits from before diffusion models. IS-MLPH is tested on modern AI editors
    (Gemini-IG, GoT, Step1X-Edit, Flux, DALL-E 2 and several inpainting models).
  - OSCAR-Net needs an object detector. IS-MLPH v3 replaced fixed objects with learned neighbour mixing between
    cells.
- **Not compared experimentally.** This is worth saying in the thesis.

## 3.3 MADPHash (Xiong, Yu & Wu, ACM Multimedia 2025) (abstract only)

- **What it does:** a deep perceptual hash that uses "feature consistency" to become more sensitive to subtle
  manipulations in small regions, which existing hashes miss.
- **Very similar:** the same goal of making a perceptual hash sensitive to small local manipulations. This is the
  **closest recent competitor**.
- **How IS-MLPH differs (based on the abstract):** no localization map from the hashes and no harmless-AI-copy class
  are mentioned. **Check this in the full paper.**
- **Important honesty point:** the "MADPHash-lite" in this project is **our own reduced re-implementation** from a
  short description. It is not the published method. IS-MLPH v3 beats MADPHash-lite in the main setup (TPR 0.897 /
  0.718 against 0.304). But this says **nothing about the real MADPHash**. In the setup with only v2's kinds of benign
  change, MADPHash-lite reaches the 640-bit v3 head on TPR (0.745 against 0.743). It does so only by flagging 0.333 of
  harmless AI copies, against 0.064 for v3 small.

## 3.4 Deep Image Comparator (CVPRW 2021) and SImProv (Black, Bui, Collomosse et al., 2022/2023)

- **What they do:** first, a search finds the original image in a trusted database, using robust descriptors that
  work like a hash. Then a network compares the **pixels** of the query and the original and draws a heatmap of the
  manipulated areas. It ignores benign changes such as recompression, padding and warping, thanks to a learned
  warping module. SImProv was tested at the scale of 100 million images.
- **Very similar:** the output. Both detect an edit, locate it on a map and ignore benign changes, and both use a
  reference.
- **How IS-MLPH differs:** these methods need the **original image itself** at check time. IS-MLPH needs **only two
  stored codes** of 80 or 256 bytes. The original image can be deleted, which matters for privacy and storage.
  SImProv uses its hash only to *find* the original. IS-MLPH *decides and localizes from the hashes*. They also do not
  have a harmless-AI-copy class.

## 3.5 DINOHash (Singhi et al., arXiv 2025; ICML 2025 workshop)

- **What it does:** a perceptual hash built from DINOv2 features (PCA, then binarized), with adversarial training,
  for provenance of AI-generated images. The authors report a 12% gain in average bit accuracy over watermarking and
  hashing methods. Public models exist (96 bits for ViT-S/14, 512 bits for ViT-B/14).
- **Same as IS-MLPH:** the backbone. Both use DINOv2, so **"a DINOv2-based hash" is not new by itself**.
- **How IS-MLPH differs:** DINOHash aims to be **robust**: the same code after any change, including edits. IS-MLPH
  aims to be **edit-sensitive**: a different answer when the meaning changes, plus localization and three classes.
  DINOHash also has adversarial training, which IS-MLPH lacks. IS-MLPH's planned defence failed its test, and white-box
  attacks hide almost every edit.
- **Not compared experimentally.** Because its models are public, DINOHash would be a strong extra baseline in
  future work.

## 3.6 Older authentication hashes with localization (Roy & Sun, ICIP 2007; Zhao et al., IEEE TIFS 2013)

- **What they do:** hand-made features. Zhao et al. use Zernike moments for the global part and texture of salient
  regions for the local part. The hash can both detect and **locate** tampering by comparing hashes.
- **Same as IS-MLPH:** the idea of a global plus a local hash that allows localization from hashes. **This idea is
  old (2007 to 2013), so do not claim it as new.**
- **How IS-MLPH differs:** it is learned end to end, it targets modern AI edits rather than classic splicing and
  copy-paste, and it separates harmless AI re-drawing from real edits. It is also measured at a fixed false-alarm
  target on new datasets and editors.

## 3.7 SmartHash (Samanta & Jain, CIKM 2024) (abstract only)

- A perceptual hash for tampering detection and authentication, designed for real systems (eWitness). It is
  described as DCT-based. No localization map and no AI-specific classes are mentioned in what could be read.

## 3.8 NeuralHash and attacks on deep hashes (Struppek et al., FAccT 2022)

- Shows that Apple's deep perceptual hash can be fooled by small, gradient-made image changes or by simple
  transformations.
- **Relation to IS-MLPH:** the same weakness was **measured** in this project. After a change of at most 2/255 per
  pixel, v3 large catches 1 of 26 edits it caught before, and v3 small 0 of 19. IS-MLPH does **not** solve this. It
  confirms the known problem for a new kind of hash.

## 3.9 Proactive watermarking: EditGuard (CVPR 2024), Watermark Anything (ICLR 2025), OmniGuard (CVPR 2025)

- **What they do:** an invisible watermark is embedded before the image is shared. Later, the damaged parts of the
  watermark show where the image was edited. EditGuard reports over 95% localization precision.
- **How IS-MLPH differs:** watermarking is **proactive**. It must be embedded in advance and it changes the image.
  IS-MLPH is **passive**: it works on any image whose hash was stored, without changing it. Watermarks also give no
  protection for images shared before watermarking existed. The two approaches complement each other.

## 3.10 Passive AI-edit forensics: TruFor, IID-Net, FragFake (VLMs), SAGI-D detectors

- **What they do:** look at a **single** image and find regions that look AI-generated. FragFake (2025) tests whether
  vision-language models can find fine-grained AI edits. SAGI-D (ICCV 2025) is a large inpainting dataset for
  training such detectors.
- **How IS-MLPH differs:**
  - They answer "**is any part of this AI-made?**". IS-MLPH answers "**what changed compared with the original I
    know?**".
  - A forensic detector may flag a harmless AI re-drawing of a real photo as fake. IS-MLPH has a class for exactly
    that case.
  - They need the full image at check time. IS-MLPH needs only the codes.
- **Note:** IS-MLPH **uses** SAGI-D, FragFake and HumanEdit as data. It does not compete with them as datasets.

## 3.11 Image laundering (Mandelli, Bestagini & Tubaro, 2024)

- Shows that passing a real photo through a Stable Diffusion autoencoder makes forensic detectors call it synthetic.
  It proposes a two-stage detector for real, laundered and fully synthetic images.
- **Relation to IS-MLPH:** this is the same "harmless AI re-drawing" that IS-MLPH treats as a separate class. They
  study it for **single-image forensics**. IS-MLPH handles it **inside a hash comparison**, so that such copies are
  neither treated as a semantic edit nor ignored.

## 3.12 C2PA soft bindings and TrustMark

- In the Content Credentials standard, a perceptual fingerprint or watermark ("soft binding") is used to find a lost
  provenance record again. Matches are uncertain and can be attacked.
- **Relation to IS-MLPH:** an edit-aware hash such as IS-MLPH could serve as a soft binding that also says *whether
  and where* the image was changed since it was registered. This is a possible application, not something tested.

---

# 4. Side-by-side comparison

Legend: **yes** / **no** / **partly**. (A) means the entry is based on the abstract only.

| Work | Stores only a short code | Deep model | Edit-sensitive (not just robust) | Locates the edit | Locates from the codes alone | Harmless-AI-copy class | Tested on modern AI editors | Fixed false-alarm comparison |
|---|---|---|---|---|---|---|---|---|
| pHash, PDQ, PhotoDNA, ISCC | yes | no | no | no | no | no | partly (base paper) | partly |
| Roy & Sun 2007; Zhao 2013 | yes | no | yes | yes | yes | no | no | no |
| NeuralHash | yes | yes | no | no | no | no | no | no |
| OSCAR-Net 2021 | yes | yes | yes | no | no | no | no (Photoshop) | partly |
| Deep Image Comparator / SImProv | partly (for search) | yes | yes | yes | **no** (needs the original pixels) | no | no | partly |
| DINOHash 2025 | yes | yes | no (robust by design) | no | no | no | partly (provenance) | partly |
| SmartHash 2024 (A) | yes | no | yes | unclear | unclear | no | unclear | unclear |
| MADPHash 2025 (A) | yes | yes | yes | not mentioned | not mentioned | not mentioned | unclear | unclear |
| EditGuard / WAM (watermarks) | no (changes the image) | yes | yes | yes | no | no | yes | partly |
| TruFor, IID-Net, VLM forensics | no (single image) | yes | n/a | yes | no | no | yes | partly |
| Mandelli 2024 (laundering) | no (single image) | yes | n/a | no | no | yes (as forensics) | yes | partly |
| **IS-MLPH (this project)** | **yes (640 / 2,048 bits)** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes (5 unseen editors)** | **yes (1% FPR, frozen)** |

**How to read it:** every single column has some earlier work with a "yes". The novelty is **not one column but
the combination** in the last row. No work found in this search ticks all of them.

---

# 5. So, what is the novelty?

## 5.1 What can be claimed (carefully worded)

**Main claim.** *To the best of our literature search, IS-MLPH is the first learned perceptual hash that, from two
stored compact hashes alone, both detects AI-generated semantic edits and localizes them. It also separates them
from ordinary changes and from harmless AI re-generations. It was evaluated at a fixed false-alarm rate on editors
unseen in training.*

The four parts of this claim:

- **Novelty 1: Edit localization from hashes alone, for AI edits.** Earlier learned hashes (OSCAR-Net, NeuralHash,
  DINOHash, MADPHash according to its abstract) give one global code without a map. Earlier localizing systems
  (Deep Image Comparator, SImProv) need the original image's pixels, and watermarks must be embedded in advance.
  Older hand-made hashes localized only classic tampering. IS-MLPH gives a map from two codes of 80 or 256 bytes.
  Measured: IoU 0.483 (640 bits) and 0.599 (2,048 bits), against 0.129 for v2.
- **Novelty 2: Three-way decision at the hash level.** No hashing work found separates "harmless AI re-drawing" from
  "semantic edit" and from ordinary changes. Laundering work does this only for single-image forensics. Measured:
  macro-F1 0.795 / 0.899 against 0.548 for v2, with harmless copies named correctly 0.824 / 0.833 of the time.
- **Novelty 3: A direct, measured answer to the base paper's call.** The base paper asked for semantically aware hashing
  that withstands generative edits. IS-MLPH builds one and measures it against the same classic hashes, at the same 1%
  false-alarm target, on new photos and five AI editors that were never in training. TPR there is 0.813 to 0.949
  across editors for v3 large.
- **Novelty 4 (methodological): a strict, honest evaluation protocol.** The protocol has these parts:
  - the design is frozen before testing, and the code enforces the lock
  - every method gets a threshold for the same false-alarm target
  - a "sharpness only" shortcut check (TPR 0.004), so the model is not just detecting blur or sharpness
  - paired bootstrap intervals over photos
  - three seeds
  - a white-box attack
  - negative results reported as well

  This is a contribution to how such hashes should be tested, but it is a weaker kind of novelty than a new method.

## 5.2 What is NOT new, and should not be claimed as new

- **A DINOv2-based perceptual hash.** DINOHash (2025) already does this.
- **A global plus local (multi-level) hash.** Zhao et al. (2013) and others already combined global and local hash
  parts. OSCAR-Net (2021) used global plus object levels.
- **Hashes that ignore benign changes but react to manipulation.** OSCAR-Net and MADPHash have the same goal.
- **Localizing edits against a reference.** Deep Image Comparator and SImProv already do this, with the original
  pixels.
- **Robustness to attacks.** IS-MLPH is **not** robust. A white-box attack hides almost every edit, the same
  weakness that Struppek et al. showed for NeuralHash.
- **A better hash code by itself.** The v3 hash code alone is not better than v2's (TPR 0.403 / 0.415 against 0.406).
  The gain comes from the learned comparison of two codes.

## 5.3 Risks to the novelty claim

- **MADPHash and SmartHash full texts were not read.** If MADPHash also outputs a localization map from its hashes,
  Novelty 1 becomes weaker. **Read the MADPHash paper (ACM MM 2025, DOI 10.1145/3746027.3755264) before the final
  report.**
- **The search was not exhaustive.** Papers published very recently, or in Chinese-language venues, may be missing.
  Always write "to the best of our knowledge".
- **No experimental comparison** with OSCAR-Net, DINOHash, the real MADPHash, the Deep Image Comparator or NeuralHash.
  Reviewers may ask for one. DINOHash has public models, so it is the easiest to add later, as a clearly labelled
  post-hoc comparison.

# 6. Is the project too similar to any one paper?

No. Two papers are close and must be cited and discussed:

- **OSCAR-Net** has the same motivation and a multi-level design, but no localization, no harmless-AI-copy class and
  no modern AI editors.
- **MADPHash** has the same motivation (sensitivity to subtle local manipulations) and is recent. Its abstract does
  not mention localization or the three classes, but its full text must be checked.

The **Deep Image Comparator and SImProv** produce the most similar output (detect, localize, ignore benign
changes). They need the original image, and IS-MLPH does not.

---

# 7. How to say it in the report and the viva

**One-sentence novelty:**

"Existing perceptual hashes either ignore local AI edits or only say 'different'. Systems that localize edits
need the original image or a watermark. IS-MLPH localizes AI edits and separates them from harmless AI
re-generations using only two stored compact hashes."

**If asked "Isn't this just DINOHash / OSCAR-Net?":**

"DINOHash is built to be robust, so it gives the same code even after edits. Ours is built to be edit-sensitive and
to locate the edit. OSCAR-Net shares our goal but gives one global code without localization, and it was tested on
Photoshop edits. We add a cell-level code, a map from the codes, a harmless-AI-copy class, and tests on modern AI
editors."

**If asked "Why not just compare the images, like the Adobe comparator?":**

"Our setting stores only an 80-byte (or 256-byte) code, not the photo. That matters for privacy, for example in
content-scanning systems where the original cannot be kept, and for storage."

**If asked "What doesn't work?":**

"Very small and colour-only edits are still hard. A white-box attacker can hide edits. And the gain comes from the
learned comparison, not from a better hash code by itself."

# 8. Recommended next steps for the literature part

- Read the full texts of **MADPHash**, **SmartHash** and **OSCAR-Net**, and update Sections 3.3, 3.7 and 4 if needed.
- Cite the datasets used: SAGI-D (ICCV 2025), FragFake (arXiv 2505.15644), HumanEdit (arXiv 2412.04280, CVPRW 2025),
  plus PIPE, UltraEdit, MagicBrush, OpenSDI and TGIF2 from the v2 work.
- Optionally, add DINOHash as a **post-hoc** baseline on test photos that have not been evaluated, labelled clearly.

# 9. Sources

- Steinebach, Yannikos. Robust Hashing Meets Inpainting. ARES 2025 Workshops, LNCS. https://link.springer.com/chapter/10.1007/978-3-032-00635-6_15 and https://publica.fraunhofer.de/handle/publica/490711
- Nguyen, Bui, Swaminathan, Collomosse. OSCAR-Net: Object-centric Scene Graph Attention for Image Attribution. ICCV 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Nguyen_OSCAR-Net_Object-Centric_Scene_Graph_Attention_for_Image_Attribution_ICCV_2021_paper.html and https://arxiv.org/abs/2108.03541
- Xiong, Yu, Wu. MADPHash: Manipulation-Aware Deep Perceptual Hashing using Feature Consistency. ACM MM 2025. https://dl.acm.org/doi/abs/10.1145/3746027.3755264
- Black, Bui, Jin, Swaminathan, Collomosse. Deep Image Comparator: Learning to Visualize Editorial Change. CVPR Workshops 2021. https://openaccess.thecvf.com/content/CVPR2021W/WMF/html/Black_Deep_Image_Comparator_Learning_To_Visualize_Editorial_Change_CVPRW_2021_paper.html
- Black, Bui, Jenni, Zhang, Swaminathan, Collomosse. SImProv: Scalable Image Provenance Framework for Robust Content Attribution. arXiv 2206.14245. https://arxiv.org/abs/2206.14245
- Singhi et al. Provenance Detection for AI-Generated Images: Combining Perceptual Hashing, Homomorphic Encryption, and AI Detection Models (DINOHash). arXiv 2503.11195. https://arxiv.org/abs/2503.11195 and https://icml.cc/virtual/2025/48181
- Samanta, Jain. SmartHash: Perceptual Hashing for Image Tampering Detection and Authentication. CIKM 2024. https://dl.acm.org/doi/pdf/10.1145/3627673.3679827
- Struppek, Hintersdorf, Neider, Kersting. Learning to Break Deep Perceptual Hashing: The Use Case NeuralHash. FAccT 2022. https://arxiv.org/abs/2111.06628
- Assessing the Adversarial Security of Practical Perceptual Hashing Algorithms (PhotoDNA, PDQ, NeuralHash). arXiv 2406.00918. https://arxiv.org/pdf/2406.00918
- Zhao et al. Robust hashing for image authentication using Zernike moments and local features. IEEE TIFS 2013 (seen through secondary sources). Roy, Sun. Robust hash for detecting and localizing image tampering. ICIP 2007. https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICIP-2007/pdfs/0600117.pdf
- Zhang et al. EditGuard: Versatile Image Watermarking for Tamper Localization and Copyright Protection. CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_EditGuard_Versatile_Image_Watermarking_for_Tamper_Localization_and_Copyright_Protection_CVPR_2024_paper.html
- Sander, Fernandez et al. Watermark Anything with Localized Messages. ICLR 2025. https://arxiv.org/abs/2411.07231
- OmniGuard: Hybrid Manipulation Localization via Augmented Versatile Deep Image Watermarking. arXiv 2412.01615. https://arxiv.org/abs/2412.01615v3
- Mandelli, Bestagini, Tubaro. When Synthetic Traces Hide Real Content: Analysis of Stable Diffusion Image Laundering. arXiv 2407.10736. https://arxiv.org/abs/2407.10736
- Giakoumoglou et al. SAGI: Semantically Aligned and Uncertainty Guided AI Image Inpainting (SAGI-D). ICCV 2025. https://openaccess.thecvf.com/content/ICCV2025/html/Giakoumoglou_SAGI_Semantically_Aligned_and_Uncertainty_Guided_AI_Image_Inpainting_ICCV_2025_paper.html
- Sun et al. FragFake / Can VLMs Detect and Localize Fine-Grained AI-Edited Images? arXiv 2505.15644. https://arxiv.org/abs/2505.15644
- Bai et al. HumanEdit: A High-Quality Human-Rewarded Dataset for Instruction-based Image Editing. arXiv 2412.04280. https://arxiv.org/abs/2412.04280
- COCO-Inpaint benchmark (inpainting detection and localization). arXiv 2504.18361. https://arxiv.org/html/2504.18361v1
- C2PA Implementation Guidance (soft bindings). https://c2pa.org/specifications/specifications/1.4/guidance/Guidance.html and Adobe soft-binding API (TrustMark). https://developer.adobe.com/cai-soft-binding-api
