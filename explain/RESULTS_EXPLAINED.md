# IS-MLPH: the results explained from the beginning

This guide is for someone who is new to image hashing and AI image editing. It explains what the project
measures, what every number means and how to read the results, using pictures and numbers from this project's
own folders. It covers v2 (the version built after the mid-semester proposal) and v3 (the improved, final
version).

Every number here was measured and comes from a saved result file. The files are named in each section.
Nothing is estimated. The example pictures were chosen by hand from the new test sets, and none of them shows a child.

## How to use this guide

- **Sections 1 to 4** explain the problem, the method and the words used.
- **Section 5** follows one photo (a street where cars were removed) through the whole system.
- **Section 6** goes through every result, with charts.
- **Section 7** shows more examples, including failures.
- **Sections 8 and 9** give the honest limits and short sentences you can say in a presentation.
- **Section 10** shows where each thing lives in the project folder.

---

# 1. The problem in one example

Someone has an old picture postcard of a street with two parked cars. With an AI editing tool, they remove the cars.
The street, the buildings and the sky stay the same. Only a small area changes, but the meaning of the picture has
changed: the cars were there, and now they are not.

We want a system that:

- notices that the two pictures differ in a **meaningful** way (a semantic edit)
- does **not** raise an alarm when the picture was only saved as JPEG, resized, cropped a little or blurred
  (a benign change)
- does **not** raise an alarm when an AI tool only re-drew the picture without changing its content
  (a harmless AI copy)
- shows **where** the change happened (localization)
- keeps working on photos and editing tools it never saw in training

![The real example from the HumanEdit test set. Top row: the original postcard, the AI edit that removed the two cars, and the true edited area (white). Bottom row: the edit maps of v2, v3 small and v3 large. Only v3 finds the edit.](figures/ex_car_removed.png)

The picture above is a real test item from this project (HumanEdit, edit type "Remove", made by DALL-E 2).
The edited area covers 6.0% of the image. Section 5 explains every part of this picture.

# 2. The basic ideas

## 2.1 What is a hash?

A **hash** is a short code that stands for a picture, like a fingerprint. In this project it is a list of
bits (0s and 1s). v2 and v3 small use 640 bits, and v3 large uses 2,048 bits. 640 bits are only 80 bytes, which
is much smaller than the photo.

A **perceptual hash** should give almost the same code for pictures that *look* the same:

| What happened to the picture | What the hash should do |
|---|---|
| Nothing (the original) | the stored reference code |
| JPEG saving, resizing, small crop, blur | almost the same code |
| An object was removed, added or replaced | a clearly different code |

The idea is that you **store only the hash** of the original. Later, when a copy of the picture turns up, you
compute its hash and compare the two codes. You do not need to keep the original photo.

## 2.2 Comparing two hashes: Hamming distance

The **Hamming distance** is the share of bits that differ between two codes. 0 means identical and 0.5 means
unrelated. Old hashes such as pHash, Blockhash, PDQ and PhotoDNA give **one** code for the whole image. If a small
car disappears, most of the image is unchanged, so the distance stays small and the edit is missed. The base
paper ("Robust Hashing Meets Inpainting") showed this weakness, and it is the problem this project addresses.

## 2.3 The project's answer: a multi-level hash

IS-MLPH (Inpainting-Sensitive Multi-Level Perceptual Hashing) makes a hash with two levels:

- a **global part** for the whole image (128 bits in v2 and v3 small, 256 bits in v3 large)
- a **local part**: the image is cut into a grid of cells, and each cell gets its own few bits (8x8 cells with
  8 bits each in v2 and v3 small, 16x16 cells with 7 bits each in v3 large)

If the cars disappear, the global part hardly changes, but the cells where the cars were change clearly.
That is why a local edit can be seen, and why the system can say *where* it happened.

The features come from **DINOv2**, a neural network trained by Meta that turns an image into a grid of
"patch features". The project does not retrain DINOv2. It trains only a small network on top that turns these
features into bits.

## 2.4 The head: a small judge that looks at two hashes

After hashing, a small network called the **head** compares the two hashes (stored and new). It never sees the
photos. It gives two outputs:

- **a score and a class:** how likely it is that the picture was semantically edited, and a three-way answer:
  *benign*, *harmless AI copy* or *semantic edit*
- **an edit map:** for each cell, how likely it is that this cell was edited

In the project code, the hash network is `HashNet` and the head is `Head`, both in `is_mlph_v3/model.py`.
The comment at the top of `Head` says: "Two hashes in; class scores and an edit map out. It never sees pixels or
features."

## 2.5 The threshold: when do we say "edit"?

The head gives a number (a score). We need a **threshold**: above it we say "edit", below it "no edit". The
threshold is chosen on **validation** photos, which are separate from the training and test photos. It is set so
that at most **1% of unedited validation copies** are wrongly flagged. The same threshold is then used, unchanged,
on all test sets. The thresholds are saved in `configs_v3/frozen.json` (key `cuts`).

---

# 3. v2 and v3 in short

| | v2 (built after mid-sem) | v3 small | v3 large |
|---|---|---|---|
| DINOv2 input size | 224 x 224 px | 448 x 448 px | 448 x 448 px |
| Grid of cells | 8 x 8 | 8 x 8 | 16 x 16 |
| Bits | 640 (128 + 64 x 8) | 640 (128 + 64 x 8) | 2,048 (256 + 256 x 7) |
| Cells see their neighbours | no (token clusters) | yes (small convolution) | yes |
| Head sees | how many bits differ per cell | *which* bits differ per cell | *which* bits differ |
| Training data | SAGI-D | SAGI-D, PIPE, UltraEdit, made-up edits | same as v3 small |
| Seeds (training repeats) | 1 | 3 | 3 |

**Why v3:** testing v2 showed five weak points. It missed small edits, located edits badly, often mixed up
harmless AI copies with ordinary copies, did worse on new datasets, and could be fooled by attacks. Each v3
change aims at one of these (see `docs_v3/DIAGNOSIS.md`).

**How v3 was chosen fairly:**

- 19 candidate models were trained and compared on **validation data only**.
- A fixed rule for choosing among them was written down **before** training (`docs_v3/PLAN.md`).
- Then the design was **frozen**: committed to git on 2 December at 18:30 (tag `v3-frozen`), before any test image
  was scored.
- The test scripts check this lock themselves and refuse to run if the code has changed since then
  (`is_mlph_v3/frozen.py`).

**Why two v3 sizes:** v3 small has the same size as v2 (640 bits), so it gives the fairest comparison. v3 large
shows what more bits can do.

---

# 4. The words used in the results

Each test item is a **pair**: the stored original and a query image. The query is one of three kinds:

- **benign:** the original after an ordinary change (JPEG, WebP, resize, crop, blur, noise). 13 kinds in the new
  tests, each applied to all 1,592 photos.
- **harmless AI copy:** the original re-drawn by an AI image encoder-decoder (TAESD or the SDXL VAE), either the
  whole image or only one area. The content does not change.
- **semantic edit:** a real AI edit that adds, removes or replaces something.

## 4.1 Detection numbers

| Term | Meaning | Good value |
|---|---|---|
| **TPR** (true positive rate, also "recall" or "detection rate") | share of semantic edits that were flagged | high, near 1 |
| **FPR** (false positive rate, "false alarms") | share of benign copies that were wrongly flagged | low, near 0.01 |
| **Harmless-copy FPR** | share of harmless AI copies wrongly flagged as edits | low |
| **AUC** | chance that a random edit gets a higher score than a random benign copy, over all thresholds. It does not depend on the threshold | 1.0 is perfect, 0.5 is guessing |

TPR and FPR always go together. Any method can reach TPR 1.0 by flagging everything, so a TPR means something
only at a fixed FPR. That is why every method gets its own threshold for **the same 1% false-alarm target on
validation**.

## 4.2 Localization: IoU

**IoU (intersection over union)** measures how well the edit map matches the true edited area. Both are put on
the same 8x8 grid. Then IoU = (cells marked by both) / (cells marked by either). An IoU of 1.0 is a perfect
match, and 0 means no overlap. The cut-off that turns the map into marked cells is also fixed on validation data
(`map_cuts` in `configs_v3/frozen.json`).

## 4.3 The three-way answer: macro-F1

The head also names a class: benign, harmless AI copy or semantic edit. **Macro-F1** averages the F1 score of
the three classes. F1 balances "how many of my answers of this class were right" (precision) and "how many items
of this class I found" (recall). 1.0 is perfect.

## 4.4 How sure are we? 95% intervals

A number like **0.897 [0.885, 0.907]** means: the measured value is 0.897. If the test were repeated with other
photos of the same kind, the value would very likely (95%) fall between 0.885 and 0.907. The interval comes from
the **bootstrap**: the photos are resampled 1,000 times, keeping all versions of one photo together. When the
intervals of two methods do not overlap, the difference is clear.

**Paired differences** are computed for every pair of methods on the same photos. They are marked "better" only
when the whole 95% interval of the difference is above 0.

## 4.5 Seeds

A **seed** fixes the random choices of training. Training the same model with seeds 2522, 11 and 77 shows how much
results change by chance alone. The reported v3 numbers are the **mean of three seeds**. On the new tests the three
seeds of v3 large have TPR between 0.893 and 0.905, and those of v3 small between 0.716 and 0.721
(`outputs/v3/final_new/seeds.csv`). So the differences between models are much larger than the noise.

## 4.6 Validation, test and post-hoc

- **Training data** teaches the model.
- **Validation data** picks settings and thresholds.
- **Test data** is used once, at the end, to measure.

If you look at test results and then change the method, the new result is **post-hoc** and less trustworthy.

- **New tests (the main results):** FragFake, HumanEdit and SAGI-D photos never used before. Scored only after the
  freeze.
- **Old tests:** v2's test sets (SAGI-D, MagicBrush, OpenSDI, TGIF2). v2's results on them were known before v3 was
  designed, so v3's numbers there are post-hoc.

## 4.7 The test sets

| New test set | Photos | Edits | Editing tools | Masks? |
|---|---|---|---|---|
| FragFake | 250 | 1,000 | Gemini-IG, GoT, Step1X-Edit, Flux (none of them in v3 training) | no |
| HumanEdit | 895 | 895 | DALL-E 2 (not in training) | yes |
| SAGI-D, unused photos | 447 | 500 | several inpainting models | yes |
| **Total** | **1,592** | **2,395** | | |

With all benign and harmless versions included, the new tests contain **25,283 images** from 1,592 photos
(`outputs/v3/final_new/about.json`).

---

# 5. One photo through the whole system: the street and its cars

This section follows the postcard from Section 1 (HumanEdit photo `6b2xPLPN6ag`). All numbers come from
`outputs/v3/final_new/scores.parquet`. The examples use seed 2522 of each v3 model and its own threshold.

## 5.1 The stored original and its copies

First, the original is hashed and the hash is stored. Then copies of it arrive. Some are harmless and one is
the real edit. For each copy, the new hash is compared with the stored one, and the head gives a score.

![The same postcard after ordinary changes, after a harmless AI re-drawing of the edited area, and after the real edit. Under each picture: the score of v2 and of v3 large, and whether it was flagged.](figures/ex_car_variants.png)

How to read the numbers under each picture:

- **v2** gives a score between 0 and 1. Its threshold is 0.79. Every copy, including the **real edit (0.02)**, is
  far below it, so v2 says "nothing happened" to all of them. **v2 misses the edit.**
- **v3 large** gives a log-odds score, where 0 means "50/50". Its threshold for this seed is 0.18.
  - The ordinary copies get scores from -6.87 to -1.90, all safely below the threshold.
  - The harmless AI copy of the edited area gets 0.11. That is just below 0.18, so it is not flagged, but it is a
    close call.
  - The real edit gets **14.30**, far above the threshold. **v3 finds the edit.**

## 5.2 Where was the edit? Reading the maps

Look again at the picture in Section 1. Its six panels are (top row, then bottom row):

- **original** and **edited (query):** the two images.
- **true edited area:** the editor's mask, white where the picture was changed. The system never sees it. It is
  used only for scoring.
- **v2 map, v3 small map, v3 large map:** each model's edit map, drawn over a grey copy of the query. Darker red
  means "more likely edited". Cells with a red outline are above the frozen map cut-off, so they are the cells the
  model says were edited.

| Model | Score (threshold) | Decision | Three-way answer | IoU |
|---|---|---|---|---|
| v2 | 0.02 (0.79) | missed | harmless AI copy | 0.00 |
| v3 small | 3.60 (0.33) | edit found | semantic edit | 0.67 |
| v3 large | 14.30 (0.18) | edit found | semantic edit | 0.75 |

v2 marks no cell. v3 small marks two coarse cells where the cars were. v3 large, with its finer 16x16 grid, marks
the area of both cars much more closely. This is the mid-sem goal in practice: *recognise the meaningful change,
ignore harmless changes, and show where it happened*.

---

# 6. The results, one by one

All charts in this section use the **new tests** (all three sets together) and the **main threshold setup**: each
method gets at most 1% false alarms on all benign validation copies. The numbers come from the CSV files in
`outputs/v3/final_new/`, and the full tables are in `outputs/v3/report_new.md`.

## 6.1 How many edits are caught?

![TPR of every method at the same false-alarm target. The bars show the measured value, and the black lines show the 95% interval. Hatched bars show the hash code alone, without the head.](figures/chart_tpr_methods.png)

What this shows (from `detection.csv`):

- **v3 large catches 0.897 [0.885, 0.907] of the edits, and v3 small catches 0.718 [0.700, 0.736].** The v2 hash
  catches 0.406 [0.383, 0.429]. At the same size (640 bits), v3 small catches about 1.8 times as many edits as
  v2.
- The old hashes catch much less: PhotoDNA approximation 0.342, ISCC 0.167, Blockhash 0.111, rHash 0.088, PDQ 0.050.
  This confirms the base paper's finding: global hashes miss most local AI edits.
- **Sharpness only** catches 0.004. This check matters. If edits were simply blurrier or sharper than benign
  copies, this simple measure would catch them, and a high score could come from that shortcut. Its near-zero TPR
  shows that the models are not detecting edits through image sharpness.
- **Important:** the hatched bars show that **the hash code alone did not improve** (v3 small hash 0.403 against
  v2 hash 0.406). The whole gain comes from the v3 **head**, which compares the two hashes in a smarter way. It
  still uses only the two hashes.

## 6.2 Do they raise false alarms?

![Share of benign copies wrongly flagged. The dashed line is the 1% target set on validation data.](figures/chart_fpr_methods.png)

All methods are close to the 1% target. v3 large and v3 small have **0.012** and v2 has **0.010**. v3 is slightly
above the target: thresholds fitted on validation photos do not transfer perfectly to new photos. So the large
gain in TPR does **not** come from simply flagging more images.

## 6.3 Scores: why one threshold can separate the groups

![How the scores of all test images are spread. Grey: benign copies. Green: harmless AI copies. Red: real edits. The dashed line is the threshold.](figures/chart_scores.png)

This chart shows *why* v3 works better.

- **v2 (left):** most real edits (red) get a score near 0, together with the benign copies. Only part of them reach
  the peak near 1. A threshold cannot separate the groups well.
- **v3 large (right):** benign and harmless copies sit at about -10 to -2, and most real edits sit far to the
  right, around 5 to 20. The threshold falls in the gap between them.

The **AUC** measures this separation over all thresholds: 0.981 for v3 large and 0.916 for v3 small, against 0.832
for the v2 head.

## 6.4 Small, medium and large edits

![TPR by the size of the edited area (HumanEdit and SAGI-D, where masks give the size).](figures/chart_tpr_by_size.png)

| Edit size | Edits | v3 large | v3 small | v2 head | v2 hash |
|---|---|---|---|---|---|
| small (under 3% of the image) | 229 | 0.608 | 0.314 | 0.048 | 0.057 |
| medium (3 to 15%) | 670 | 0.928 | 0.718 | 0.225 | 0.231 |
| large (over 15%) | 496 | 0.993 | 0.918 | 0.673 | 0.669 |

(from `tpr_by_size.csv`, main setup)

Small edits were v2's biggest weakness: it caught only about 1 in 20. v3 large catches about 6 in 10, and v3 small
about 3 in 10. This is **improved, but not solved**. A small edit fills only a part of one cell, so its signal is
weak. v3 large has more and smaller cells, which is why it does better here.

## 6.5 Finding the edited area (localization)

![Mean IoU between the predicted and the true edited cells, on an 8x8 grid, by edit size.](figures/chart_iou_by_size.png)

| | All edits | Small | Medium | Large |
|---|---|---|---|---|
| v3 large | 0.599 [0.586, 0.613] | 0.321 | 0.588 | 0.743 |
| v3 small | 0.483 [0.470, 0.497] | 0.249 | 0.459 | 0.623 |
| v2 | 0.129 [0.116, 0.144] | 0.001 | 0.055 | 0.288 |

(from `localization.csv`, 1,395 edits with masks)

v2 located only large edits, and those only partly. v3 locates medium edits about as well as v2 locates large ones.
On average, v3 small's IoU is about 3.7 times v2's.

## 6.6 Does it work on every test set?

![TPR in each new test set (v3: mean of three seeds; v2: its head).](figures/chart_tpr_by_set.png)

v3 is better on **all three** test sets. The largest gap is on HumanEdit (DALL-E 2 edits): 0.918 and 0.706
against 0.225 for the v2 head. The editing tools in FragFake and HumanEdit were never in v3's training data. For each
tool (`tpr_by_tool.csv`, v3 large / v3 small / v2 hash):

- Gemini-IG: 0.939 / 0.727 / 0.528
- GoT: 0.813 / 0.612 / 0.308
- Step1X-Edit: 0.949 / 0.789 / 0.564
- Flux: 0.879 / 0.719 / 0.492
- DALL-E 2: 0.918 / 0.706 / 0.227

So v3 also works on these unseen editors. Still, these are only five tools, which is not proof for every editor.

## 6.7 Which ordinary changes cause false alarms?

![False alarms for each kind of benign change. Each bar is out of 1,592 copies.](figures/chart_fpr_by_change.png)

Light changes (JPEG, WebP, half size) almost never cause a false alarm. The strong changes cause most of them:

- quarter size: 0.034 (v3 large), 0.027 (v3 small), 0.040 (v2)
- crop 30 px: 0.024 (v3 large)
- 25 lines cropped: 0.025 (v3 large)
- 50 lines cropped: 0.044 (v3 small)
- blur: about 0.02 to 0.03

Cropping moves the content relative to the grid of cells, so some cells look "changed". The glasses example in
Section 7.4 shows one such false alarm.

v2 has even fewer false alarms on the light changes (for example 0.000 against 0.002 for half size, and 0.001
against 0.007 for WebP). It also has fewer on the crops of 10 to 30 pixels, where v3 large has 0.008 to 0.025
against 0.002 to 0.012 for v2. v3 is more sensitive in general. That helps it catch edits, but it pays for it
with slightly more false alarms on crops.

## 6.8 Harmless AI copies

![Share of harmless AI copies wrongly flagged as edits, for each kind of AI copy.](figures/chart_harmless.png)

This is a mixed result, and it should be reported as one:

- **TAESD copy, whole image:** v2 flags 0.144, while v3 flags only 0.038 (large) and 0.027 (small). Much better.
- **TAESD copy of only one area:** v3 flags 0.135 (large) and 0.117 (small), but v2 only 0.009. **Worse.** This
  copy changes one area slightly, which looks a lot like a small edit to v3's sensitive cells.
- **SDXL VAE copies** (never seen in training): about 0.01 to 0.02 for all.

Overall, the share of harmless copies flagged is 0.060 for v3 large and 0.048 for v3 small, against 0.068 for the v2
head. The classical hashes flag almost none, because they are insensitive to all small changes, and that is also
why they miss the edits.

## 6.9 The three-way answer

![Share of each kind of image that got the right name, and the macro-F1.](figures/chart_classes.png)

(from `classes.csv`, all three sets)

| | v3 large | v3 small | v2 |
|---|---|---|---|
| benign copies named "benign" | 0.967 | 0.892 | 0.702 |
| harmless AI copies named "harmless" | 0.833 | 0.824 | 0.477 |
| real edits named "edit" | 0.895 | 0.725 | 0.478 |
| **macro-F1** | **0.899** | **0.795** | **0.548** |

v2 called 0.288 of the ordinary benign copies "harmless AI copy". v3 large does this for only 0.027. So v3 is
much better at telling the three situations apart, which was a core goal of the mid-sem proposal.

## 6.10 The attack test: can someone hide an edit on purpose?

![An attacker who knows the model changes each pixel by at most 2 or 8 out of 255, which is invisible to the eye, to lower the score. 30 edits were attacked.](figures/chart_whitebox.png)

This is a **white-box attack**: the attacker has the model and computes exactly which tiny pixel changes lower
the score (`outputs/v3/whitebox/final_new.csv`).

| Model | Edits caught before | After a 2/255 change | After an 8/255 change |
|---|---|---|---|
| v2 | 9 of 30 | 1 | 1 |
| v3 small | 19 of 30 | 0 | 0 |
| v3 large | 26 of 30 | 1 | 0 |

**No model resists this attack.** v3 catches more edits before the attack, but almost none after it. v3 has no
working defence. The planned defence (`feature_attack`) failed its validation test, so it was not used. Report this
plainly. It is a known open problem and future work.

## 6.11 The old tests (post-hoc, for completeness)

On v2's old test sets (21,373 images from 1,692 photos), v3 large catches 0.908 of the edits and v3 small 0.745,
against 0.437 for the v2 hash (`outputs/v3/final_old/`). Re-scoring v2 there reproduced its earlier published
numbers, which shows that the evaluation is consistent. These numbers are **post-hoc**, because v2's results on
these photos were known when v3 was designed. So the new tests above are the main evidence.

---

# 7. More examples from the test sets

The panels are read as in Section 5. The numbers under each map give the model's score and threshold, the decision,
the three-way answer and the IoU with the true area.

## 7.1 A medium edit: one apple less (HumanEdit, "Counting")

![The left apple was removed and replaced by a smudge (10% of the image).](figures/ex_apple.png)

- **v2:** score 0.01. It misses the edit and calls the image "benign".
- **v3 small:** score 9.21, edit found, IoU 0.50. Its 8x8 cells cover the area roughly.
- **v3 large:** score 14.90, edit found, IoU 1.00. Its 16x16 cells match the true area exactly at the 8x8 scoring
  level.

This is the typical case behind the HumanEdit result (v2 0.225, v3 large 0.918).

## 7.2 A small edit: a boat added to a bay (HumanEdit, "Add")

![A small boat (2.4% of the image) was added on the water.](figures/ex_boat_small.png)

- **v2:** score 0.01. It misses the edit.
- **v3 small:** score 1.63, above its threshold of 0.33. Edit found, IoU 1.00.
- **v3 large:** score 8.63, edit found. Its map points at the boat, but the IoU is 0.00.

Why 0.00, when the map is in the right place? IoU is scored on an 8x8 grid. The boat sits on the border between
two 8x8 cells. The true edited area is assigned to one of them, while v3 large's marked 16x16 cells fall into the
neighbouring one. For tiny edits, IoU on a coarse grid is very strict. This is one reason why IoU for small edits
(0.32) is lower than for large ones.

## 7.3 A large edit: a bus replaced (SAGI-D)

![The white bus was replaced by a red double-decker (76% of the image).](figures/ex_bus_large.png)

Large edits are easy for every model. v2 (score 1.00, IoU 0.78), v3 small (11.61, IoU 0.88) and v3 large
(13.74, IoU 0.94) all find it. v2 was already good at large edits, so v3's gain is in medium and small edits.

## 7.4 A failure, and two false alarms: the sunglasses (HumanEdit, "Replace")

![The dark green lenses were replaced by lighter grey ones (5% of the image). No model finds this edit.](figures/ex_glasses_missed.png)

**All three models miss this edit:** v2 0.03, v3 small -3.01, v3 large -3.33. All three call it a "harmless AI
copy". The shape of the glasses is the same, and only the lens colour and shade changed. DINOv2 features describe
*what* is in the image more than *exact colours*, so a change of colour or shade on the same object is hard for
these models.

![The same photo after ordinary changes and a harmless AI copy. v3 large flags the 30 px crop (a false alarm), and v2 flags the harmless AI copy (also a false alarm).](figures/ex_glasses_variants.png)

The same photo shows **one false alarm from each version**:

- **v3 large** flags the copy cropped by 30 pixels (score 0.71 > 0.18). Cropping shifts the content relative to the
  grid, so some cells look changed.
- **v2** flags the harmless TAESD copy of the whole image (score 0.97 > 0.79), while v3 large is safely below its
  threshold (-6.84).

## 7.5 A tiny edit that is missed: a car removed from a forest road (HumanEdit, "Remove")

![A small car on the road was removed (0.13% of the image, a few pixels).](figures/ex_road_missed.png)

This is the "car removed" example from the mid-sem proposal at its hardest: the car is tiny.

- **v2:** score 0.00, missed.
- **v3 small:** score -4.18, missed.
- **v3 large:** score -0.65, just below its threshold of 0.18, so missed. But its map marks exactly the right
  cells (IoU 1.00).

So v3 large "noticed" something in the right place, but not strongly enough to cross the threshold, which is set
for at most 1% false alarms. Lowering the threshold would catch this car, but it would also flag more harmless
copies. This trade-off is why the threshold is fixed on validation data, and never changed to make one example look
good.

---

# 8. What the results allow you to claim, and what they do not

## 8.1 Claims backed by the measurements

- At the **same size (640 bits)**, v3 small catches **0.718** of edits against **0.406** for v2, at about the same
  false-alarm rate (0.012 against 0.010). The 95% intervals do not overlap.
- v3 large (2,048 bits) catches **0.897**.
- v3 finds the edited area much better: IoU **0.483 / 0.599** against **0.129**.
- Small edits: **0.314 / 0.608** against **0.057**.
- v3 separates the three situations better: macro-F1 **0.795 / 0.899** against **0.548**.
- It works on editing tools that were never in its training data (five tools in the new tests).
- The comparison is fair: the design was frozen before testing, the test photos were new, every method had the same
  false-alarm target, and every method was scored on exactly the same images.

## 8.2 Claims that would go too far

- "**The hash code is better.**" It is not: hash alone 0.403 / 0.415 against 0.406. The gain comes from the
  head, which still uses only the two hashes.
- "**It works on any image or editor.**" Only three test sets and a limited number of editors were tested. When one
  training source is left out during validation, detection on that source drops a lot.
- "**It is secure.**" A white-box attacker can hide almost every edit.
- "**v3 large is a fair same-size comparison.**" It is not. It stores 2,048 bits, about three times as much as v2.
- "**The labels are perfect.**" Edit labels partly come from automatic CLIP scores, and no person has checked them
  yet. The blind review page is prepared.
- **Harmless AI copies of one area** are flagged more often by v3 than by v2 (0.135 against 0.009 for TAESD
  area copies).

# 9. Short sentences for the presentation

- "Global hashes miss local AI edits. On our new tests PDQ catches 5% of the edits and Blockhash 11%."
- "Our hash keeps a global code and a code per image cell, so a local change shows up in the cells where it
  happened."
- "A small head compares two stored hashes. It never sees the photos, and it says whether the change is benign,
  a harmless AI copy or a real edit, and where it is."
- "With the same 640 bits, the improved version catches 72% of edits instead of 41%, at about 1% false alarms,
  and finds the edited area about four times better."
- "The design was frozen before testing, and the test photos and editing tools were new."
- "Limits: tiny edits and colour-only changes are still hard, and an attacker who knows the model can hide edits."

---

# 10. Where everything is in the project folder

| What | Where |
|---|---|
| v3 model (hash network, head, score) | `is_mlph_v3/model.py` |
| Training losses and pairs | `is_mlph_v3/training.py` |
| How each test image is made (JPEG, crop, AI copy, edit) | `is_mlph_v3/recipes.py` |
| Thresholds and statistics | `is_mlph_v3/compare.py`, `is_mlph_v3/results.py` |
| The lock that refuses test data before the freeze | `is_mlph_v3/frozen.py` |
| Frozen thresholds, map cut-offs and checkpoint checksums | `configs_v3/frozen.json`, `docs_v3/FROZEN.md` |
| Trained models | `outputs/v3/checkpoints/<run>/best.pt` |
| Scores of every test image and method | `outputs/v3/final_new/scores.parquet` |
| Result tables (CSV) | the CSV files in `outputs/v3/final_new/` and `outputs/v3/final_old/` |
| Readable result tables | `outputs/v3/report_new.md`, `outputs/v3/report_old.md` |
| White-box attack results | `outputs/v3/whitebox/final_new.csv` |
| Final test pipeline | `scripts_v3/final_tests.sh` (extract, score, predict, evaluate, report) |
| Plan, diagnosis and summary | `docs_v3/PLAN.md`, `docs_v3/DIAGNOSIS.md`, `docs_v3/SUMMARY.md` |
| All measured results (v2 and v3) | `RESULTS.md` |
| This guide, its charts and the script that makes them | `explain/RESULTS_EXPLAINED.md`, `explain/figures/`, `explain/make_figures.py` |

**How the final numbers were produced:**

- Step 1: DINOv2 features of every test image were extracted (`scripts_v3/extract.py`).
- Step 2: the baselines were scored (`scripts_v3/score_others.py`).
- Step 3: the six frozen v3 models made hashes, scores and maps (`scripts_v3/predict.py`).
- Step 4: `scripts_v3/evaluate.py` computed every table with the frozen thresholds.
- Step 5: `scripts_v3/report.py` wrote the readable tables.

The logs are the files starting with `final_` in `logs/v3/`.

The charts and example pictures in this guide were made by `explain/make_figures.py`. It only reads these saved
results. It does not train, score or change anything.
