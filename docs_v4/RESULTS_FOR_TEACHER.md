# IS-MLPH: results in plain words (v2, v3 and v4)

*Status: 5 December 2026, 14:50. Every number below was measured. Nothing is estimated. The final v4 test on fresh
photos is still running, and its results will be added to section 6.*

## 1. What the project does

When someone edits a photo with AI (for example, adds a person, removes an object or changes a sign), we want to
check later whether the photo was changed, and where. We do not keep the whole original photo. We keep only a
**short code** (a "perceptual hash", 640 or 2,048 bits, i.e. 80 or 256 bytes) computed from it. Later we compute
the same code from the photo in question and compare the two codes. The system must:

1. **catch real edits** (content that changes the meaning of the photo),
2. **not raise false alarms** on harmless changes (JPEG compression, resizing, small crops, or a harmless AI
   re-encoding that keeps the content the same),
3. **show where** the edit is, from the two codes alone (an 8x8 grid over the photo).

### The words used in the tables
| Word | Meaning |
|---|---|
| **Caught (detection rate)** | Share of real edits that the method flags. Higher is better. 0.90 = 90 of 100 edits caught. |
| **False alarm rate** | Share of harmless photos wrongly flagged. Lower is better. Every method is set to 1% false alarms on separate tuning photos, so the comparison is fair. |
| **Overlap (IoU)** | How well the marked area matches the true edited area. 1 = perfect, 0 = no overlap. |
| **Head** | The full checker: a small network that compares the two codes. |
| **Hash** | Just counting how many bits of the two codes differ (the simplest check). |
| **[a, b]** | 95% confidence interval: the real value is very likely in this range. |

## 2. The versions

| Version | What it is |
|---|---|
| **v2** | The mid-semester method (640 bits). |
| **v3** | A redesigned version. **v3 small** has 640 bits (the same size as v2). **v3 large** has 2,048 bits. It was designed and frozen (no further changes allowed) **before** it was tested. |
| **v4** | Three improvements of v3, each tried on tuning photos only, and kept only if it passed a rule fixed in advance. |
| **Other methods** | MADPHash-lite (from the base paper, reduced version), a PhotoDNA approximation, PDQ (Meta's hash) and "sharpness only" (a trivial baseline that must be beaten). |

**Fairness rules.** Training, tuning and test photos never overlap. Each test is used once, after the design is
frozen. Every model is trained 3 times with different random seeds, and the average is reported.

## 3. Main result: v3 against v2 and the other methods

Test: 25,283 images from 1,592 photos that were **never** used for training or tuning. They come from three
public datasets of AI edits (FragFake, HumanEdit and SAGI-D).

| Method | Code size (bits) | Edits caught [95% CI] | False alarms (harmless changes) | Overlap with the edit |
|---|---|---|---|---|
| **v3 large** | 2,048 | **0.897** [0.885, 0.907] | 0.012 | **0.599** |
| **v3 small** | 640 | **0.718** [0.700, 0.736] | 0.012 | 0.483 |
| v2 | 640 | 0.406 [0.383, 0.429] | 0.010 | 0.129 |
| PhotoDNA approximation | 1,152 | 0.342 | 0.012 | - |
| MADPHash-lite (base paper, reduced) | 2,048 | 0.304 | 0.014 | - |
| PDQ | - | 0.050 | 0.010 | - |
| Sharpness only (trivial baseline) | - | 0.004 | 0.013 | - |

**In plain words:**
- At the **same size** as v2 (640 bits), v3 catches **72%** of the edits instead of **41%**. The larger v3 catches **90%**.
- False alarms stay at about 1%, the same as v2.
- v3 shows the edited area much better. Its overlap is 0.60, against 0.13 for v2.
- **Small edits** (under 3% of the photo) are the hardest. v3 large catches 61% of them, v3 small 31% and v2 only 6%.
- When the same comparison is made at stricter (0.5%) and looser (2%) false-alarm levels, v3 stays well ahead of v2.

**Where to point the edit.** In 97% of the edits, v3 large's strongest grid cell lies on the edited area. For v2
it is 43%. For small edits the numbers are 88% and 4%. So v3 usually finds where a small edit is, but marks too few
or too many cells around it.

**The older test sets** (21,373 images). These are labelled post-hoc, because v2's results on them were known when
v3 was designed. On them, v3 large catches 0.908, v3 small 0.745, v2 0.437 and MADPHash-lite 0.246.

## 4. v4: the three improvements that were tried

Before anything was trained, a **fixed rule** decided whether a change is kept. A change is kept only if:
- it improves its own target in all 3 training runs, by more than the normal run-to-run variation, and
- it costs at most 0.01 in edits caught, at most 0.01 in extra false alarms, and at most 0.01 in overlap.

All measurements in this section are on **tuning (validation) photos**, not on test photos. v4 first re-trained v3
on a GPU as a starting point. This "baseline" matched v3 within 0.005, so the starting point was confirmed.

| Change | Idea | Result on tuning photos (average of 3 runs) | Kept? |
|---|---|---|---|
| **M6: focus on small edits** | During training, mistakes in marking small edits count 3 times more. | Overlap on small edits: 640 bits 0.370 -> 0.425, 2,048 bits 0.426 -> 0.448. Nothing else got worse beyond the limits. | **Yes, for 2,048 bits** (passed for both sizes) |
| **M4: teach the code itself** | The simple bit-count check is trained to agree with the full checker. | Edits caught by the bit-count alone: 640 bits 0.410 -> 0.515, 2,048 bits 0.396 -> 0.523. For 2,048 bits, the full checker lost 0.012 in edits caught and 0.040 in overlap, which is more than allowed. | **Yes, for 640 bits only** |
| **M2: undo crops before comparing** | Try 27 small shifts and crops of the stored code, and keep the best match. | False alarms on crops barely changed (0.023 -> 0.026/0.027). Edits caught fell sharply (2,048 bits: 0.921 -> 0.648). | **No, for both sizes** |
| M6 + M4 together (640 bits) | Both changes at once. | Overlap fell 0.027, more than the 0.01 allowed. | No |

**So the frozen v4 is:**
- **v4 small** (640 bits) = v3 small + M4 (a better simple code).
- **v4 large** (2,048 bits) = v3 large + M6 (better marking of small edits).

v4 was frozen on 5 December 2026 at 08:23, before it saw any fresh test photo.

**An honest note.** The changes are small, and they were chosen after v3's test results were known. So v4 is a
"post-hoc" improvement. Its real test is on fresh photos that no version has seen (section 6).

## 5. Attacks: can someone deliberately fool the checker?

All attacks were run on a cloud GPU (Google Colab) after the design was frozen.

### 5a. Invisible pixel noise (the attacker knows the model exactly)
The attacker changes each pixel by at most 2 out of 255 (invisible to the eye), in the direction that hides the
edit. Test: 500 edits.

| Model | Caught before the attack | Caught after the attack |
|---|---|---|
| v2 | 0.354 | 0.006 |
| v3 small | 0.662 | 0.000 |
| v3 large | 0.896 | 0.002 |

**Plainly:** if the attacker knows the exact model, **no version resists this**. This is a known weakness of neural
networks in general, and it is not solved here. If the noise is made against one model and tried on another, much
of it fails. For example, v3 large still catches 0.822 when the noise was made against v2. (This attack was not
repeated on v4.)

### 5b. Realistic AI re-editing, the best of 8 tries (404 photos)
An AI inpainting model redraws the edited area 8 times with different random seeds. The attacker keeps the attempt
that the checker finds least suspicious. Only attempts that really change the meaning are counted, which is checked
automatically with CLIP.

| Model | Caught, even with the best of 8 tries | Small edits (under 3%) |
|---|---|---|
| v3 large | 0.900 | 0.536 |
| v4 large | 0.884 | 0.482 |
| v3 small | 0.789 | 0.256 |
| v4 small | 0.780 | 0.268 |
| v2 | 0.591 | 0.071 |

**Plainly:** both v3 and v4 resist this realistic attack much better than v2. v4 is **not better** than v3 here.
It is about the same, and the differences are within the uncertainty.

### 5c. AI re-editing steered to fool one specific model
The inpainting is steered step by step to lower the suspicion score of one chosen model, while the edit must still
change the meaning.

| Attacked model | Caught, normal re-editing | Caught, steered re-editing |
|---|---|---|
| v3 large (when it was the target) | 0.937 | 0.563 |
| v4 large (when it was the target) | 0.926 | 0.532 |

When v4 large was the target, the other models still caught:

| Model | Caught |
|---|---|
| v3 large | 0.825 |
| v4 small | 0.718 |
| v2 | 0.572 |

**Plainly:** an attacker who knows the model and steers the AI can hide about 40% of the edits from it. This is
the same for v3 and v4. The steering works mainly against the model it was aimed at, so using two different models
together is a promising defence. That defence is **not tested yet**.

**One clear v4 gain under attack:** v4 small's simple code (M4) catches more than v3's under both AI attacks. It
catches 0.583 against 0.544 in 5b, and 0.608 against 0.545 in 5c.

## 6. Final v4 test on fresh photos (running now)

26,830 images from 1,589 photos that **no version has ever seen**. v2, v3 and v4 are all scored once, with
thresholds fixed in advance. The run is expected to finish on 5 December 2026 at about 17:45. Its results will be
added here as measured, including any result where v4 is worse.

## 7. Summary in one table

| Question | v2 | v3 | v4 |
|---|---|---|---|
| Catches edits (same 640-bit size) | 41% | **72%** | fresh test pending |
| Catches edits (2,048 bits) | - | **90%** | fresh test pending |
| Marks where the edit is (overlap) | 0.13 | **0.60** (large) | better small-edit marking on tuning photos (M6) |
| False alarms on harmless changes | 1% | 1% | set to 1% |
| Realistic AI re-editing (best of 8) | 59% | **90%** (large) | 88% (large), the same as v3 |
| Invisible pixel attack (attacker knows the model) | fooled | fooled | not tested |
| Steered AI attack (attacker knows the model) | - | about 40% hidden | about 40% hidden |

## 8. Limitations, and what comes next
- **Deliberate attacks:** an attacker who knows the exact model can still fool every version. A next step is to
  combine two different models.
- **Small edits:** these are found much more often than before, but their area is still marked roughly.
- **Unseen editing tools:** when one editing tool is left out of training, detection on that tool drops (for
  example from about 0.85 to 0.53). Generalisation is still limited.
- **Future work:** more improvements are planned but not done (M3, M5, M7-M12, O1-O4), as are tests on our own
  photos and the pixel attack on v4.
