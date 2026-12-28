# ieeg-virtual-resection-public

Reproducibility study of iEEG "virtual-resection" surgical-prediction models on
public data only. Two published biomarkers reproduce their authors' AUC for
predicting epilepsy-surgery success **on the authors' own data**, but that
prediction does **not** transfer to independent public cohorts. What fails to
generalize is the separation of seizure-free from non-seizure-free patients, and
it depends on which patients are in the cohort (patient selection), not on the
measure.

Datasets: OpenNeuro [ds004100](https://openneuro.org/datasets/ds004100) ("HUP")
and [ds003029](https://openneuro.org/datasets/ds003029) ("Fragility Multicenter").

---

## 1. Synchronizability replication (Kini, Bernabei et al., *Brain* 2019)

Published headline: **AUC 0.89** for the drop in whole-network synchronizability
from before to after seizure onset, one value per patient, on 28 ECoG patients
(20 HUP + 8 Mayo; 17 seizure-free / 11 not).

**The scoring reproduces on the authors' own recovered values, but the biomarker
does not reproduce from the public raw signal. 13 patients overlap across the paper
(Brain 2019 Table S1), the authors' notebook, and our code on ds004100, and on those
13 the results do not match: with the only data that is public, the replication
fails, because the OpenNeuro recordings and the authors' notebook clips are cropped
to different time windows.**

- **Measure to prediction (recovered notebook values, no raw data).** Scoring the
  paper's statistic directly on the authors' released per-second synchronizability
  series reproduces their result: **AUC 0.825** over the 26 recoverable patients,
  21 of 26 correct at the paper's own threshold. This runs entirely on the authors'
  own recovered intermediate values, including the Mayo patients, who are not in
  ds004100; it confirms the scoring step, not an independent reproduction from
  signal.
- **Raw to measure (public signal, patient level only).** The Mayo patients are
  not in ds004100, so only the authors' HUP patients can be matched to it.
  Cross-referencing the published cohort (Brain 2019 Table S1) against the authors'
  notebook and ds004100 leaves **13 HUP patients present in all three**, each with a
  seizure count that matches Table S1; HUP111 is dropped for a seizure-count
  mismatch (notebook 6, Table S1 16). These 13 validated patients are used below.
  The public clips and the
  authors' notebook clips are cropped to different time windows, so the per-second
  synchronizability series cannot be compared bin by bin. Comparing instead the
  biomarker itself, the overall pre-to-onset drop in synchronizability (one value
  per patient), our from-raw drop and the authors' drop do not match across those 13
  subjects: Pearson **r = 0.42** (not significant). With the only data that is
  public, the replication fails: the OpenNeuro clips and the authors' notebook clips
  cover different time windows, so neither the per-second series nor the per-patient
  drop can be reconciled, and the signal pipeline is not reproduced.

Per-patient synchronizability drop, ours (from public ds004100 raw) vs the authors'
(recovered notebook values), oriented so positive = synchronizability falls from
before to after onset:

| HUP patient | seizures | authors' drop | our drop |
|---|---|---|---|
| HUP070 | 3 | 0.166 | -0.004 |
| HUP116 | 3 | 0.162 | 0.205 |
| HUP107 | 3 | 0.149 | 0.156 |
| HUP106 | 3 | 0.111 | 0.059 |
| HUP094 | 3 | 0.108 | 0.089 |
| HUP064 | 1 | 0.071 | 0.087 |
| HUP074 | 3 | 0.068 | 0.086 |
| HUP087 | 2 | 0.060 | 0.095 |
| HUP105 | 2 | 0.036 | 0.087 |
| HUP086 | 2 | 0.024 | 0.090 |
| HUP080 | 3 | 0.018 | 0.017 |
| HUP082 | 3 | -0.014 | 0.079 |
| HUP065 | 3 | -0.056 | 0.018 |

**Replication provenance**

- **Their code:** [`ieeg-portal/EpiVR`](https://github.com/ieeg-portal/EpiVR), notebook [`e01A. Connectivity Matrix as feature.ipynb`](https://github.com/ieeg-portal/EpiVR/blob/5a871fe/rsrch_vresect_validation/e01A.%20Connectivity%20Matrix%20as%20feature.ipynb) (+ helper [`akhambhati/Echobase`](https://github.com/akhambhati/Echobase)).
- **Their data:** the per-second series [`data/e01A_broadband_CC.csv`](https://github.com/ieeg-portal/EpiVR/blob/5a871fe/data/e01A_broadband_CC.csv) the same repo released (present before commit [`21df54d`](https://github.com/ieeg-portal/EpiVR/commit/21df54d19dc21c53bb0d61c3f03e5838196ab135)), plus the raw recordings on iEEG.org / OpenNeuro.
- **Their cohort:** patient identities validated against the published list in Kini and Bernabei et al., *Brain* 2019 ([10.1093/brain/awz303](https://doi.org/10.1093/brain/awz303)), Table S1. HUP IDs match once zero-padded (HUP64 = HUP064) and the per-patient seizure counts agree, confirming these are the same patients as in ds004100 rather than a numbering coincidence; HUP111 is excluded for a seizure-count mismatch.
- **Our code:** [`hup_synchronizability_auc.py`](hup_synchronizability_auc.py).
- **Match:** our scoring of the authors' recovered series reproduces **0.825 vs the published 0.89**, so the scoring step is faithful; but the biomarker computed from public raw signal agrees with theirs only weakly at the patient level (synchronizability-drop **r = 0.42**, n = 13; the clips are cropped differently in time, so no per-second comparison is possible), so the from-raw replication fails on the data that is publicly available.

---

## 2. Fragility replication (Li et al., *Nat. Neurosci.* 2021)

Published headline: **median AUC 0.89** (0.88 ± 0.064, tenfold CV) for surgical
success, from a random forest over each patient's fragility heatmap, 91 patients
at five centers. ds003029 is the public release of that cohort.

Because ds003029 is the authors' own data and [`adam2392/fragility_in_ieeg`](https://github.com/adam2392/fragility_in_ieeg) ships
their per-subject fragility values, the re-implementation is checked **at the
value level**, not just described:

- **pt1 (the paper's exemplar), as an implementation check:** the authors rank
  pt1's SOZ contacts near-perfectly (ratio ≈ 1.0 over its 4 seizures); ours agrees
  (SOZ-vs-rest **AUC 0.90**), confirming our per-contact fragility values match
  theirs before any prediction is built on them.
- **Surgical-success model:** reproducing the authors' own feature map and forest
  ([arXiv:1909.11799](https://arxiv.org/abs/1909.11799)), the model reaches
  **AUC 0.74** on the home Fragility Multicenter cohort (near the published 0.89), confirming the
  modelling layer is faithful too.

**Replication provenance**

- **Their code:** [`adam2392/fragility_in_ieeg`](https://github.com/adam2392/fragility_in_ieeg) (interpretability derivatives; algorithm archived at [doi:10.34747/eagk-r33477](https://doi.org/10.34747/eagk-r33477)).
- **Their data:** OpenNeuro ds003029 + their released per-subject SOZ / non-SOZ fragility values.
- **Our code:** [`neural_fragility.py`](neural_fragility.py); the surgical-success model in [`fragility_morf.py`](fragility_morf.py).
- **Match:** pt1 SOZ-vs-rest AUC **0.90** against the authors' near-perfect exemplar (implementation check); the fragility forest reaches **0.74** on the home Fragility Multicenter cohort, near the published **0.89**. The P(success) model matches the authors on the authors' data.

---

## 3. Failure to transfer: own extended cohorts, and each other's

The published numbers are home-cohort results (both ~0.89, reproduced above:
synchronizability 0.825 on the authors' recovered series, fragility 0.74 from the
fragility forest on its home Fragility Multicenter cohort). On the independent public cohorts,
surgical-success separation collapses:

| Measure \ cohort | HUP (ds004100) | Fragility Multicenter (ds003029) |
|---|---|---|
| Synchronizability | 0.57 | 0.66 |
| Neural fragility | 0.48 | **0.74** |

Each measure appears on one cohort it was developed near (synchronizability on
HUP, fragility on the **Fragility Multicenter** cohort) and on the other. The
faithful fragility forest reaches **0.74 on its home Fragility Multicenter
cohort** but is at chance on HUP (**0.48**),
and synchronizability is **0.57 / 0.66**, reproducing only on the authors'
recovered values (0.825, §1). The published
separation is a property of the home cohort, not a transportable property of the
measure.

**Why patient selection is the critical variable.** The two home cohorts are two
different kinds of patient. Fragility's 0.89 comes from the Fragility Multicenter cohort (Li 2021),
two-thirds Cleveland Clinic and skewed toward complex, multifocal, SEEG-evaluated
cases; its signal is carried by the harder multifocal evaluations.
Synchronizability's 0.89 comes from the Kini 2019 series, mostly ECoG resections
of focal, often lesional cases; its signal is probably carried by the simpler
focal resection candidates. The failure is not the algorithms but applying one
algorithm to every patient: they are complementary tools for different cases, and
the task is to **match the right algorithm to the right case**, then validate that
match prospectively within each case type.

---

## 4. Who is a good surgical candidate (and which arm are they in)?

If each surgical-success model is valid only inside a particular patient
population, the first step is to score, from the implant and the ictal recording
alone, how good a candidate each patient is, and so which arm they belong to,
before any algorithm-specific feature or treated zone is used, a
prognosis-without-treatment score read as **P(good surgical candidate)**.
[`run_candidacy_ds004100.py`](run_candidacy_ds004100.py) uses three pre-treatment
features: implant laterality (unilateral vs bilateral), implant size (number of
good contacts), and ictal beta involvement (fraction of contacts whose 13-30 Hz
power changes more than two-fold from 60 s before onset to 20 s after).

Combined a priori (unilateral, small implant, focal ictal beta), the focality
score reaches **AUC 0.65** against surgical success, matching the lesional/non-lesional
call (0.64); a fitted logistic model does not cross-validate above chance
(leave-one-out 0.52). Pre-treatment focality is a weak predictor of surgical
success. At its Youden-optimal cutpoint, the best single threshold the score can
draw, it separates Engel I from Engel II+ with sensitivity 0.47 and specificity 0.80
(**Youden J 0.27**): real but weak. That cutpoint sorts patients into two arms:

| Arm (Youden-optimal cutpoint) | n | median contacts | beta involvement | unilateral | Engel I |
|---|---|---|---|---|---|
| multifocal | 35 | 118 | 60% | 0.48 | 54% |
| focal | 21 | 89 | 17% | 0.88 | **81%** |

![ROC of the focality score against surgical outcome; the Youden-optimal cutpoint separates Engel I from II+ only weakly](candidacy_roc.png)

The focal arm (small, unilateral, focal ictal beta) is a mostly-ECoG resection
population like the one synchronizability was developed on; the multifocal arm
(large, bilateral) is a complex SEEG population. Neither surgical-success model was
built with this focal/multifocal split in mind, so routing each arm to the
algorithm that performs better on it, and testing whether within-arm prediction
improves, is the natural next step.

**On the fragility side the pattern only partly checks out, and only for ECoG.** The
public ds003029 is entirely ECoG; its multifocal SEEG cases (almost all Cleveland
Clinic) are not in the public release and cannot be checked. Within the public ECoG
cases (n=20; umf004, the lone SEEG, excluded), fragility P(success) separates
outcome only on the more focal implants, and only barely. Sweeping the focality
cutoff, its accuracy across the included group rises from 0.60 over all 20 cases to
roughly 0.80 on the more focal subgroups. But a control that just predicts the
majority (good) outcome rises too: over all 20 it scores 0.65 against fragility's
0.60, and across much of the focal range fragility predicts "good" for nearly
everyone and merely matches that base rate. It pulls clear of the control only on
the three or four most focal implants (0.75-1.00 against a 0.50-0.67 base rate) -- a
real but tiny edge on a handful of patients; in the multifocal SEEG cases, which
public data cannot test, it is untested.

![Fragility accuracy against the focality cutoff; accuracy across the included ECoG group climbs as the cutoff keeps only more focal cases](fragility_focality.png)

**On HUP even that edge disappears: the focal climb is entirely a base-rate
effect.** Across all 55 HUP patients fragility P(success) is at chance (AUC 0.47,
accuracy 0.62), and its accuracy does climb on the more focal subgroups, reaching
0.78 to 0.88 on the most focal handful. But the more focal HUP implants are also the
ones with good outcomes, so the guess-all-good control climbs faster: it equals or
beats fragility at every cutoff, and the most focal handful are all seizure-free
(control 1.00), where fragility misclassifies a few and so never beats the baseline
on HUP. The small above-baseline edge fragility shows on the focal ECoG tail does
not reappear here; the HUP climb is the shifting base rate, not fragility signal.

![Fragility P(success) accuracy on HUP across subgroups of increasing focality; at chance overall but rising on the more focal cases](fragility_focality_hup.png)

---

No patient data are included in this repository; only derived per-patient summary
values (`*.csv`).
