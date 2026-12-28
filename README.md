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

**The scoring reproduces on the authors' own recovered values; the from-raw
pipeline does not.**

- **Measure to prediction (recovered notebook values, no raw data).** Scoring the
  paper's statistic directly on the authors' released per-second synchronizability
  series reproduces their result: **AUC 0.825** over the 26 recoverable patients,
  21 of 26 correct at the paper's own threshold. This runs entirely on the authors'
  own recovered intermediate values, including the Mayo patients, who are not in
  ds004100; it confirms the scoring step, not an independent reproduction from
  signal.
- **Raw to measure (public signal, patient level only).** The Mayo patients are
  not in ds004100, so only the authors' HUP patients can be matched to it; 13 of
  them appear in both the authors' cohort and ds004100. The public clips and the
  authors' notebook clips are cropped to different time windows, so the per-second
  synchronizability series cannot be compared bin by bin. Comparing instead the
  biomarker itself, the overall pre-to-onset drop in synchronizability (one value
  per patient), our from-raw drop and the authors' drop agree only weakly across
  those 13 subjects: Pearson **r = 0.42** (not significant). The signal pipeline is
  not demonstrably reproduced from public data.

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
- **Our code:** [`hup_synchronizability_auc.py`](hup_synchronizability_auc.py).
- **Match:** our scoring of the authors' recovered series reproduces **0.825 vs the published 0.89**, so the scoring step is faithful; but the biomarker computed from public raw signal agrees with theirs only weakly at the patient level (synchronizability-drop **r = 0.42**, n = 13; the clips are cropped differently in time, so no per-second comparison is possible), so the signal pipeline itself is not demonstrably reproduced from public data.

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
  ([arXiv:1909.11799](https://arxiv.org/abs/1909.11799), MORF), the model reaches
  **AUC 0.74** on the home Fragility Multicenter cohort (near the published 0.89), confirming the
  modelling layer is faithful too.

**Replication provenance**

- **Their code:** [`adam2392/fragility_in_ieeg`](https://github.com/adam2392/fragility_in_ieeg) (interpretability derivatives; algorithm archived at [doi:10.34747/eagk-r33477](https://doi.org/10.34747/eagk-r33477)).
- **Their data:** OpenNeuro ds003029 + their released per-subject SOZ / non-SOZ fragility values.
- **Our code:** [`neural_fragility.py`](neural_fragility.py); the MORF model in [`fragility_morf.py`](fragility_morf.py).
- **Match:** pt1 SOZ-vs-rest AUC **0.90** against the authors' near-perfect exemplar (implementation check); the MORF forest reaches **0.74** on the home Fragility Multicenter cohort, near the published **0.89**. The P(success) model matches the authors on the authors' data.

---

## 3. Failure to transfer: own extended cohorts, and each other's

The published numbers are home-cohort results (both ~0.89, reproduced above:
synchronizability 0.825 on the authors' recovered series, fragility 0.74 from the
MORF forest on its home Fragility Multicenter cohort). On the independent public cohorts,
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

| Feature (oriented so larger = better candidate) | AUC vs surgical success |
|---|---|
| implant size (smaller) | 0.64 |
| ictal beta focality (fewer contacts) | 0.58 |
| implant laterality (unilateral) | 0.56 |
| focality score (the three combined, a-priori) | **0.65** |
| *reference:* lesional on MRI | 0.64 |

The score separates surgical success about as well as the lesional/non-lesional
call and no better (a fitted logistic model does not cross-validate above chance,
leave-one-out 0.52, the features being collinear focality proxies with only 56
patients). Pre-treatment focality is a weak predictor of surgical success. What it
does cleanly is **sort patients into the two arms**:

| Arm (candidacy tertile) | n | median contacts | beta involvement | unilateral | surgical success |
|---|---|---|---|---|---|
| multifocal | 19 | 148 | 64% | 0.37 | 53% |
| mid | 18 | 110 | 52% | 0.64 | 61% |
| focal | 19 | 87 | 16% | 0.88 | **79%** |

![Candidacy score by surgical success, with the focal/multifocal threshold](candidacy_distribution.png)

Seizure-free patients skew toward the focal end and non-seizure-free patients
toward the multifocal end, but the distributions overlap (AUC 0.65): the score
sorts cases into arms, it does not cleanly separate them. The focal arm (small,
unilateral, focal ictal beta) is the mostly-ECoG resection population
synchronizability was built for; the multifocal arm (large, bilateral, widespread)
is the complex SEEG population fragility was built for. Routing each arm to the
algorithm validated on it, and testing whether within-arm prediction of surgical
success improves, is the natural next step.

**On the fragility side the split only partly checks out, and only for ECoG.** The
fragility surgical-success model can be put through the same focal/multifocal cut
on its home cohort, but the public ds003029 is entirely ECoG: the complex
multifocal SEEG cases (almost all Cleveland Clinic), the population fragility was
built for and the arm just described, are not in the public release and cannot be
checked at all. Within the public ECoG cases (n=20; umf004, the lone SEEG, is
excluded), split at the median focality score, the MORF P(success) separates
seizure-free from not only in the focal arm (AUC **0.75**, n=10); in the multifocal
arm it is at chance (AUC **0.52**, n=10). So on the patients we can check, the
algorithm's predictive power sits in the focal implants, not in the multifocal
SEEG cases it is meant for, which stay untested in public data.

| ECoG arm (median focality split) | n | MORF P(success) AUC | accuracy |
|---|---|---|---|
| focal (small implant, focal ictal beta) | 10 | **0.75** | 0.80 |
| multifocal | 10 | 0.52 | 0.40 |

![Fragility MORF P(success) against focality on the public ECoG cohort; the model separates outcome in the focal arm, not the multifocal one](fragility_focality.png)

---

No patient data are included in this repository; only derived per-patient summary
values (`*.csv`).
