"""Fragility MORF P(success) on HUP (ds004100) vs an implant-geometry focality
measure, with a guess-all-good base-rate control, swept over the focality cutoff.

Focality here is defined ONLY from the electrode positions at the time of implant,
so it cannot sort patients by success likelihood (unlike an outcome-correlated
score built from implant size + ictal beta, which inflates the control). Each
electrode (lead) is represented by its deepest contact -- the contact nearest the
implant centroid, which is the medial tip for a depth and the most interior contact
for a grid/strip. The focality measure is the median pairwise distance between those
per-lead target points: a compact implant (small median distance) is focal, a
widespread one is not. Higher focality score = -median distance = more focal.

ds003029 (the public multicenter fragility cohort) has no electrode coordinates, so
this geometric measure cannot be computed there; the sweep is HUP-only.

Dataset root from argv[1] or DS004100_ROOT. Reads fragility_morf_ds004100.npz
(from run_fragility_morf_ds004100.py). Writes implant_spread_ds004100.csv and
fragility_focality_hup.png.
"""
import os, sys, re, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.spatial.distance import pdist
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

HOME = os.path.dirname(os.path.abspath(__file__))
DS = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS004100_ROOT", "ds004100")
SEEDS = 50


def morf_p_mean(X, y, seeds=SEEDS):
    X = np.where(np.isfinite(X), X, 0.0)
    k = max(2, min(10, int(np.bincount(y).min())))
    ps = [cross_val_predict(
        RandomForestClassifier(500, max_features="sqrt", random_state=s, n_jobs=-1),
        X, y, cv=StratifiedKFold(k, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        for s in range(seeds)]
    return np.mean(ps, 0)


def lead_of(name):
    """Physical lead label = contact name minus its trailing contact number.
    Handles LA1 / DNET11 / 'EEG LAD 01-Ref' / LAF14-1 / AMFG-A1."""
    s = re.sub(r"(?i)^EEG\s+", "", str(name).strip())
    s = re.sub(r"(?i)[\s_-]*ref$", "", s)
    s = re.sub(r"\s*0*\d+$", "", s).strip().rstrip(" -_")
    return s.upper() if re.search(r"[A-Za-z]", s) else None


def implant_spread(pid):
    """Median pairwise distance (mm) between per-lead deepest (target) contacts."""
    g = glob.glob(f"{DS}/sub-{pid}/ses-presurgery/ieeg/*space-fsaverage_electrodes.tsv")
    if not g:
        return np.nan, 0
    e = pd.read_csv(g[0], sep="\t")
    e.columns = [c.strip().lstrip("\ufeff") for c in e.columns]
    e = e[pd.to_numeric(e["x"], errors="coerce").notna()].copy()
    for c in "xyz":
        e[c] = e[c].astype(float)
    e["lead"] = [lead_of(n) for n in e["name"]]
    e = e[e["lead"].notna()]
    cen = e[["x", "y", "z"]].mean().values
    targets = []
    for _, grp in e.groupby("lead"):
        P = grp[["x", "y", "z"]].values
        targets.append(P[np.argmin(np.linalg.norm(P - cen, axis=1))])  # deepest = nearest centroid
    targets = np.array(targets)
    if len(targets) < 2:
        return np.nan, len(targets)
    return float(np.median(pdist(targets))), len(targets)


d = np.load(f"{HOME}/fragility_morf_ds004100.npz", allow_pickle=True)
X, y, pids = d["X"], d["y"].astype(int), [str(s) for s in d["pids"]]
sp = pd.DataFrame({"pid": pids, "y": y, "p": morf_p_mean(X, y)})
sp[["spread_mm", "n_leads"]] = [implant_spread(p) for p in pids]
sp = sp.dropna(subset=["spread_mm"]).reset_index(drop=True)
sp["focality"] = -sp["spread_mm"]      # higher (less negative) = more focal (more compact implant)
sp.to_csv(f"{HOME}/implant_spread_ds004100.csv", index=False)

foc, yv, pv = sp["focality"].to_numpy(), sp["y"].to_numpy(int), sp["p"].to_numpy()
pred = (pv > 0.5).astype(int)
base = float(np.mean(pred == yv))
print(f"HUP n={len(sp)} ({int(yv.sum())} seizure-free / {int((yv==0).sum())} not); "
      f"spread {sp.spread_mm.min():.0f}-{sp.spread_mm.max():.0f} mm; "
      f"whole-cohort AUC {roc_auc_score(yv, pv):.3f}, accuracy {base:.3f}; "
      f"focality~outcome AUC {roc_auc_score(yv, foc):.3f}")
cuts = np.unique(foc)
rows = []
for ct in cuts:
    m = foc >= ct
    au = roc_auc_score(yv[m], pv[m]) if len(np.unique(yv[m])) > 1 else np.nan
    rows.append((ct, int(m.sum()), float(np.mean(pred[m] == yv[m])), float(np.mean(yv[m])), au))
S = pd.DataFrame(rows, columns=["cut", "n", "acc", "ctrl", "auc"])
print(S.assign(cut=(-S.cut).round(1)).round(3).to_string(index=False))

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(8.5, 5.0))
ax.plot(S["cut"], S["acc"], "-o", color="#0173B2", lw=2.2, ms=5, label="fragility accuracy (included group)")
ax.plot(S["cut"], S["ctrl"], "-s", color="#DE8F05", lw=1.8, ms=4, label="control: guess all good outcome")
ax.plot(S["cut"], S["auc"], ":", color="#029E73", lw=2.0, label="fragility AUC (included group)")
ax.axhline(base, color="0.55", ls="--", lw=1.1, label=f"whole HUP cohort acc ({base:.2f})")
ax.axhline(0.5, color="0.8", ls="-", lw=0.8, zorder=0)
for _, r in S.iloc[::6].iterrows():
    ax.annotate(f"n={int(r.n)}", (r.cut, r.acc), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8, color="0.4")
xt = ax.get_xticks()
ax.set_xticklabels([f"{-t:.0f}" for t in xt])      # show implant spread in mm (focality = -spread)
ax.set_xlabel("implant spread: median inter-lead target distance (mm)  —  left = more focal")
ax.invert_xaxis()                                   # focal (small spread) on the left
ax.set_ylabel("accuracy / AUC across included group")
ax.set_ylim(0.25, 1.0)
ax.set_title("On HUP a position-only focality measure de-inflates the control; fragility's accuracy edge\n"
             "on compact implants is a base-rate effect -- its AUC stays at or below chance (ds004100)",
             fontsize=10)
ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
sns.despine(ax=ax)
fig.tight_layout(pad=1.2)
fig.savefig(f"{HOME}/fragility_focality_hup.png", bbox_inches="tight", dpi=120)
print("\nwrote fragility_focality_hup.png and implant_spread_ds004100.csv")
