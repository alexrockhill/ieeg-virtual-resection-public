"""What patients does the fragility MORF P(success) (home ds003029) work on?

The public multicenter fragility cohort is entirely ECoG (the sEEG cases are
almost all Cleveland Clinic, which is not in the public ds003029 release). Within
that ECoG cohort this relates the per-patient MORF random-forest prediction to a
two-feature focality score (implant size + ictal beta extent) and splits the
cohort at the median into a focal and a multifocal arm. Numbers are small; this is
indicative only.
"""
import os, sys, glob, re, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

HOME = "/mnt/volume_nyc3_1784915586644/claude-tmp/HUP-validation"
DS = "/mnt/volume_nyc3_1784915586644/ds003029-dl/ds003029"
sys.path.insert(0, HOME)
from run_fragility_ds003029 import clinical, norm_sid
SEEDS = 50


def morf_p_mean(X, y, seeds=SEEDS):
    X = np.where(np.isfinite(X), X, 0.0)
    k = max(2, min(10, int(np.bincount(y).min())))
    ps = [cross_val_predict(
        RandomForestClassifier(500, max_features="sqrt", random_state=s, n_jobs=-1),
        X, y, cv=StratifiedKFold(k, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        for s in range(seeds)]
    return np.mean(ps, 0)


d = np.load(f"{HOME}/fragility_morf_ds003029.npz", allow_pickle=True)
X, y, sids = d["X"], d["y"].astype(int), [str(s) for s in d["sids"]]
t = pd.DataFrame({"sid": sids, "y": y, "p": morf_p_mean(X, y)})
foc = pd.read_csv(f"{HOME}/candidacy_ds003029.csv")[["sid", "n_ch", "beta_frac"]]
t = t.merge(foc, on="sid", how="inner")
cl = clinical(DS)
t["modality"] = [str(cl.loc[norm_sid(s), "modality"]).lower() if norm_sid(s) in cl.index else "?" for s in t["sid"]]
t = t[t["modality"] == "ecog"].reset_index(drop=True)


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9)


t["focality"] = -z(t["n_ch"]) - z(t["beta_frac"])      # larger = more focal
med = t["focality"].median()
t["arm"] = np.where(t["focality"] >= med, "focal", "multifocal")


def stat(sub):
    au = roc_auc_score(sub.y, sub.p) if sub.y.nunique() > 1 else np.nan
    acc = np.mean((sub.p > 0.5).astype(int) == sub.y)
    return len(sub), au, acc


whole = roc_auc_score(t.y, t.p)
fo, mu = stat(t[t.arm == "focal"]), stat(t[t.arm == "multifocal"])
print(f"public ECoG fragility cohort: n = {len(t)} ({int(t.y.sum())} seizure-free / {int((t.y == 0).sum())} not)")
print(f"  whole-cohort MORF AUC (seed-averaged) = {whole:.3f}")
print(f"  focal arm      n={fo[0]}  MORF AUC={fo[1]:.3f}  acc={fo[2]:.3f}")
print(f"  multifocal arm n={mu[0]}  MORF AUC={mu[1]:.3f}  acc={mu[2]:.3f}")
t.to_csv(f"{HOME}/fragility_focality_ecog.csv", index=False)

# accuracy across the included (>= cutoff) group, swept over the focality cutoff
foc, yv, pv = t["focality"].to_numpy(), t["y"].to_numpy(int), t["p"].to_numpy()
pred = (pv > 0.5).astype(int)
cuts = np.unique(foc)
S = pd.DataFrame([(c, int((foc >= c).sum()), float(np.mean(pred[foc >= c] == yv[foc >= c])),
                   float(np.mean(yv[foc >= c])))
                  for c in cuts if (foc >= c).sum() >= 1], columns=["cut", "n", "acc", "ctrl"])

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(S["cut"], S["acc"], "-o", color="#0173B2", lw=2.2, ms=5, label="fragility accuracy (included group)")
ax.plot(S["cut"], S["ctrl"], "-s", color="#DE8F05", lw=1.8, ms=4,
        label="control: guess all good outcome")
base = float(np.mean(pred == yv))
ax.axhline(base, color="0.55", ls="--", lw=1.2, label=f"whole ECoG cohort ({base:.2f})")
for _, r in S.iloc[::6].iterrows():
    ax.annotate(f"n={int(r.n)}", (r.cut, r.acc), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8, color="0.4")
ax.set_xlabel("focality cutoff  (keep cases with focality score >= cutoff; higher = more focal)")
ax.set_ylabel("fragility accuracy across included group")
ax.set_ylim(0.3, 1.0)
ax.set_title("Fragility P(success) only edges past guessing all good outcome,\n"
             "and only on the most focal ECoG cases (ds003029)", fontsize=11)
ax.legend(fontsize=9, loc="lower right", framealpha=0.95)
sns.despine(ax=ax)
fig.tight_layout(pad=1.2)
fig.savefig(f"{HOME}/fragility_focality.png", bbox_inches="tight", dpi=120)
print("wrote fragility_focality.png")
