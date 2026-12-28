"""Fragility MORF P(success) applied to the HUP cohort (ds004100), with accuracy
reported across subgroups of increasing focality (the same cutoff sweep as the
public-ECoG fragility plot, but for fragility run on HUP). Overall fragility is at
chance on HUP; this asks whether its accuracy concentrates on the more focal HUP
implants, as it does on the public fragility cohort."""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
HOME = "/mnt/volume_nyc3_1784915586644/claude-tmp/HUP-validation"
SEEDS = 50


def morf_p_mean(X, y, seeds=SEEDS):
    X = np.where(np.isfinite(X), X, 0.0)
    k = max(2, min(10, int(np.bincount(y).min())))
    ps = [cross_val_predict(
        RandomForestClassifier(500, max_features="sqrt", random_state=s, n_jobs=-1),
        X, y, cv=StratifiedKFold(k, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        for s in range(seeds)]
    return np.mean(ps, 0)


d = np.load(f"{HOME}/fragility_morf_ds004100.npz", allow_pickle=True)
X, y, pids = d["X"], d["y"].astype(int), [str(s) for s in d["pids"]]
t = pd.DataFrame({"pid": pids, "y": y, "p": morf_p_mean(X, y)})
c = pd.read_csv(f"{HOME}/candidacy_ds004100.csv")
c["pid"] = c["participant_id"].str.replace("sub-", "")
t = t.merge(c[["pid", "candidacy"]], on="pid", how="inner").rename(columns={"candidacy": "focality"})

foc, yv, pv = t["focality"].to_numpy(), t["y"].to_numpy(int), t["p"].to_numpy()
pred = (pv > 0.5).astype(int)
base = float(np.mean(pred == yv))
print(f"HUP fragility cohort n={len(t)} ({int(yv.sum())} seizure-free / {int((yv==0).sum())} not); "
      f"whole-cohort AUC {roc_auc_score(yv, pv):.3f}, accuracy {base:.3f}")
cuts = np.unique(foc)
S = pd.DataFrame([(ct, int((foc >= ct).sum()), float(np.mean(pred[foc >= ct] == yv[foc >= ct])),
                   float(np.mean(yv[foc >= ct])))
                  for ct in cuts if (foc >= ct).sum() >= 1], columns=["cut", "n", "acc", "ctrl"])
print(S.round(3).to_string(index=False))
t.to_csv(f"{HOME}/fragility_focality_hup.csv", index=False)

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(S["cut"], S["acc"], "-o", color="#0173B2", lw=2.2, ms=5, label="fragility accuracy (included group)")
ax.plot(S["cut"], S["ctrl"], "-s", color="#DE8F05", lw=1.8, ms=4,
        label="control: guess all good outcome")
ax.axhline(base, color="0.55", ls="--", lw=1.2, label=f"whole HUP cohort ({base:.2f})")
for _, r in S.iloc[::6].iterrows():
    ax.annotate(f"n={int(r.n)}", (r.cut, r.acc), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8, color="0.4")
ax.set_xlabel("focality cutoff  (keep cases with focality score >= cutoff; higher = more focal)")
ax.set_ylabel("fragility accuracy across included group")
ax.set_ylim(0.3, 1.0)
ax.set_title("On HUP the focal-subgroup accuracy gain is a base-rate effect:\n"
             "guessing all good outcome does as well or better (ds004100)", fontsize=11)
ax.legend(fontsize=9, loc="lower right", framealpha=0.95)
sns.despine(ax=ax)
fig.tight_layout(pad=1.2)
fig.savefig(f"{HOME}/fragility_focality_hup.png", bbox_inches="tight", dpi=120)
print("\nwrote fragility_focality_hup.png")
