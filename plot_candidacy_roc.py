"""Optimal separation of the pre-treatment focality score against surgical
outcome (Engel I vs Engel II+), via the ROC and the Youden's J optimal cutpoint,
rather than an arbitrary median/tertile split or a threshold sweep."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score
HOME = "/mnt/volume_nyc3_1784915586644/claude-tmp/HUP-validation"

c = pd.read_csv(f"{HOME}/candidacy_ds004100.csv")
foc = c["candidacy"].to_numpy()
y = c["good"].to_numpy(int)                      # 1 = Engel I (seizure-free), 0 = Engel II+
auc = roc_auc_score(y, foc)
fpr, tpr, thr = roc_curve(y, foc)
J = tpr - fpr
k = int(np.argmax(J))
cut, sens, spec, Jmax = thr[k], tpr[k], 1 - fpr[k], J[k]
print(f"AUC {auc:.3f} | Youden J {Jmax:.3f} at focality cutoff {cut:.2f} | "
      f"sensitivity {sens:.2f}, specificity {spec:.2f}")

focal = foc >= cut
for lab, m in [("focal (score >= cut)", focal), ("rest", ~focal)]:
    print(f"  {lab}: n={m.sum()}, Engel I {y[m].mean():.0%}")

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(5.6, 5.4))
ax.plot(fpr, tpr, "-", color="#0173B2", lw=2.4, label=f"focality score (AUC {auc:.2f})")
ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1.2, label="chance")
ax.plot(fpr[k], tpr[k], "*", ms=18, color="#DE8F05", zorder=5,
        label=f"Youden optimum (J={Jmax:.2f})")
ax.annotate(f"sens {sens:.2f}\nspec {spec:.2f}", (fpr[k], tpr[k]),
            textcoords="offset points", xytext=(10, -28), fontsize=9, color="0.3")
ax.set_xlabel("1 - specificity  (Engel II+ called focal)")
ax.set_ylabel("sensitivity  (Engel I called focal)")
ax.set_title("HUP: best achievable separation of surgical outcome by\n"
             "pre-treatment focality is weak (Youden J 0.27, ds004100)", fontsize=11)
ax.legend(fontsize=9, loc="lower right", framealpha=0.95)
ax.set_aspect("equal")
sns.despine(ax=ax)
fig.tight_layout(pad=1.0)
fig.savefig(f"{HOME}/candidacy_roc.png", bbox_inches="tight", dpi=120)
print("\nwrote candidacy_roc.png")
