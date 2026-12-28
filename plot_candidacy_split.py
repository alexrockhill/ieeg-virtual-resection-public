"""Sweep the HUP focality split: how well does the pre-treatment focality score
separate surgical success across cutoffs, and where is the peak (vs the median)?
Plain accuracy is dominated by the ~64% success base rate (its peak is a
degenerate edge split that carves off 3 patients), so the separation is scored
with balanced accuracy, which has a real interior peak."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
HOME = "/mnt/volume_nyc3_1784915586644/claude-tmp/HUP-validation"

c = pd.read_csv(f"{HOME}/candidacy_ds004100.csv")
foc = c["candidacy"].to_numpy()
y = c["good"].to_numpy(int)
uniq = np.unique(foc)
cuts = np.concatenate([[foc.min() - 1e-6], (uniq[:-1] + uniq[1:]) / 2, [foc.max() + 1e-6]])

def bal_acc(ct):
    pred = (foc >= ct).astype(int)
    return 0.5 * (pred[y == 1].mean() + (1 - pred[y == 0]).mean())

B = np.array([bal_acc(ct) for ct in cuts])
istar = int(np.argmax(B))
cstar, bstar = cuts[istar], B[istar]
med = float(np.median(foc))
print(f"balanced-acc: median-split {bal_acc(med):.3f} (cut {med:.2f}) | "
      f"peak {bstar:.3f} (cut {cstar:.2f}, focal n={(foc >= cstar).sum()} of {len(y)})")

def arms(cut):
    c["arm"] = np.where(foc >= cut, "focal", "multifocal")
    g = c.groupby("arm").agg(n=("good", "size"), median_contacts=("n_ch", "median"),
                             beta=("beta_frac", "mean"), unilateral=("side", "mean"),
                             success=("good", "mean"))
    return g.loc[["multifocal", "focal"]]
print("\nTwo arms at PEAK balanced-accuracy cutoff:")
print(arms(cstar).round(2).to_string())

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(cuts, B, "-", color="#0173B2", lw=2.2)
ax.axhline(0.5, color="0.55", ls="--", lw=1.2, label="chance (0.50)")
ax.axvline(med, color="#DE8F05", ls=":", lw=1.6, label=f"median split (bal acc {bal_acc(med):.2f})")
ax.plot([cstar], [bstar], "*", ms=16, color="#0173B2", label=f"peak split (bal acc {bstar:.2f})")
ax.set_xlabel("focality cutoff  (focal arm = focality score >= cutoff; higher = more focal)")
ax.set_ylabel("balanced accuracy (success vs failure)")
ax.set_ylim(0.45, 0.72)
ax.set_title("HUP: sweeping the focality split; the peak separates outcome only\n"
             "marginally better than the median (in-sample, ds004100)", fontsize=11)
ax.legend(fontsize=9, loc="lower center", framealpha=0.95)
sns.despine(ax=ax)
fig.tight_layout(pad=1.2)
fig.savefig(f"{HOME}/candidacy_split_sweep.png", bbox_inches="tight", dpi=120)
print("\nwrote candidacy_split_sweep.png")
