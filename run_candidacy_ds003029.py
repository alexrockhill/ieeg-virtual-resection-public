"""Two-feature surgical-candidacy / focality score for Li (ds003029).

ds003029 has no electrode coordinates, so laterality (one of the three features in
run_candidacy_ds004100.py) is unavailable; this uses the other two, implant size
and ictal beta involvement, as a focality proxy. Used to test whether fragility's
within-Li outcome prediction is stronger on the multifocal arm (its home case
type).
"""
import os, sys, glob, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from scipy.signal import welch
from sklearn.metrics import roc_auc_score
from run_fragility_ds003029 import clinical, norm_sid

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS003029_ROOT", "ds003029")
PRE, POST, BETA, BETA_FACTOR, MIN_CH = 60.0, 20.0, (13.0, 30.0), 2.0, 8
ON_RE = r"onset|sz event|sz start|seizure (onset|start)|eeg.*start|ictal"
OFF_RE = r"offset|sz end|seizure end|eeg.*end|termination|stop"


def clip_features(vhdr):
    ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
    tt = ev.trial_type.astype(str)
    on = ev.loc[tt.str.contains(ON_RE, case=False, regex=True, na=False) &
                ~tt.str.contains(OFF_RE, case=False, regex=True, na=False), "onset"]
    if not len(on):
        return None
    onset = float(on.iloc[0])
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False)
    ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
    fs = float(raw.info["sfreq"])
    good = ch.status.astype(str).str.lower() == "good"
    picks = [raw.ch_names.index(n) for n in ch.name[good] if n in raw.ch_names]
    if len(picks) < MIN_CH or onset - PRE < 0 or onset + POST > raw.n_times / fs:
        return None
    pre = raw.get_data(picks=picks, start=int((onset - PRE) * fs), stop=int(onset * fs))
    post = raw.get_data(picks=picks, start=int(onset * fs), stop=int((onset + POST) * fs))
    nper = int(min(fs, pre.shape[1], post.shape[1]))
    fpre, Ppre = welch(pre, fs=fs, nperseg=nper, axis=1)
    _, Ppost = welch(post, fs=fs, nperseg=nper, axis=1)
    b = (fpre >= BETA[0]) & (fpre <= BETA[1])
    bp_pre, bp_post = Ppre[:, b].mean(1), Ppost[:, b].mean(1)
    ok = (bp_pre > 0) & (bp_post > 0)
    lr = np.log2(bp_post[ok] / bp_pre[ok])
    n_beta = int((np.abs(lr) > np.log2(BETA_FACTOR)).sum())
    return len(picks), n_beta


def main():
    cl = clinical(ROOT)
    subs = sorted({re.search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    rows = []
    for sid in subs:
        if norm_sid(sid) not in cl.index:
            continue
        out = str(cl.loc[norm_sid(sid), "outcome"]).strip().upper()
        if out not in ("S", "F"):
            continue
        feat = None
        for vhdr in sorted(glob.glob(
                f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr")):
            try:
                feat = clip_features(vhdr)
            except Exception:
                feat = None
            if feat is not None:
                break
        if feat is None:
            continue
        rows.append(dict(sid=sid, n_ch=feat[0], n_beta=feat[1],
                         beta_frac=feat[1] / feat[0], good=int(out == "S")))
    t = pd.DataFrame(rows)
    z = lambda x: (x - x.mean()) / x.std()
    t["candidacy"] = -z(t["n_ch"]) - z(t["beta_frac"])      # focal = small + focal beta
    y = t["good"].to_numpy()
    t.to_csv("candidacy_ds003029.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"\nn = {len(t)} ({int(y.sum())} success / {int((1 - y).sum())} failure)")
    print(f"focality score AUC vs good outcome = {roc_auc_score(y, t['candidacy']):.3f} "
          f"(implant size {roc_auc_score(y, -t['n_ch']):.3f}, "
          f"beta focality {roc_auc_score(y, -t['beta_frac']):.3f})")


if __name__ == "__main__":
    main()
