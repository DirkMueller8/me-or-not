"""Step 4: final test, used once.

Test sets (none of them was used for training or for choosing the threshold):
  photos/test/    the author, occasions not in photos/me/   -> FRR (adult / childhood, see childhood.txt)
  LFW test split  strangers never seen in training or validation -> FAR
  photos/others/  relatives                                  -> accepted count (too few for a rate)

Both operating points are reported: the saved threshold (1% FAR on validation) and, for comparison,
a threshold for 0.1% FAR, also chosen on the validation strangers.
95% confidence intervals: Clopper-Pearson (exact binomial).

Outputs: checkpoints/eval_summary.json, checkpoints/test_scores.csv (local),
         article/figures/50_scores.png, 51_tradeoff.png (no faces)
Usage:   python src/evaluate.py
"""
import csv
import json
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

import style
from config import CFG
from dataset import load_lfw, load_own, split_lfw
from train import METHODS, score, threshold_for_far

sys.stdout.reconfigure(line_buffering=True)
# Which test occasions are childhood photos is personal information, so it lives in a local, gitignored
# file: photos/test/childhood.txt, one occasion (subfolder name or file-name prefix) per line.
CHILDHOOD_FILE = CFG.test_dir / "childhood.txt"


def childhood_occasions():
    if not CHILDHOOD_FILE.exists():
        return set()
    return {ln.strip() for ln in CHILDHOOD_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()}


def ci(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def rate(k, n):
    lo, hi = ci(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "ci95": [lo, hi]}


def fmt(r):
    return f"{r['k']:4d}/{r['n']:<5d} = {r['rate']:6.2%}  (95% CI {r['ci95'][0]:.2%}–{r['ci95'][1]:.2%})"


def main():
    _, test, others = load_own()
    _, lfw_val, lfw_test = split_lfw(load_lfw())
    occ = childhood_occasions()
    child = np.array([g in occ for g in test.group])
    print(f"test: {len(test)} photos of the author ({child.sum()} childhood), "
          f"{len(lfw_test)} strangers, {len(others)} photos of relatives")

    summary, rows = {"test_photos": len(test), "childhood_photos": int(child.sum()),
                     "strangers": len(lfw_test), "relatives_photos": len(others)}, []
    for method in METHODS:
        model = joblib.load(CFG.ckpt_dir / f"model_{method}.joblib")
        s_me, s_lfw, s_rel = score(model, test.emb), score(model, lfw_test.emb), score(model, others.emb)
        s_val = score(model, lfw_val.emb)
        res = {}
        for name, thr in (("far_1pct", model["threshold"]), ("far_0.1pct", threshold_for_far(s_val, 0.001))):
            rej = s_me <= thr
            r = {"threshold": float(thr),
                 "frr_all": rate(rej.sum(), len(rej)),
                 "frr_adult": rate(rej[~child].sum(), (~child).sum()),
                 "frr_childhood": rate(rej[child].sum(), child.sum()),
                 "far_strangers": rate((s_lfw > thr).sum(), len(s_lfw)),
                 "relatives_accepted": {"k": int((s_rel > thr).sum()), "n": len(s_rel)}}
            res[name] = r
            print(f"\n{method} @ {name} (threshold {thr:.3f})")
            for key in ("frr_all", "frr_adult", "frr_childhood", "far_strangers"):
                print(f"  {key:15s} {fmt(r[key])}")
            print(f"  relatives accepted {r['relatives_accepted']['k']} of {r['relatives_accepted']['n']}")
        summary[method] = res
        for g, f, px, sc, ch in zip(test.group, test.file, test.face_px, s_me, child):
            rows.append([method, "test", g, f, px, "childhood" if ch else "adult", round(float(sc), 4),
                         bool(sc > model["threshold"])])
        for g, f, px, sc in zip(others.group, others.file, others.face_px, s_rel):
            rows.append([method, "relative", g, f, px, "", round(float(sc), 4), bool(sc > model["threshold"])])
        if method == "centroid":
            plot_scores(s_me, child, s_lfw, s_rel, model["threshold"])
            plot_tradeoff(s_me[~child], s_lfw, model["threshold"])

    (CFG.ckpt_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (CFG.ckpt_dir / "test_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "set", "occasion", "file", "face_px", "age_group", "score", "accepted"])
        w.writerows(rows)
    print(f"\nsaved {CFG.ckpt_dir / 'eval_summary.json'} and test_scores.csv")


def plot_scores(s_me, child, s_lfw, s_rel, thr):
    """One row per group, one dot per photo (strangers faint, since there are thousands)."""
    rng = np.random.default_rng(0)
    rows = [("strangers (LFW test)", s_lfw, style.TEXT_2, 6, 0.15),
            ("relatives", s_rel, style.SERIES[1], 40, 0.9),
            ("me, childhood", s_me[child], style.SERIES[2], 40, 0.9),
            ("me, adult", s_me[~child], style.SERIES[0], 40, 0.9)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (name, s, colour, size, alpha) in enumerate(rows):
        ax.scatter(s, i + rng.uniform(-0.18, 0.18, len(s)), s=size, color=colour, alpha=alpha,
                   edgecolors="white" if size > 10 else "none", linewidths=0.8)
        acc = int((s > thr).sum())
        ax.text(1.03, i, f"{acc} of {len(s)} accepted", va="center", fontsize=9, color=style.TEXT)
    ax.axvline(thr, color=style.TEXT, lw=1.2, ls="--")
    ax.text(thr + 0.01, len(rows) - 0.45, f"threshold {thr:.2f}", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(-0.45, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("similarity to my average face (cosine)")
    ax.set_title("Adult photos of me score far above strangers and relatives; childhood photos do not")
    style.save(fig, "50_scores.png")


def plot_tradeoff(s_me, s_lfw, thr):
    ts = np.linspace(-0.2, 0.9, 400)
    frr = [(s_me <= t).mean() for t in ts]
    far = [(s_lfw > t).mean() for t in ts]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ts, np.array(frr) * 100, color=style.SERIES[0])
    ax.plot(ts, np.array(far) * 100, color=style.SERIES[1])
    ax.text(0.74, 75, "my adult photos\nrejected (FRR)", color=style.SERIES[0], ha="right", fontsize=9)
    ax.text(-0.02, 40, "strangers\naccepted (FAR)", color=style.SERIES[1], ha="right", fontsize=9)
    ax.axvline(thr, color=style.TEXT, lw=1.2, ls="--")
    ax.text(thr + 0.01, 92, f"chosen threshold {thr:.2f}", fontsize=9)
    ax.set_xlabel("threshold on similarity")
    ax.set_ylabel("error rate on the test set (%)")
    ax.set_ylim(0, 100)
    ax.set_title("A stricter threshold trades strangers accepted for my photos rejected")
    style.save(fig, "51_tradeoff.png")


if __name__ == "__main__":
    main()
