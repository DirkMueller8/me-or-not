"""Step 3: train the "me or not me" classifier on face embeddings and choose the decision threshold.

Two classifiers on the same FaceNet embeddings:
  centroid   cosine similarity to the average of my training faces (no negatives needed)
  logreg     logistic regression: my faces vs. LFW training strangers (class-balanced)

The threshold is chosen on LFW *validation* strangers so that at most target_far of them are accepted.
The false rejection rate (FRR) is estimated on held-out photos/me sessions, averaged over repeated splits.
For comparison, the same is done with leaky splits (random photos, and the t/v file-name marking).

Finally both classifiers are retrained on all photos/me and saved; the test set is NOT touched here.

Outputs: checkpoints/model_<method>.joblib, checkpoints/train_summary.json
Usage:   python src/train.py
"""
import json
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from config import CFG
from dataset import load_lfw, load_own, split_lfw, split_me

sys.stdout.reconfigure(line_buffering=True)
METHODS = ("centroid", "logreg")
MODES = ("session", "random", "marked")


def fit(method, pos, neg):
    if method == "centroid":
        c = pos.mean(0)
        return {"centroid": c / np.linalg.norm(c)}
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    clf.fit(np.vstack([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))])
    return {"clf": clf}


def score(model, x):
    if "centroid" in model:
        return x @ model["centroid"]
    return model["clf"].decision_function(x)


def threshold_for_far(neg_scores, far):
    """Accept if score > threshold; at most floor(far * n) negatives are accepted."""
    s = np.sort(neg_scores)[::-1]
    k = int(np.floor(far * len(s)))
    return float(s[k])


def validate(me, lfw_tr, lfw_val, tag):
    results = {}
    for method in METHODS:
        for mode in MODES:
            seeds = [0] if mode == "marked" else range(CFG.repeats)
            frr, far, n_val = [], [], []
            for seed in seeds:
                val = split_me(me, mode, CFG.seed + seed)
                model = fit(method, me.emb[~val], lfw_tr.emb)
                neg = score(model, lfw_val.emb)
                thr = threshold_for_far(neg, CFG.target_far)
                frr.append(float(np.mean(score(model, me.emb[val]) <= thr)))
                far.append(float(np.mean(neg > thr)))
                n_val.append(int(val.sum()))
            results[f"{tag}/{method}/{mode}"] = {
                "frr_mean": float(np.mean(frr)), "frr_sd": float(np.std(frr)), "far_mean": float(np.mean(far)),
                "val_photos_mean": float(np.mean(n_val)), "repeats": len(seeds)}
            print(f"{tag:6s} {method:8s} {mode:8s}  validation FRR {np.mean(frr):6.1%} ± {np.std(frr):5.1%}"
                  f"  FAR {np.mean(far):.2%}   ({np.mean(n_val):.0f} photos, {len(seeds)} split(s))")
    return results


def run():
    results = {}
    for mirror in (False, True):
        me, _, _ = load_own(mirror)
        lfw_tr, lfw_val, _ = split_lfw(load_lfw(mirror))
        if not mirror:
            print(f"me: {len(me)} photos in {len(np.unique(me.group))} sessions")
            print(f"LFW: train {len(lfw_tr)} faces, val {len(lfw_val)} faces (split by identity)")
            print(f"threshold: at most {CFG.target_far:.1%} of validation strangers accepted")
        results.update(validate(me, lfw_tr, lfw_val, "mirror" if mirror else "plain"))

    # final models: all photos/me, threshold from LFW validation strangers
    me, _, _ = load_own()
    lfw_tr, lfw_val, _ = split_lfw(load_lfw())
    CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)
    final = {}
    for method in METHODS:
        model = fit(method, me.emb, lfw_tr.emb)
        neg = score(model, lfw_val.emb)
        thr = threshold_for_far(neg, CFG.target_far)
        model.update({"method": method, "threshold": thr, "target_far": CFG.target_far, "mirror": CFG.mirror})
        joblib.dump(model, CFG.ckpt_dir / f"model_{method}.joblib")
        final[method] = {"threshold": thr, "val_far": float(np.mean(neg > thr)), "val_strangers": len(neg)}
        print(f"final {method}: threshold {thr:.3f}, validation FAR {np.mean(neg > thr):.3%} of {len(neg)} strangers")

    summary = {"me_photos": len(me), "me_sessions": int(len(np.unique(me.group))),
               "lfw_train": len(lfw_tr), "lfw_val": len(lfw_val), "target_far": CFG.target_far,
               "mirror": CFG.mirror, "validation": results, "final": final}
    (CFG.ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {CFG.ckpt_dir / 'train_summary.json'}")


if __name__ == "__main__":
    run()
