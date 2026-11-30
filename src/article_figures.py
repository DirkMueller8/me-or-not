"""Extra article figures (no faces in any of them).

    python src/article_figures.py

  40_split.png      validation FRR by how the author's photos are split (from checkpoints/train_summary.json)
  52_regions.png    which face regions the decision depends on: occlusion test vs Grad-CAM,
                    measured on the author's photos/me crops; numbers -> checkpoints/occlusion_summary.json

Regions are located with MTCNN's five landmarks inside each 160 px crop, so "eyes" means the eyes of that face.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM   # only used here, for the comparison; the app uses the occlusion map

import style
from config import CFG
from inference import FaceVerifier

plt = style.plt
WIN = 12            # half width of the window around a landmark (24 x 24 px)
EDGE = 20           # rows at the top / bottom edge of the crop
REGIONS = ["eyes", "nose", "mouth", "top edge\n(forehead, hair)", "bottom edge\n(chin, neck)"]


class _Score:
    """Grad-CAM target: the verifier's score from the network's embedding."""

    def __init__(self, w, b):
        self.w, self.b = w, b

    def __call__(self, out):
        return F.normalize(out, dim=-1) @ self.w + self.b


def region_means(m, pts):
    """Mean of a 160x160 map in each region. pts: 5 landmarks (eye l, eye r, nose, mouth l, mouth r)."""
    def win(x, y):
        x, y = int(round(x)), int(round(y))
        return m[max(0, y - WIN):y + WIN, max(0, x - WIN):x + WIN].mean()
    return [(win(*pts[0]) + win(*pts[1])) / 2, win(*pts[2]), (win(*pts[3]) + win(*pts[4])) / 2,
            m[:EDGE].mean(), m[-EDGE:].mean()]


def measure():
    v = FaceVerifier("centroid")
    records = torch.load(CFG.faces_dir / "faces.pt", weights_only=False)
    crops = [r["faces"][r["chosen"]]["crop"] for r in records if r["group"] == "me" and r["chosen"] is not None]
    occ, cam, corr, skipped = [], [], [], 0
    for crop in crops:
        _, _, pts = v.mtcnn.detect(Image.fromarray(crop.permute(1, 2, 0).numpy()), landmarks=True)
        if pts is None:
            skipped += 1
            continue
        pts = pts[0]
        r = type("R", (), {"crop": crop})          # occlusion_map only needs .crop
        o = v.occlusion_map(r, patch=32, stride=16)   # fixed: the setting reported in the article
        x = ((crop.float() - 127.5) / 128.0).unsqueeze(0).to(v.device)
        with GradCAM(model=v.net, target_layers=[v.net.repeat_2]) as gc:   # the layer the app used
            g = gc(input_tensor=x, targets=[_Score(v._w, v.b)])[0]
        occ.append(region_means(o, pts))
        cam.append(region_means(g, pts))
        corr.append(float(np.corrcoef(o.ravel(), g.ravel())[0, 1]) if g.std() > 0 else np.nan)
    occ, cam = np.array(occ), np.array(cam)
    names = [n.split("\n")[0] for n in REGIONS]
    summary = {"faces": len(occ), "skipped_no_landmarks": skipped,
               "patch_px": 32, "stride_px": 16, "window_px": 2 * WIN, "edge_rows": EDGE,
               "occlusion_score_drop_mean": dict(zip(names, occ.mean(0).round(4).tolist())),
               "occlusion_score_drop_sd": dict(zip(names, occ.std(0).round(4).tolist())),
               "gradcam_heat_mean": {n: round(float(c), 3) for n, c in zip(names, cam.mean(0))},
               "gradcam_all_zero_maps": int(np.isnan(corr).sum()),
               "gradcam_vs_occlusion_corr_mean": round(float(np.nanmean(corr)), 3),
               "gradcam_vs_occlusion_corr_median": round(float(np.nanmedian(corr)), 3)}
    (CFG.ckpt_dir / "occlusion_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def plot_split():
    s = json.loads((CFG.ckpt_dir / "train_summary.json").read_text())["validation"]
    rows = [("session", "by session\n(honest)"), ("random", "random photos\n(leaky)"),
            ("marked", "manual marking\nwithin sessions (leaky)")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))[::-1]
    for k, (method, label, colour, dy) in enumerate([("centroid", "centroid", style.SERIES[0], 0.18),
                                                     ("logreg", "logistic regression", style.SERIES[1], -0.18)]):
        for yi, (mode, _) in zip(y, rows):
            r = s[f"plain/{method}/{mode}"]
            m, sd = 100 * r["frr_mean"], 100 * r["frr_sd"]
            ax.barh(yi + dy, m, height=0.32, color=colour, label=label if yi == y[0] else None)
            if sd > 0:
                ax.errorbar(m, yi + dy, xerr=sd, color=style.TEXT_2, lw=1, capsize=3)
            note = " (one split)" if r["repeats"] == 1 else ""
            ax.text(m + sd + 0.3, yi + dy, f"{m:.1f}%{note}", va="center", fontsize=9, color=style.TEXT)
    ax.set_yticks(y, [r[1] for r in rows])
    ax.set_xlabel("photos of the author rejected on validation (FRR, %, mean ± SD over 20 splits)")
    ax.set_xlim(0, 10)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Leaky splits make the error rate look smaller than it is")
    style.save(fig, "40_split.png")


def plot_regions(s):
    names = [n.split("\n")[0] for n in REGIONS]
    occ = [100 * s["occlusion_score_drop_mean"][n] for n in names]   # in hundredths of the score
    cam = [s["gradcam_heat_mean"][n] for n in names]
    y = np.arange(len(names))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    a1.barh(y, occ, height=0.55, color=style.SERIES[0])
    for yi, val in zip(y, occ):
        a1.text(val + 0.1, yi, f"{val / 100:.3f}", va="center", fontsize=9, color=style.TEXT)
    a1.set_xlabel("score drop when the region is covered")
    a1.set_xticks([0, 4, 8, 12], ["0", "0.04", "0.08", "0.12"])
    a1.set_xlim(0, max(occ) * 1.3)
    a1.text(0, 1.02, "measured: occlusion test", transform=a1.transAxes, fontsize=10, color=style.TEXT_2)
    a2.barh(y, cam, height=0.55, color=style.TEXT_2)
    for yi, val in zip(y, cam):
        a2.text(val + 0.01, yi, f"{val:.2f}", va="center", fontsize=9, color=style.TEXT)
    a2.set_xlabel("Grad-CAM heat (0 = none, 1 = strongest in the face)")
    a2.set_xlim(0, 1)
    a2.text(0, 1.02, f"Grad-CAM (correlation with the test: {s['gradcam_vs_occlusion_corr_mean']:.2f})",
            transform=a2.transAxes, fontsize=10, color=style.TEXT_2)
    a1.set_yticks(y, REGIONS)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    fig.suptitle("The decision depends on the centre of the face, not on its edges",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(0.01, -0.06, f"{s['faces']} photographs of the author; mean over all faces.",
             fontsize=8, color=style.TEXT_2)
    style.save(fig, "52_regions.png")


if __name__ == "__main__":
    plot_split()
    plot_regions(measure())
