"""Part 2: shared face verifier used by predict.py (command line) and app.py (web app).

    v = FaceVerifier()                 # loads checkpoints/model_centroid.joblib and the face models
    results, ms = v.verify(pil_image)  # one result per detected face
    v.annotate(pil_image, results)     # boxes: green = me, red = not me
    v.occlusion(results[0])            # heatmap: covering which face regions lowers the "me" score

Nothing is written to disk.
"""
import time
from dataclasses import dataclass

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

from config import CFG
from detect_faces import build_models, find_faces

GREEN, RED = (0, 138, 23), (236, 70, 71)
OCC_PATCH, OCC_STRIDE = 32, 16   # grey square slid over the 160 px crop: 9 x 9 = 81 positions
OCC_SCALE = 0.15                 # score drop shown as full red (median of the per-face maximum on 30 of my
                                 # photos); fixed, so colours compare across faces


@dataclass
class FaceResult:
    box: list          # x1, y1, x2, y2 in the original image
    face_px: int
    score: float       # similarity to "average me" (centroid) or logistic score
    is_me: bool
    crop: torch.Tensor # uint8 3x160x160
    emb: torch.Tensor


class FaceVerifier:
    def __init__(self, method="centroid", device=None, threshold=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = joblib.load(CFG.ckpt_dir / f"model_{method}.joblib")
        self.method = method
        self.threshold = float(self.model["threshold"] if threshold is None else threshold)
        self.mtcnn, self.net = build_models(self.device)
        if method == "centroid":
            self.w, self.b = self.model["centroid"].astype(np.float32), 0.0
        else:
            clf = self.model["clf"]
            self.w, self.b = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
        self._w = torch.tensor(self.w, device=self.device)

    def score(self, emb):
        return float(emb.numpy() @ self.w + self.b)

    def verify(self, img: Image.Image):
        t0 = time.perf_counter()
        faces = find_faces(self.mtcnn, self.net, img.convert("RGB"), self.device)
        key = "emb_mirror" if self.model.get("mirror") else "emb"
        out = []
        for f in sorted(faces, key=lambda f: f["box"][0]):          # left to right
            s = self.score(f[key])
            out.append(FaceResult(f["box"], f["face_px"], s, s > self.threshold, f["crop"], f[key]))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return out, (time.perf_counter() - t0) * 1000

    def annotate(self, img: Image.Image, results):
        img = img.convert("RGB").copy()
        d = ImageDraw.Draw(img)
        lw = max(2, round(max(img.size) / 300))
        try:
            font = ImageFont.truetype("arial.ttf", max(14, round(max(img.size) / 45)))
        except OSError:
            font = ImageFont.load_default()
        for i, r in enumerate(results, 1):
            colour = GREEN if r.is_me else RED
            d.rectangle(r.box, outline=colour, width=lw)
            text = f"{i}: {'me' if r.is_me else 'not me'} ({r.score:.2f})"
            x, y = r.box[0], max(0, r.box[1] - font.size - 2 * lw)
            tb = d.textbbox((x, y), text, font=font)
            d.rectangle([tb[0] - lw, tb[1] - lw, tb[2] + lw, tb[3] + lw], fill=colour)
            d.text((x, y), text, fill="white", font=font)
        return img

    def occlusion_map(self, result):
        """Score drop (160x160, in score units) when a grey square covers each region of the face crop.
        Positive = that region supports the "me" decision. Measured directly, no gradients involved.
        (Grad-CAM was tried first; on this embedding network it mostly highlighted neck and collar,
        which an occlusion test contradicted.)"""
        x0 = ((result.crop.float() - 127.5) / 128.0).to(self.device)   # FaceNet standardisation; 0 = mid grey
        pos = [(y, x) for y in range(0, 160 - OCC_PATCH + 1, OCC_STRIDE)
               for x in range(0, 160 - OCC_PATCH + 1, OCC_STRIDE)]
        batch = x0.unsqueeze(0).repeat(len(pos) + 1, 1, 1, 1)           # [0] stays uncovered
        for k, (y, x) in enumerate(pos, 1):
            batch[k, :, y:y + OCC_PATCH, x:x + OCC_PATCH] = 0.0
        with torch.no_grad():
            s = (F.normalize(self.net(batch), dim=-1) @ self._w + self.b).cpu().numpy()
        total, count = np.zeros((160, 160)), np.zeros((160, 160))
        for k, (y, x) in enumerate(pos, 1):                              # spread each drop over its pixels
            total[y:y + OCC_PATCH, x:x + OCC_PATCH] += s[0] - s[k]
            count[y:y + OCC_PATCH, x:x + OCC_PATCH] += 1
        return total / count

    def occlusion(self, result):
        """Occlusion map over the face crop, JET colours on a fixed scale: blue = no drop, red >= OCC_SCALE."""
        heat = colormaps["jet"](np.clip(self.occlusion_map(result) / OCC_SCALE, 0, 1))[..., :3]
        rgb = result.crop.permute(1, 2, 0).numpy() / 255.0
        return Image.fromarray((255 * (0.5 * rgb + 0.5 * heat)).astype(np.uint8))
