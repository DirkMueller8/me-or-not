"""Part 2: shared face verifier used by predict.py (command line) and app.py (web app).

    v = FaceVerifier()                 # loads checkpoints/model_centroid.joblib and the face models
    results, ms = v.verify(pil_image)  # one result per detected face
    v.annotate(pil_image, results)     # boxes: green = me, red = not me
    v.gradcam(results[0])              # heatmap: which face regions raised the "me" score

Nothing is written to disk.
"""
import time
from dataclasses import dataclass

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from config import CFG
from detect_faces import build_models, find_faces

GREEN, RED = (0, 138, 23), (236, 70, 71)


@dataclass
class FaceResult:
    box: list          # x1, y1, x2, y2 in the original image
    face_px: int
    score: float       # similarity to "average me" (centroid) or logistic score
    is_me: bool
    crop: torch.Tensor # uint8 3x160x160
    emb: torch.Tensor


class _ScoreTarget:
    """Grad-CAM target: the classifier score computed from the network's embedding output."""

    def __init__(self, w, b):
        self.w, self.b = w, b

    def __call__(self, output):
        return F.normalize(output, dim=-1) @ self.w + self.b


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

    def gradcam(self, result):
        """Heatmap over the 160 px face crop. Layer repeat_2 has an 8x8 grid: coarse but readable."""
        x = ((result.crop.float() - 127.5) / 128.0).unsqueeze(0).to(self.device)
        with GradCAM(model=self.net, target_layers=[self.net.repeat_2]) as cam:
            heat = cam(input_tensor=x, targets=[_ScoreTarget(self._w, self.b)])[0]
        rgb = result.crop.permute(1, 2, 0).numpy().astype(np.float32) / 255.0
        return Image.fromarray(show_cam_on_image(rgb, heat, use_rgb=True))
