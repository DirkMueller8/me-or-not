"""Step 1: find, crop and check every face in photos/me/ and photos/others/.

For each photo:
  1. MTCNN detects all faces (with detection probability >= min_detect_prob).
  2. Each face is cropped to face_size x face_size (with margin) and embedded with FaceNet.
  3. One face per photo is chosen:
       - photos/me/: photos with a single face define a reference "average me";
         in group photos the face most similar to that reference is chosen.
       - photos/others/: a group photo needs a manual choice (see below); until then the largest face is used.
     A manual choice in faces/choices.csv always wins.

Outputs (all local, gitignored):
  faces/<group>/<identity>/<photo>.jpg   chosen crop per photo
  faces/faces.pt                         every detected face: crop, embedding, box, metadata
  faces/manifest.csv                     one row per photo: chosen face, similarity, flags
  faces/contact_<group>.jpg              contact sheet of the chosen crops, sorted by similarity
  faces/multi_<group>.jpg                group photos: all faces with their index numbers
  faces/choices.csv                      edit to override: group,identity,file,face  (face -1 = drop photo)

Usage:  python src/detect_faces.py
"""
import csv
import re
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from facenet_pytorch.models.utils.detect_face import extract_face
from PIL import Image, ImageDraw, ImageFont, ImageOps

from config import CFG, IMAGE_SUFFIXES

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

sys.stdout.reconfigure(line_buffering=True)

DETECT_MAX_SIDE = 2000   # photos are downscaled to this for detection; crops are cut from the full image
LOW_SIM = 0.40           # cosine similarity to "average me" below which a photo is flagged for checking
GROUPS = {"me": CFG.me_dir, "others": CFG.others_dir, "test": CFG.test_dir}
SIM_GROUPS = ("me", "test")   # groups showing the author: group photos are resolved by similarity to "average me"
CHOICES = CFG.faces_dir / "choices.csv"
GREEN, ORANGE, RED, GREY = (0, 138, 23), (244, 114, 48), (236, 70, 71), (150, 150, 150)


@torch.no_grad()
def embed(net, x):
    """x: face crops [N,3,H,W] in 0..255. Returns (plain, mirror-averaged) L2-normalised embeddings.

    Mirror averaging: a face and its left-right mirror image show the same person
    (unlike traffic signs), so averaging both embeddings removes some pose and lighting noise.
    """
    x = (x - 127.5) / 128.0
    e = F.normalize(net(x), dim=1)
    e_flip = F.normalize(net(torch.flip(x, dims=[3])), dim=1)
    return e.cpu(), F.normalize(e + e_flip, dim=1).cpu()


def load_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # respect camera orientation
    return img.convert("RGB")


def occasion(path):
    """Test photos may lie loose in photos/test/: the occasion is the file name without a trailing '-NN'."""
    return re.sub(r"[-_ ]\d{1,3}$", "", path.stem)


def photos():
    for group, root in GROUPS.items():
        if not root.exists():
            continue
        for f in sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            yield group, occasion(f), f          # loose files (used by photos/test/)
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in IMAGE_SUFFIXES:
                    yield group, d.name, f


def read_choices():
    if not CHOICES.exists():
        CFG.faces_dir.mkdir(parents=True, exist_ok=True)
        CHOICES.write_text("group,identity,file,face\n", encoding="utf-8")
        return {}
    with CHOICES.open(encoding="utf-8") as fh:
        return {(r["group"], r["identity"], r["file"]): int(r["face"]) for r in csv.DictReader(fh) if r.get("face")}


def build_models(device):
    """Face detector and face network, with the settings used throughout the project."""
    # a small min_face_size gives a finer image pyramid, which also makes large close-ups reliable;
    # looser stage thresholds than the defaults (0.6, 0.7, 0.7); the final acceptance is still min_detect_prob
    mtcnn = MTCNN(keep_all=True, device=device, min_face_size=15, thresholds=[0.5, 0.6, 0.6])
    net = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return mtcnn, net


def find_faces(mtcnn, net, img, device):
    """All faces in a PIL image: box, detection probability, size, 160 px crop and embeddings."""
    for side in (DETECT_MAX_SIDE, 800, 500):   # retry smaller: very large close-ups are found more easily
        scale = min(1.0, side / max(img.size))
        small = img.resize((round(img.width * scale), round(img.height * scale))) if scale < 1 else img
        boxes, probs = mtcnn.detect(small)
        if boxes is not None and any(p is not None and p >= CFG.min_detect_prob for p in probs):
            break
    faces = []
    if boxes is not None:
        for box, p in zip(boxes, probs):
            if p is None or p < CFG.min_detect_prob:
                continue
            box = (box / scale).tolist()
            crop = extract_face(img, box, image_size=CFG.face_size, margin=CFG.face_margin)  # float 0..255, CxHxW
            faces.append({"box": [round(v, 1) for v in box], "prob": float(p),
                          "face_px": round(min(box[2] - box[0], box[3] - box[1])), "crop": crop.byte()})
    if faces:
        x = torch.stack([f["crop"].float() for f in faces]).to(device)
        emb, emb_mirror = embed(net, x)
        for f, e, m in zip(faces, emb, emb_mirror):
            f["emb"], f["emb_mirror"] = e, m
    return faces


def detect_all(device):
    mtcnn, net = build_models(device)
    records = []
    for group, ident, path in photos():
        img = load_rgb(path)
        faces = find_faces(mtcnn, net, img, device)
        records.append({"group": group, "identity": ident, "file": path.name, "role": path.stem[:1],
                        "size": list(img.size), "faces": faces})
        print(f"{group}/{ident}/{path.name}: {len(faces)} face(s)")
    return records


def choose(records, choices):
    singles = [r["faces"][0]["emb"] for r in records if r["group"] == "me" and len(r["faces"]) == 1]
    ref = F.normalize(torch.stack(singles).mean(0), dim=0) if len(singles) >= 3 else None
    for r in records:
        r["chosen"], r["sim"], r["flags"] = None, None, []
        for f in r["faces"]:
            f["sim"] = float(f["emb"] @ ref) if ref is not None else None
        key = (r["group"], r["identity"], r["file"])
        if key in choices:
            k = choices[key]
            if k == -1:
                r["flags"].append("dropped manually")
                continue
            if 0 <= k < len(r["faces"]):
                r["chosen"] = k
                r["flags"].append("manual")
            else:
                r["flags"].append(f"manual face {k} does not exist")
        if not r["faces"]:
            r["flags"].append("no face found")
            continue
        if r["chosen"] is None:
            if len(r["faces"]) == 1:
                r["chosen"] = 0
            elif r["group"] in SIM_GROUPS and ref is not None:
                r["chosen"] = max(range(len(r["faces"])), key=lambda i: r["faces"][i]["sim"])
                r["flags"].append(f"auto-chosen from {len(r['faces'])} faces")
            else:
                r["chosen"] = max(range(len(r["faces"])), key=lambda i: r["faces"][i]["face_px"])
                r["flags"].append(f"largest of {len(r['faces'])} faces, please choose")
        f = r["faces"][r["chosen"]]
        r["sim"] = f["sim"]
        if f["face_px"] < CFG.min_face_px:
            r["flags"].append(f"small face ({f['face_px']} px)")
        if r["group"] in SIM_GROUPS and f["sim"] is not None and f["sim"] < LOW_SIM:
            r["flags"].append("low similarity: is this you?")
    return ref


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def tile(crop, caption, colour, label=None):
    s = CFG.face_size
    t = Image.new("RGB", (s + 8, s + 30), "white")
    t.paste(Image.fromarray(crop.permute(1, 2, 0).numpy()), (4, 4))
    d = ImageDraw.Draw(t)
    d.rectangle([1, 1, s + 6, s + 6], outline=colour, width=3)
    d.text((4, s + 9), caption, fill=(25, 25, 25), font=font(12))
    if label is not None:
        d.rectangle([4, 4, 30, 26], fill=colour)
        d.text((9, 6), str(label), fill="white", font=font(16))
    return t


def grid(tiles, cols, path, title):
    if not tiles:
        return
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + 16, rows * h + 50), "white")
    ImageDraw.Draw(sheet).text((8, 12), title, fill=(25, 25, 25), font=font(18))
    for i, t in enumerate(tiles):
        sheet.paste(t, (8 + (i % cols) * w, 44 + (i // cols) * h))
    sheet.save(path, quality=90)
    print(f"saved {path}")


def short(r):
    ident = r["identity"].replace("session-", "s")
    return f"{ident}/{Path(r['file']).stem}"


def write_outputs(records):
    out = CFG.faces_dir
    for r in records:
        if r["chosen"] is not None:
            d = out / r["group"] / r["identity"]
            d.mkdir(parents=True, exist_ok=True)
            crop = r["faces"][r["chosen"]]["crop"]
            Image.fromarray(crop.permute(1, 2, 0).numpy()).save(d / (Path(r["file"]).stem + ".jpg"), quality=95)
    torch.save(records, out / "faces.pt")

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "identity", "file", "role", "n_faces", "chosen", "face_px", "prob", "sim", "flags"])
        for r in records:
            f = r["faces"][r["chosen"]] if r["chosen"] is not None else None
            w.writerow([r["group"], r["identity"], r["file"], r["role"], len(r["faces"]),
                        "" if f is None else r["chosen"], "" if f is None else f["face_px"],
                        "" if f is None else round(f["prob"], 4),
                        "" if r["sim"] is None else round(r["sim"], 3), "; ".join(r["flags"])])

    for group in GROUPS:
        rs = [r for r in records if r["group"] == group]
        if not rs:
            continue
        chosen = sorted((r for r in rs if r["chosen"] is not None), key=lambda r: (r["sim"] is None, r["sim"] or 0))
        tiles = []
        for r in chosen:
            colour = RED if any(x.startswith(("low", "small")) for x in r["flags"]) else \
                ORANGE if any(x.startswith(("auto", "largest")) for x in r["flags"]) else GREEN
            sim = "" if r["sim"] is None else f"  {r['sim']:.2f}"
            tiles.append(tile(r["faces"][r["chosen"]]["crop"], short(r) + sim, colour))
        grid(tiles, 10, out / f"contact_{group}.jpg",
             f"{group}: {len(chosen)} chosen faces, least similar first "
             "(green ok, orange chosen from a group photo, red please check)")

        multi = [r for r in rs if len(r["faces"]) > 1]
        tiles = []
        for r in multi:
            for i, f in enumerate(r["faces"]):
                sim = "" if f["sim"] is None else f"  {f['sim']:.2f}"
                tiles.append(tile(f["crop"], short(r) + sim, GREEN if i == r["chosen"] else GREY, label=i))
        grid(tiles, 8, out / f"multi_{group}.jpg",
             f"{group}: group photos, every face with its number (green = chosen). "
             "Override in faces/choices.csv")


def summarise(records):
    s = {}
    for group in GROUPS:
        rs = [r for r in records if r["group"] == group]
        if not rs:
            continue
        s[group] = {
            "photos": len(rs),
            "identities": len({r["identity"] for r in rs}),
            "no_face": sum(not r["faces"] for r in rs),
            "one_face": sum(len(r["faces"]) == 1 for r in rs),
            "several_faces": sum(len(r["faces"]) > 1 for r in rs),
            "usable": sum(r["chosen"] is not None for r in rs),
            "flagged_small": sum(any(x.startswith("small") for x in r["flags"]) for r in rs),
            "flagged_low_similarity": sum(any(x.startswith("low") for x in r["flags"]) for r in rs),
        }
    (CFG.faces_dir / "detect_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    for r in records:
        if r["flags"] and r["flags"] != ["manual"]:
            print(f"  check {r['group']}/{r['identity']}/{r['file']}: {'; '.join(r['flags'])}")


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = detect_all(dev)
    choose(recs, read_choices())
    write_outputs(recs)
    summarise(recs)
