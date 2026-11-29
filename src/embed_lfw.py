"""Step 2: download Labeled Faces in the Wild (LFW) and compute a FaceNet embedding for every stranger face.

LFW: 13,233 photos (250 x 250 px) of 5,749 people, each photo centred on the named person.
The same detector, crop and network as in detect_faces.py are used, so strangers and the author
are processed identically. Where a photo contains several faces, the one closest to the centre is used.

Output (local, gitignored):  data/lfw_embeddings.pt  {emb, emb_mirror [N,512], identity [N], file [N], face_px [N]}
Usage:  python src/embed_lfw.py
"""
import hashlib
import sys
import tarfile

import requests
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from facenet_pytorch.models.utils.detect_face import extract_face
from PIL import Image
from tqdm import tqdm

from config import CFG
from detect_faces import embed

sys.stdout.reconfigure(line_buffering=True)
LFW_DIR = CFG.data_dir / "lfw"
ARCHIVE = LFW_DIR / "lfw.tgz"
OUT = CFG.data_dir / "lfw_embeddings.pt"
BATCH = 64


def download():
    LFW_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"downloading {CFG.lfw_url} (about 180 MB)")
        with requests.get(CFG.lfw_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = ARCHIVE.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            tmp.rename(ARCHIVE)
    h = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if h != CFG.lfw_sha256:
        raise SystemExit(f"checksum mismatch for {ARCHIVE}: {h}")
    root = LFW_DIR / "lfw"
    if not root.exists():
        with tarfile.open(ARCHIVE) as tf:
            tf.extractall(LFW_DIR, filter="data")   # 'data' filter blocks unsafe paths in the archive
    return root


def main():
    root = download()
    files = sorted(root.glob("*/*.jpg"))
    print(f"{len(files)} photos of {len({f.parent.name for f in files})} people")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # same settings as detect_faces.py
    mtcnn = MTCNN(keep_all=True, device=dev, min_face_size=15, thresholds=[0.5, 0.6, 0.6])
    net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

    embs, mirrors, idents, names, sizes, missing = [], [], [], [], [], 0
    for i in tqdm(range(0, len(files), BATCH), desc="LFW", mininterval=5):
        chunk = files[i:i + BATCH]
        imgs = [Image.open(f).convert("RGB") for f in chunk]
        boxes, probs = mtcnn.detect(imgs)
        crops, keep = [], []
        for f, img, b, p in zip(chunk, imgs, boxes, probs):
            if b is None:
                missing += 1
                continue
            ok = [k for k in range(len(b)) if p[k] is not None and p[k] >= CFG.min_detect_prob]
            if not ok:
                missing += 1
                continue
            cx, cy = img.width / 2, img.height / 2
            k = min(ok, key=lambda k: ((b[k][0] + b[k][2]) / 2 - cx) ** 2 + ((b[k][1] + b[k][3]) / 2 - cy) ** 2)
            box = b[k].tolist()
            crops.append(extract_face(img, box, image_size=CFG.face_size, margin=CFG.face_margin))
            keep.append((f, round(min(box[2] - box[0], box[3] - box[1]))))
        if not crops:
            continue
        e, m = embed(net, torch.stack(crops).to(dev))
        embs.append(e)
        mirrors.append(m)
        for f, px in keep:
            idents.append(f.parent.name)
            names.append(f.name)
            sizes.append(px)

    emb = torch.cat(embs)
    torch.save({"emb": emb, "emb_mirror": torch.cat(mirrors), "identity": idents, "file": names, "face_px": sizes}, OUT)
    print(f"saved {OUT}: {len(emb)} faces of {len(set(idents))} people; no face found in {missing} photos")


if __name__ == "__main__":
    main()
