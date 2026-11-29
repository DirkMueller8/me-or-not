"""Step 0: check the environment and take stock of the photos.

1. GPU and library versions
2. Face detector (MTCNN) and face network (InceptionResnetV1, pretrained on VGGFace2) load and run on the GPU
3. Inventory of photos/me/<session>/ and photos/others/<person>/ against the collection targets in config.py

Usage:  python src/check_setup.py            (add --no-models to skip step 2)
"""
import argparse
import sys
from collections import Counter

import torch

from config import CFG, IMAGE_SUFFIXES

sys.stdout.reconfigure(line_buffering=True)


def check_gpu():
    import torchvision
    print(f"torch {torch.__version__} | torchvision {torchvision.__version__}")
    if not torch.cuda.is_available():
        print("!! CUDA not available: everything will run on the CPU (slow but possible)")
        return torch.device("cpu")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    return torch.device("cuda")


def check_models(device):
    from facenet_pytorch import MTCNN, InceptionResnetV1
    from PIL import Image

    mtcnn = MTCNN(image_size=CFG.face_size, margin=CFG.face_margin, device=device, keep_all=True)
    net = InceptionResnetV1(pretrained="vggface2").eval().to(device)  # downloads ~110 MB on first use
    blank = Image.new("RGB", (640, 480), (128, 128, 128))
    boxes, probs = mtcnn.detect(blank)
    print(f"MTCNN ok (found {0 if boxes is None else len(boxes)} faces in a blank image, as expected)")
    with torch.no_grad():
        emb = net(torch.randn(2, 3, CFG.face_size, CFG.face_size, device=device))
    print(f"InceptionResnetV1 ok: embedding shape {tuple(emb.shape)}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters")


def images_in(folder):
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]


def inventory():
    print(f"\nPhotos of you: {CFG.me_dir}")
    if not CFG.me_dir.exists():
        print("  folder missing")
        return
    loose = [p for p in CFG.me_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    if loose:
        print(f"  !! {len(loose)} photos lie directly in photos/me/. Move them into session subfolders.")
    sessions = Counter()
    for d in sorted(p for p in CFG.me_dir.iterdir() if p.is_dir()):
        sessions[d.name] = len(images_in(d))
    for name, n in sessions.items():
        print(f"  {name:<40} {n:4d}")
    total = sum(sessions.values())
    biggest = max(sessions.values(), default=0)
    print(f"  {'total':<40} {total:4d} photos in {len(sessions)} sessions")

    ok = True
    if total < CFG.min_me_photos:
        print(f"  -> need at least {CFG.min_me_photos} photos (goal {CFG.goal_me_photos}); {CFG.min_me_photos - total} to go")
        ok = False
    elif total < CFG.goal_me_photos:
        print(f"  -> enough to start; {CFG.goal_me_photos} would make the test results tighter")
    if len(sessions) < CFG.min_sessions:
        print(f"  -> need at least {CFG.min_sessions} sessions; {CFG.min_sessions - len(sessions)} to go")
        ok = False
    if total and biggest > 0.25 * total:
        print("  -> one session holds more than 25% of all photos; add more variety")
    if ok:
        print("  -> collection targets met")

    n_test = len(images_in(CFG.test_dir)) if CFG.test_dir.exists() else 0
    print(f"\nTest photos of you: {n_test} in {CFG.test_dir} (goal 60-100, only from occasions not in photos/me/)")

    others = [d for d in CFG.others_dir.iterdir() if d.is_dir()] if CFG.others_dir.exists() else []
    n_others = sum(len(images_in(d)) for d in others)
    print(f"\nOptional hard negatives: {n_others} photos of {len(others)} people in {CFG.others_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-models", action="store_true")
    args = ap.parse_args()
    dev = check_gpu()
    if not args.no_models:
        check_models(dev)
    inventory()
