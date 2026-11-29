"""Part 2: command line. Checks every face in the given photos or folders. Nothing is written to disk.

    python src/predict.py path\\to\\photo.jpg
    python src/predict.py path\\to\\folder --method logreg
"""
import argparse
from pathlib import Path

from config import IMAGE_SUFFIXES
from detect_faces import load_rgb
from inference import FaceVerifier


def files(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_SUFFIXES)
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--method", default="centroid", choices=["centroid", "logreg"])
    ap.add_argument("--threshold", type=float, default=None, help="default: the threshold saved with the model")
    args = ap.parse_args()
    v = FaceVerifier(args.method, threshold=args.threshold)
    print(f"{args.method}, threshold {v.threshold:.3f}, {v.device}")
    for f in files(args.paths):
        results, ms = v.verify(load_rgb(f))
        if not results:
            print(f"{f.name}: no face found ({ms:.0f} ms)")
            continue
        verdicts = ", ".join(f"face {i}: {'ME' if r.is_me else 'not me'} {r.score:.2f}"
                             f"{' (small)' if r.face_px < 100 else ''}" for i, r in enumerate(results, 1))
        print(f"{f.name}: {verdicts}  ({ms:.0f} ms)")


if __name__ == "__main__":
    main()
