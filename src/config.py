"""Central configuration: paths, face-crop settings, split sizes and decision targets.

Everything tunable lives here so experiments are reproducible and easy to compare.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- paths -------------------------------------------------------------
    photos_dir: Path = ROOT / "photos"              # your own photos (never committed)
    me_dir: Path = ROOT / "photos" / "me"           # one subfolder per session: photos/me/<session>/
    others_dir: Path = ROOT / "photos" / "others"   # optional hard negatives: photos/others/<person>/
    data_dir: Path = ROOT / "data"                  # public face dataset (LFW) for "not me"
    faces_dir: Path = ROOT / "faces"                # cached, aligned face crops
    ckpt_dir: Path = ROOT / "checkpoints"           # embeddings, classifiers, results (never committed)
    fig_dir: Path = ROOT / "article" / "figures"

    # --- face detection and cropping ----------------------------------------
    face_size: int = 160          # aligned crop fed to the face network (FaceNet uses 160 x 160)
    face_margin: int = 20         # extra pixels around the detected face box (in the 160 px crop)
    min_face_px: int = 100        # faces smaller than this in the original photo are flagged as unreliable
    min_detect_prob: float = 0.95 # detector confidence needed to accept a face

    # --- splits (by session for "me", by identity for strangers) -------------
    me_val_fraction: float = 0.15   # share of *sessions* used to choose the threshold
    me_test_fraction: float = 0.40  # share of *sessions* held out for the one final test
    lfw_train: int = 2000           # stranger faces per split
    lfw_val: int = 1000
    lfw_test: int = 3000
    seed: int = 42

    # --- decision ------------------------------------------------------------
    target_far: float = 0.001     # threshold is set on validation so that at most 0.1% of strangers pass

    # --- photo collection targets (checked by check_setup.py) ----------------
    min_me_photos: int = 80
    goal_me_photos: int = 150
    min_sessions: int = 10


CFG = Config()

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
