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
    test_dir: Path = ROOT / "photos" / "test"       # held-out test photos of you, from occasions not in photos/me/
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
    # the test photos of the author come from photos/test/ (occasions not in photos/me/)
    me_val_fraction: float = 0.25   # share of photos/me *sessions* used to choose the threshold
    lfw_val_fraction: float = 0.20  # share of LFW *identities* for validation
    lfw_test_fraction: float = 0.30 # share of LFW *identities* for the final test; the rest trains
    lfw_url: str = "https://ndownloader.figshare.com/files/5976018"   # lfw.tgz, mirror used by scikit-learn
    lfw_sha256: str = "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"
    seed: int = 42
    repeats: int = 20               # repeated random session splits, to average out the small validation set

    # --- decision ------------------------------------------------------------
    target_far: float = 0.01      # threshold is set on validation so that at most 1% of strangers pass
    mirror: bool = False          # True: embedding = average of face and mirror image (tested: no measurable gain)

    # --- photo collection targets (checked by check_setup.py) ----------------
    min_me_photos: int = 80
    goal_me_photos: int = 150
    min_sessions: int = 10


CFG = Config()

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
