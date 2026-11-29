"""Load face embeddings and build the splits.

Author ("me"):   photos/me/<session>/      -> training + validation, split by session
                 photos/test/<occasion>/   -> final test only
Relatives:       photos/others/<person>/   -> final test only (too few photos to train on)
Strangers:       LFW                       -> training / validation / test, split by identity
"""
from dataclasses import dataclass

import numpy as np
import torch

from config import CFG


@dataclass
class Faces:
    emb: np.ndarray        # [N, 512], L2-normalised
    group: np.ndarray      # identity / session / occasion
    file: np.ndarray
    face_px: np.ndarray

    def __len__(self):
        return len(self.emb)

    def take(self, mask):
        return Faces(self.emb[mask], self.group[mask], self.file[mask], self.face_px[mask])


def _key(mirror):
    return "emb_mirror" if (CFG.mirror if mirror is None else mirror) else "emb"


def _from_records(records, group, key):
    rows = [(r["faces"][r["chosen"]], r) for r in records if r["group"] == group and r["chosen"] is not None]
    if not rows:
        return Faces(np.zeros((0, 512), np.float32), np.array([]), np.array([]), np.array([]))
    return Faces(np.stack([f[key].numpy() for f, _ in rows]),
                 np.array([r["identity"] for _, r in rows]),
                 np.array([r["file"] for _, r in rows]),
                 np.array([f["face_px"] for f, _ in rows]))


def load_own(mirror=None):
    """Faces from detect_faces.py: (me, test, others). mirror=None uses CFG.mirror."""
    records = torch.load(CFG.faces_dir / "faces.pt", weights_only=False)
    return tuple(_from_records(records, g, _key(mirror)) for g in ("me", "test", "others"))


def load_lfw(mirror=None):
    d = torch.load(CFG.data_dir / "lfw_embeddings.pt", weights_only=False)
    return Faces(d[_key(mirror)].numpy(), np.array(d["identity"]), np.array(d["file"]), np.array(d["face_px"]))


def split_lfw(lfw, seed=CFG.seed):
    """Split strangers by identity, so no person appears in two splits."""
    ids = np.unique(lfw.group)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val, n_test = round(len(ids) * CFG.lfw_val_fraction), round(len(ids) * CFG.lfw_test_fraction)
    val_ids, test_ids = set(ids[:n_val]), set(ids[n_val:n_val + n_test])
    is_val = np.array([g in val_ids for g in lfw.group])
    is_test = np.array([g in test_ids for g in lfw.group])
    return lfw.take(~is_val & ~is_test), lfw.take(is_val), lfw.take(is_test)


def split_me(me, mode, seed):
    """Boolean mask of validation photos.

    session: whole sessions go to validation (honest)
    random:  individual photos, same number as a session split would give (leaky)
    marked:  the author's own t/v file-name prefixes (mixes sessions, also leaky)
    """
    rng = np.random.default_rng(seed)
    if mode == "marked":
        return np.array([f.startswith("v") for f in me.file])
    sessions = np.unique(me.group)
    rng.shuffle(sessions)
    val_sessions = set(sessions[:round(len(sessions) * CFG.me_val_fraction)])
    mask = np.array([g in val_sessions for g in me.group])
    if mode == "session":
        return mask
    if mode == "random":
        idx = rng.permutation(len(me))[:mask.sum()]
        out = np.zeros(len(me), bool)
        out[idx] = True
        return out
    raise ValueError(mode)
