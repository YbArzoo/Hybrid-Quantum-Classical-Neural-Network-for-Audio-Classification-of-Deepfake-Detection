"""Load the saved 160-D Wav2Vec2-AASIST embeddings. Labels: 0 = bonafide, 1 = spoof.

Every load asserts shape and label counts (PLAN.md section 4). Chunks are paired by their
numeric index, so row i of a noisy set is row i of eval (checked against eval labels).
"""
import json
import re
from pathlib import Path

import numpy as np

EMB_DIR = Path(__file__).resolve().parents[2] / "data" / "embeddings"
DIM = 160

# name -> (folder, n_utts, n_bonafide, n_spoof); noisy sets are the first n_utts rows of eval
SPLITS = {
    "train": ("train_embeddings", 25380, 2580, 22800),
    "dev": ("dev_embeddings", 24844, 2548, 22296),  # extracted in Phase 2
    "eval": ("eval_embeddings", 71237, 7355, 63882),
    "eval_10dB": ("noisy_eval_embeddings_10dB", 71237, 7355, 63882),
    "eval_0dB": ("noisy_eval_embeddings_0dB", 2000, 236, 1764),
    "eval_5dB": ("noisy_eval_embeddings_5dB", 2000, 236, 1764),
    "eval_20dB": ("noisy_eval_embeddings_20dB", 2000, 236, 1764),
    "eval_10dB_QDC": ("noisy_eval_embeddings_10dB_QDC", 2000, 236, 1764),
    "eval_reverb": ("reverb_eval_embeddings", 2000, 236, 1764),
    "eval_wiener": ("wiener_eval_embeddings", 2000, 236, 1764),
}
NOISY = [k for k in SPLITS if k.startswith("eval_")]

# ASVspoof 2019 LA layout under the folder that holds the three partitions
LA_PARTS = {"train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
            "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
            "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt")}


def read_protocol(la_root, part):
    """[(utt_id, attack, label, flac_path)] in protocol order. Line: SPEAKER UTT - ATTACK KEY."""
    la_root = Path(la_root)
    audio_dir, proto = LA_PARTS[part]
    rows = []
    for line in (la_root / "ASVspoof2019_LA_cm_protocols" / proto).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        assert len(parts) == 5 and parts[4] in ("bonafide", "spoof"), f"{proto}: bad line {line!r}"
        utt, attack, key = parts[1], parts[3], parts[4]
        rows.append((utt, attack, int(key == "spoof"), la_root / audio_dir / "flac" / f"{utt}.flac"))
    return rows


def _chunks(folder, prefix):
    """{chunk index: path} for files like <prefix>*_chunk_<i>.<ext>."""
    out = {}
    for f in folder.iterdir():
        m = re.fullmatch(rf"{prefix}.*_chunk_(\d+)\.(npy|json)", f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def load(name):
    """Return (X float32 (N,160), y int64 (N,), ids list[str] | None)."""
    if name not in SPLITS:
        raise KeyError(f"unknown split {name!r}; choose from {list(SPLITS)}")
    sub, n, n_bona, n_spoof = SPLITS[name]
    folder = EMB_DIR / sub
    if not folder.is_dir():
        hint = "extract it in Phase 2" if name == "dev" else f"unzip all_embeddings.zip into {EMB_DIR}"
        raise FileNotFoundError(f"{folder} missing ({hint})")

    zs, ys, fs = _chunks(folder, "Z"), _chunks(folder, "y"), _chunks(folder, "files")
    assert zs and zs.keys() == ys.keys() == set(range(len(zs))), f"{name}: Z/y chunks don't pair up"
    assert not fs or fs.keys() == zs.keys(), f"{name}: file-list chunks don't pair up"

    X, y, ids = [], [], []
    for i in range(len(zs)):
        Xi, yi = np.load(zs[i]), np.load(ys[i])
        assert Xi.ndim == 2 and Xi.shape[1] == DIM and len(Xi) == len(yi), f"{name} chunk {i}: {Xi.shape} vs {yi.shape}"
        X.append(Xi)
        y.append(yi)
        if fs:
            names = json.loads(fs[i].read_text())
            assert len(names) == len(yi), f"{name} chunk {i}: {len(names)} ids vs {len(yi)} labels"
            ids += [Path(p.replace("\\", "/")).stem for p in names]
    X = np.vstack(X).astype(np.float32, copy=False)
    y = np.concatenate(y).astype(np.int64)

    assert X.shape == (n, DIM), f"{name}: X shape {X.shape}, expected {(n, DIM)}"
    assert set(np.unique(y)) <= {0, 1}, f"{name}: labels {np.unique(y)}"
    assert (y == 0).sum() == n_bona and (y == 1).sum() == n_spoof, (
        f"{name}: {(y == 0).sum()} bonafide / {(y == 1).sum()} spoof, expected {n_bona} / {n_spoof}")
    assert np.isfinite(X).all(), f"{name}: non-finite values"
    if ids:
        assert len(set(ids)) == n, f"{name}: duplicate utterance ids"
    if name in NOISY:
        _, ye, _ = load("eval")
        assert np.array_equal(y, ye[:n]), f"{name}: labels don't match the first {n} eval rows"
    return X, y, (ids or None)
