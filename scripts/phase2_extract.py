"""Phase 2: re-extraction check on saved train utterances, then dev extraction.

  python scripts/phase2_extract.py check   <LA root> [--n 200]
  python scripts/phase2_extract.py extract <LA root>            (dev only; refuses unless check passed)

check: re-embeds n train utterances (half bonafide, seed 0) and compares them with the saved train
embeddings. Writes results/phase2_reextract_check.json and exits non-zero if min cosine < 0.999.
extract: writes data/embeddings/dev_embeddings/{Z,y,files}_dev_chunk_<i> in protocol order, 5,000 per
chunk, resumable (finished chunks are skipped), then load('dev') re-asserts the counts.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from hqcnn.backbone import CKPT, XLSR_ID, embed_files, load_backbone
from hqcnn.data import EMB_DIR, load, read_protocol
from hqcnn.results import RESULTS, save

CHECK = "phase2_reextract_check"
MIN_COS = 0.999
BATCH = 16  # files per embed_files call


def _config(la_root, **kw):
    return {"la_root": str(la_root), "xlsr": XLSR_ID, "ckpt": str(CKPT),
            "ckpt_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(), **kw}


def _embed(paths, ssl, aasist, log_every=1000):
    out, t0 = [], time.time()
    for j in range(0, len(paths), BATCH):
        out.append(embed_files(paths[j:j + BATCH], ssl, aasist))
        done = j + BATCH
        if done % log_every < BATCH:
            rate = done / (time.time() - t0)
            print(f"  {min(done, len(paths))}/{len(paths)}  {rate:.1f} utt/s  ETA {(len(paths) - done) / rate / 60:.1f} min", flush=True)
    return np.vstack(out)


def check(la_root, n):
    X, y, ids = load("train")
    rng = np.random.default_rng(0)
    pick = np.r_[rng.choice(np.flatnonzero(y == 0), n // 2, replace=False),
                 rng.choice(np.flatnonzero(y == 1), n - n // 2, replace=False)]
    path_of = {r[0]: r[3] for r in read_protocol(la_root, "train")}
    ssl, aasist = load_backbone()
    t0 = time.time()
    E = _embed([path_of[ids[i]] for i in pick], ssl, aasist)
    sec = time.time() - t0
    S = X[pick]
    cos = (E * S).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(S, axis=1))
    rel = np.linalg.norm(E - S, axis=1) / np.linalg.norm(S, axis=1)
    passed = bool(cos.min() >= MIN_COS)
    metrics = {"passed": passed, "n": int(n),
               "cosine": {"min": float(cos.min()), "median": float(np.median(cos)), "mean": float(cos.mean())},
               "relative_l2_error": {"max": float(rel.max()), "median": float(np.median(rel))},
               "max_abs_diff": float(np.abs(E - S).max()), "sec_per_utt": sec / n,
               "worst_utts": [ids[pick[i]] for i in np.argsort(cos)[:5]]}
    path = save(CHECK, _config(la_root, n=n, seed=0, min_cosine=MIN_COS), metrics)
    print(json.dumps(metrics, indent=2), "\n->", path)
    if not passed:
        raise SystemExit(f"FAILED: min cosine {cos.min():.6f} < {MIN_COS}. Stop and report to the user (PLAN.md section 4).")


def extract(la_root, split="dev", chunk=5000):
    rec = RESULTS / f"{CHECK}.json"
    if not rec.exists() or not json.loads(rec.read_text())["metrics"]["passed"]:
        raise SystemExit(f"{rec} missing or failed: run the check first and make sure it passes")
    rows = read_protocol(la_root, split)
    out = EMB_DIR / f"{split}_embeddings"
    out.mkdir(exist_ok=True)
    ssl, aasist = load_backbone()
    t0 = time.time()
    for c in range((len(rows) + chunk - 1) // chunk):
        zf = out / f"Z_{split}_chunk_{c}.npy"
        if zf.exists():
            print(f"chunk {c} exists, skipping")
            continue
        part = rows[c * chunk:(c + 1) * chunk]
        print(f"chunk {c}: {len(part)} utts", flush=True)
        Z = _embed([r[3] for r in part], ssl, aasist)
        np.save(out / f"y_{split}_chunk_{c}.npy", np.array([r[2] for r in part], dtype=np.int32))
        (out / f"files_{split}_chunk_{c}.json").write_text(
            json.dumps([str(r[3].relative_to(la_root)) for r in part], indent=1))
        with open(zf.with_suffix(".tmp"), "wb") as f:  # Z written last and atomically: it marks a finished chunk
            np.save(f, Z)
        os.replace(zf.with_suffix(".tmp"), zf)
    X, y, ids = load(split)  # re-asserts shape and label counts
    assert ids == [r[0] for r in rows], "saved order != protocol order"
    path = save(f"phase2_extract_{split}", _config(la_root, chunk=chunk, batch_files=BATCH),
                {"n": len(X), "bonafide": int((y == 0).sum()), "spoof": int((y == 1).sum()),
                 "minutes_this_run": round((time.time() - t0) / 60, 1)})
    print("done ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "extract"])
    ap.add_argument("la_root")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    check(Path(a.la_root), a.n) if a.mode == "check" else extract(Path(a.la_root))
