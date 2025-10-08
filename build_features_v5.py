# build_pqc_from_manifests_v4.py
import os, csv, argparse, json
import numpy as np
import soundfile as sf
from joblib import dump as joblib_dump
from cnn_adapter import load_cnn, embed_waveform
from q_eval_pqc_v3 import QuantumHeadV3

def read_wav_mono(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype("float32")
    return wav, sr

def frame_samples(n, sr, seg_sec, hop_sec):
    seg = int(round(seg_sec * sr))
    hop = int(round(hop_sec * sr))
    if n <= seg:
        return [(0, n)]
    starts = list(range(0, n - seg + 1, hop))
    if starts[-1] != n - seg:
        starts.append(n - seg)
    return [(s, s + seg) for s in starts]

MAP = {"bonafide":0, "bona-fide":0, "genuine":0, "real":0, "spoof":1, "spoofed":1, "fake":1}

def load_manifest(man_path):
    rows = []
    with open(man_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            y = MAP[str(r.get("label_text", r.get("label", ""))).strip().lower()]
            rows.append((r["path"], y))
    return rows

def build_split(rows, bundle, pqc, seg_sec, hop_sec):
    Z_list, y_list, files = [], [], []
    for i, (wav_path, y) in enumerate(rows, 1):
        wav, sr = read_wav_mono(wav_path)
        spans = frame_samples(len(wav), sr, seg_sec, hop_sec)
        z_segs = []
        for (a, b) in spans:
            seg = wav[a:b]
            emb = embed_waveform(bundle, seg, sr=sr, target_sr=16000).astype("float32")
            x = emb.reshape(1, -1)
            try:
                Z = pqc.transform(x)
            except Exception:
                pqc_fb = QuantumHeadV3(
                    mode="vqc", n_qubits=pqc.n_qubits, layers=pqc.layers, tiles=pqc.tiles,
                    angle_scale=pqc.angle_scale, shots=None
                )
                Z = pqc_fb.transform(x)
            z_segs.append(Z)
        Z_all = np.concatenate(z_segs, axis=0)
        Z = Z_all.mean(axis=0, keepdims=True)  # pooled (1, D)
        Z_list.append(Z[0]); y_list.append(int(y)); files.append(wav_path)
        if (i % 200) == 0:
            print(f"[{i}/{len(rows)}] built...")
    return np.stack(Z_list, axis=0), np.array(y_list, dtype=int), files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--dev-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--seg-sec", type=float, default=4.0)
    ap.add_argument("--hop-sec", type=float, default=2.0)
    ap.add_argument("--tiles", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--angle-scale", type=float, default=1.0)
    ap.add_argument("--shots", type=int, default=0)  # analytic
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # IMPORTANT: standardize on no external cfg (matches your current predictor)
    bundle = load_cnn(args.cnn_ckpt, None)

    shots = None if args.shots <= 0 else int(args.shots)
    pqc = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=args.layers, tiles=args.tiles,
        angle_scale=args.angle_scale, shots=shots
    )

    train_rows = load_manifest(args.train_manifest)
    dev_rows   = load_manifest(args.dev_manifest)

    print("Building TRAIN PQC features...")
    Ztr, ytr, ftr = build_split(train_rows, bundle, pqc, args.seg_sec, args.hop_sec)
    print("Building DEV PQC features...")
    Zdv, ydv, fdv = build_split(dev_rows, bundle, pqc, args.seg_sec, args.hop_sec)

    np.save(os.path.join(args.out, "Z_train_vqc.npy"), Ztr)
    np.save(os.path.join(args.out, "y_train.npy"), ytr)
    np.save(os.path.join(args.out, "Z_dev_vqc.npy"), Zdv)
    np.save(os.path.join(args.out, "y_dev.npy"), ydv)
    # Save file lists for sanity
    with open(os.path.join(args.out,"files_train.json"),"w",encoding="utf-8") as f: json.dump(ftr, f, indent=2)
    with open(os.path.join(args.out,"files_dev.json"),"w",encoding="utf-8") as f: json.dump(fdv, f, indent=2)

    print("Done. Shapes:", Ztr.shape, Zdv.shape)

if __name__ == "__main__":
    main()
