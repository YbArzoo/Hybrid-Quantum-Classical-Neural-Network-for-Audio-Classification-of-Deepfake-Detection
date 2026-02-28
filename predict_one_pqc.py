# predict_one_pqc.py  (multi-segment, pooled; same shots/tiles/layers)
import os, json, argparse, numpy as np
import soundfile as sf
from joblib import load as joblib_load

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
        return [(0, n)]  # whole utterance
    starts = list(range(0, n - seg + 1, hop))
    if starts[-1] != n - seg:
        starts.append(n - seg)
    return [(s, s + seg) for s in starts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--inferpack", required=True)
    ap.add_argument("--pca", default=None)
    ap.add_argument("--tiles", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--angle-scale", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--xlsr-dir", default=os.environ.get("XLSR_LOCAL_DIR"))
    ap.add_argument("--cnn-cfg", default=None, help="CNN config YAML/JSON used during feature build")


    # NEW: segmenting params (tune to your training config)
    ap.add_argument("--seg-sec", type=float, default=4.0, help="segment length in seconds")
    ap.add_argument("--hop-sec", type=float, default=2.0, help="hop between segments in seconds")
    args = ap.parse_args()

    if args.xlsr_dir:
        os.environ["XLSR_LOCAL_DIR"] = args.xlsr_dir
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 1) Load CNN + audio
    bundle = load_cnn(args.cnn_ckpt, args.cnn_cfg)
    wav, sr = read_wav_mono(args.wav)

    # 2) Build PQC head (shots=None means analytic)
    shots = None if (args.shots is None or int(args.shots) <= 0) else int(args.shots)
    pqc = QuantumHeadV3(
        mode="vqc",
        n_qubits=8,
        layers=args.layers,
        tiles=args.tiles,
        angle_scale=args.angle_scale,
        shots=shots,
    )

    # 3) Segment the audio → embed each segment → (PCA) → PQC → pool
    spans = frame_samples(len(wav), sr, args.seg_sec, args.hop_sec)
    Z_list = []
    for (a, b) in spans:
        seg = wav[a:b]
        emb = embed_waveform(bundle, seg, sr=sr, target_sr=16000).astype("float32")  # (D,)
        x = emb.reshape(1, -1)
        # (optional PCA)
        # if you trained with PCA before PQC, uncomment:
        # if args.pca:
        #     pca = joblib_load(args.pca)
        #     x = pca.transform(x)
        try:
            Z = pqc.transform(x)  # (1, 128)
        except Exception:
            # rare sampling glitch fallback (if shots>0); retry analytic
            pqc_fb = QuantumHeadV3(
                mode="vqc", n_qubits=8, layers=args.layers, tiles=args.tiles,
                angle_scale=args.angle_scale, shots=None
            )
            Z = pqc_fb.transform(x)
        Z_list.append(Z)

    Z_all = np.concatenate(Z_list, axis=0)   # (T, 128)
    Z = Z_all.mean(axis=0, keepdims=True)    # pooled (1, 128)

    # 4) Load compact head & scalers
    pack = joblib_load(args.inferpack)
    sc_l1, keep, sc2, clf = pack["scaler_l1"], np.array(pack["keep_idx"]), pack["scaler_2"], pack["clf"]
    thr_eer = pack["thr_eer"] if args.threshold is None else float(args.threshold)
    spoof_idx = int(pack.get("spoof_index", 1))
    classes = pack.get("classes", None)

    # 5) Dim match → scale → slice → scale
    target_dim = sc_l1.n_features_in_
    if Z.shape[1] != target_dim:
        Z = Z[:, :target_dim]
    Z1 = sc_l1.transform(Z)
    Z2 = sc2.transform(Z1[:, keep])

    # 6) Probability for SPOOF (correct column)
    proba = clf.predict_proba(Z2)[0]
    p_spoof = float(proba[spoof_idx])

    label_id = int(p_spoof >= thr_eer)             # consistent with saved threshold
    label_text = "spoof" if label_id == 1 else "bonafide"

    out = {
        "file": args.wav,
        "prob_spoof": p_spoof,
        "label": label_text,
        "label_id": label_id,
        "threshold": float(thr_eer),
        "pqc": {"tiles": args.tiles, "layers": args.layers, "shots": args.shots, "angle_scale": args.angle_scale},
        "classes": classes,
        "spoof_index": spoof_idx,
        "segments": len(spans)
    }
    print(json.dumps(out, ensure_ascii=False))
    

if __name__ == "__main__":
    main()
