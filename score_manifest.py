# score_manifest_pqc.py
import os, csv, json, argparse, subprocess, sys

def last_json_line(text: str):
    """Return the last line that looks like a JSON object, else None."""
    for line in reversed(text.strip().splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return s
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--inferpack", required=True)
    ap.add_argument("--tiles", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--shots", type=int, default=256)  # 0 => analytic
    ap.add_argument("--angle-scale", type=float, default=1.0)
    ap.add_argument("--xlsr-dir", default=os.environ.get("XLSR_LOCAL_DIR"))
    ap.add_argument("--cnn-cfg", default=None, help="CNN config YAML/JSON to pass to predict_one_pqc.py")
    # NEW: pass-throughs to predict_one_pqc.py
    ap.add_argument("--pca", default=None, help="optional PCA joblib used before PQC")
    ap.add_argument("--seg-sec", type=float, default=4.0, help="segment length in seconds")
    ap.add_argument("--hop-sec", type=float, default=2.0, help="hop between segments in seconds")
    args = ap.parse_args()

    # Read manifest once
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows_in = list(csv.DictReader(f))

    out_rows = []
    N = len(rows_in)

    for i, r in enumerate(rows_in, start=1):
        wav = r["path"]

        cmd = [
            sys.executable, "predict_one_pqc.py",
            "--wav", wav,
            "--cnn-ckpt", args.cnn_ckpt,
            "--inferpack", args.inferpack,
            "--tiles", str(args.tiles),
            "--layers", str(args.layers),
            "--shots", str(args.shots),
            "--angle-scale", str(args.angle_scale),
            "--seg-sec", str(args.seg_sec),
            "--hop-sec", str(args.hop_sec),
        ]
        if args.pca:
            cmd.extend(["--pca", args.pca])

        if args.cnn_cfg:
            cmd.extend(["--cnn-cfg", args.cnn_cfg])

        # Offline HF env if provided
        env = dict(os.environ)
        if args.xlsr_dir:
            env["XLSR_LOCAL_DIR"] = args.xlsr_dir
            env.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            proc_out = subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as e:
            print(f"[{i}/{N}] ERROR for {wav}. Raw output:\n{e.output}\n--- skipping ---")
            continue

        js = last_json_line(proc_out)
        if not js:
            print(f"[{i}/{N}] No JSON found for {wav}. Raw output:\n{proc_out}\n--- skipping ---")
            continue

        try:
            j = json.loads(js)
        except Exception as e:
            print(f"[{i}/{N}] JSON parse fail for {wav}: {e}\n{js}\n--- skipping ---")
            continue

        out_rows.append({
            "file": wav,
            "prob_spoof": j.get("prob_spoof", None),
            "label_pred": j.get("label", j.get("label_id", "")),
        })

        if i % 25 == 0 or i == N:
            print(f"[{i}/{N}] processed...")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "prob_spoof", "label_pred"])
        w.writeheader()
        w.writerows(out_rows)

    print(f"Saved scores to: {args.out}")

if __name__ == "__main__":
    main()
