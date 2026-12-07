# extract_wiener_embeddings.py
import os, argparse
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model
from codecfake_part.model import W2VAASIST
from asvspoof_dataset import load_asvspoof_manifest
from noise_transforms import add_awgn
from scipy import signal

def apply_wiener_filter(wav):
    return signal.wiener(wav).astype(np.float32)

def read_wav_mono(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1: wav = wav.mean(axis=1).astype("float32")
    return wav, sr

def frame_samples(n, sr, seg_sec, hop_sec):
    seg = int(round(seg_sec * sr))
    hop = int(round(hop_sec * sr))
    if n <= seg: return [(0, n)]
    starts = list(range(0, n - seg + 1, hop))
    if starts[-1] != n - seg: starts.append(n - seg)
    return [(s, s + seg) for s in starts]

def process_wiener_chunks(rows, ssl_extractor, model, device, out_dir, seg_sec, hop_sec, snr_db, limit, chunk_size=2000):
    os.makedirs(out_dir, exist_ok=True)
    if limit is not None: rows = rows[:limit]
    total_files = len(rows)
    Z_chunk, y_chunk = [], []
    chunk_idx = 0
    
    ssl_extractor.eval()
    model.eval()
    
    for i, (wav_path, y) in enumerate(rows, 1):
        try:
            wav, sr = read_wav_mono(wav_path)
            
            # Add noise and apply Classical Wiener Filter
            if snr_db is not None: wav = add_awgn(wav, snr_db=snr_db)
            wav = apply_wiener_filter(wav)

            spans = frame_samples(len(wav), sr, seg_sec, hop_sec)
            emb_segs = []
            with torch.no_grad():
                for (a, b) in spans:
                    seg = wav[a:b]
                    target_len = int(seg_sec * sr)
                    if len(seg) < target_len:
                        seg = np.pad(seg, (0, target_len - len(seg)), 'constant')
                    else:
                        seg = seg[:target_len]
                    seg_tensor = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).to(device)
                    ssl_out = ssl_extractor(seg_tensor).last_hidden_state
                    x = ssl_out.transpose(1, 2).unsqueeze(1)
                    last_hidden, _ = model(x)
                    emb = last_hidden.cpu().numpy().astype("float32")
                    emb_segs.append(emb)
                
            emb_all = np.concatenate(emb_segs, axis=0)
            Z_chunk.append(emb_all.mean(axis=0, keepdims=True)[0])
            y_chunk.append(int(y))
            
        except Exception:
            pass
            
        if i % 10 == 0:
            print(f"Processed [{i}/{total_files}] files with Wiener Filter...")
            
        if len(Z_chunk) >= chunk_size or i == total_files:
            np.save(os.path.join(out_dir, f"Z_wiener_chunk_{chunk_idx}.npy"), np.stack(Z_chunk, axis=0))
            np.save(os.path.join(out_dir, f"y_wiener_chunk_{chunk_idx}.npy"), np.array(y_chunk, dtype=int))
            print(f"--- Saved Wiener Chunk {chunk_idx} ---")
            Z_chunk, y_chunk = [], []
            chunk_idx += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol-txt", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--snr", type=float, default=10)
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ssl_extractor = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device)
    model = W2VAASIST().to(device)
    model.load_state_dict(torch.load(args.cnn_ckpt, map_location=device, weights_only=True))
    
    eval_rows = load_asvspoof_manifest(args.protocol_txt, args.audio_dir)
    print("Starting Classical Wiener Filter Ablation...")
    process_wiener_chunks(eval_rows, ssl_extractor, model, device, args.out, 4.0, 2.0, args.snr, args.limit)

if __name__ == "__main__":
    main()