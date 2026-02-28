# extract_eval_embeddings.py
import os, argparse, json
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model
from codecfake_part.model import W2VAASIST
from asvspoof_dataset import load_asvspoof_manifest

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

def process_in_chunks(rows, ssl_extractor, model, device, out_dir, seg_sec, hop_sec, chunk_size=5000):
    os.makedirs(out_dir, exist_ok=True)
    total_files = len(rows)
    Z_chunk, y_chunk, files_chunk = [], [], []
    chunk_idx = 0
    
    # Set both models to strictly evaluation mode
    ssl_extractor.eval()
    model.eval()
    
    for i, (wav_path, y) in enumerate(rows, 1):
        try:
            wav, sr = read_wav_mono(wav_path)
            spans = frame_samples(len(wav), sr, seg_sec, hop_sec)
            
            emb_segs = []
            # Disable gradients to save massive amounts of VRAM during extraction
            with torch.no_grad():
                for (a, b) in spans:
                    seg = wav[a:b]
                    
                    # Pad/truncate to exactly match the 4-second training length
                    target_len = int(seg_sec * sr)
                    if len(seg) < target_len:
                        seg = np.pad(seg, (0, target_len - len(seg)), 'constant')
                    else:
                        seg = seg[:target_len]
                        
                    # Push tensor to the RTX 3080 Ti
                    wav_tensor = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).to(device)
                    
                    # 1. Pass through frozen HuggingFace XLS-R
                    ssl_out = ssl_extractor(wav_tensor).last_hidden_state
                    
                    # 2. Reshape for AASIST backend: (Batch, 1, 1024, Frames)
                    x = ssl_out.transpose(1, 2).unsqueeze(1)
                    
                    # 3. Extract the classical features right before the classification layer
                    last_hidden, _ = model(x)
                    
                    # Pull back to CPU to save as numpy array
                    emb = last_hidden.cpu().numpy().astype("float32")
                    emb_segs.append(emb)
                
            # Pool all segments for this file
            emb_all = np.concatenate(emb_segs, axis=0)
            emb_mean = emb_all.mean(axis=0, keepdims=True) 
            
            Z_chunk.append(emb_mean[0])
            y_chunk.append(int(y))
            files_chunk.append(wav_path)
            
        except Exception as e:
            print(f"Skipping {wav_path} due to error: {e}")
            
        if i % 100 == 0:
            print(f"Processed [{i}/{total_files}] files...")
            
        # Save chunk to disk to prevent RAM overflow
        if len(Z_chunk) >= chunk_size or i == total_files:
            Z_arr = np.stack(Z_chunk, axis=0)
            y_arr = np.array(y_chunk, dtype=int)
            
            np.save(os.path.join(out_dir, f"Z_eval_classical_chunk_{chunk_idx}.npy"), Z_arr)
            np.save(os.path.join(out_dir, f"y_eval_chunk_{chunk_idx}.npy"), y_arr)
            
            with open(os.path.join(out_dir, f"files_eval_chunk_{chunk_idx}.json"), "w") as f:
                json.dump(files_chunk, f, indent=2)
                
            print(f"--- Saved Chunk {chunk_idx} to {out_dir} ---")
            
            # Reset arrays for the next chunk
            Z_chunk, y_chunk, files_chunk = [], [], []
            chunk_idx += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol-txt", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--seg-sec", type=float, default=4.0)
    ap.add_argument("--hop-sec", type=float, default=2.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting features on device: {device}")

    print("Loading HuggingFace XLS-R 300M model...")
    ssl_extractor = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device)
    
    print("Loading trained W2V-AASIST backend weights...")
    model = W2VAASIST().to(device)
    # This safely loads the state_dict we generated during training!
    model.load_state_dict(torch.load(args.cnn_ckpt, map_location=device, weights_only=True))

    eval_rows = load_asvspoof_manifest(args.protocol_txt, args.audio_dir)
    
    print("Starting classical feature extraction...")
    process_in_chunks(eval_rows, ssl_extractor, model, device, args.out, args.seg_sec, args.hop_sec)
    print("All chunks processed successfully.")

if __name__ == "__main__":
    main()