# train_cnn_backbone.py
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import numpy as np
from tqdm import tqdm
from transformers import Wav2Vec2Model

# Import your model architecture
from codecfake_part.model import W2VAASIST

class ASVspoofTrainDataset(Dataset):
    def __init__(self, protocol_file, audio_dir, segment_length=64000):
        """
        segment_length: 64000 samples = 4 seconds at 16kHz
        """
        self.audio_dir = audio_dir
        self.segment_length = segment_length
        self.data = []
        
        print(f"Loading protocol: {protocol_file}")
        with open(protocol_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    file_name = parts[1]
                    label = 0 if parts[4].lower() == 'bonafide' else 1
                    self.data.append((file_name, label))
                    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_name, label = self.data[idx]
        wav_path = os.path.join(self.audio_dir, f"{file_name}.flac")
        
        try:
            wav, sr = sf.read(wav_path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1) # mix down to mono
                
            # Pad or truncate to exact segment length (4 seconds)
            if len(wav) < self.segment_length:
                pad_len = self.segment_length - len(wav)
                wav = np.pad(wav, (0, pad_len), 'constant')
            else:
                wav = wav[:self.segment_length]
                
            # Transformers expect 1D arrays per batch item for raw audio
            return torch.tensor(wav, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            # Fallback for corrupted files
            return torch.zeros(self.segment_length, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-txt", default=r"data\LA\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt")
    parser.add_argument("--audio-dir", default=r"data\LA\LA\ASVspoof2019_LA_train\flac")
    parser.add_argument("--out-dir", default="checkpoints", help="Local folder to save new .pth weights")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Dataset & DataLoader
    dataset = ASVspoofTrainDataset(args.protocol_txt, args.audio_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    print("Loading HuggingFace XLS-R 300M model...")
    ssl_extractor = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device)
    
    # Freeze the SSL model to save VRAM and compute
    for param in ssl_extractor.parameters():
        param.requires_grad = False
    ssl_extractor.eval() # Keep dropout disabled for the frozen part

    print("Initializing AASIST Backend...")
    model = W2VAASIST().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    
    # ASVspoof is imbalanced. We weigh the Bonafide (0) class heavier.
    weights = torch.tensor([9.0, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    # Modern Mixed Precision Scaler
    scaler = torch.amp.GradScaler('cuda')

    print("Starting Training...")
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        for waveforms, labels in pbar:
            waveforms, labels = waveforms.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with Automatic Mixed Precision
            with torch.amp.autocast('cuda'):
                # 1. Extract 1024-D features from frozen XLS-R
                with torch.no_grad():
                    ssl_out = ssl_extractor(waveforms).last_hidden_state # Shape: (B, T, 1024)
                
                # 2. Reshape to match your AASIST input expectations: (Batch, Channel, Feat_Dim, Frames)
                # From (B, T, 1024) -> (B, 1024, T) -> (B, 1, 1024, T)
                x = ssl_out.transpose(1, 2).unsqueeze(1)
                
                # 3. Pass through AASIST
                _, outputs = model(x) 
                loss = criterion(outputs, labels)
                
            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            pbar.set_postfix(loss=(running_loss / (pbar.n + 1)))

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch} Complete. Average Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(args.out_dir, "best_w2v_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved new best model to {save_path}")

if __name__ == "__main__":
    main()