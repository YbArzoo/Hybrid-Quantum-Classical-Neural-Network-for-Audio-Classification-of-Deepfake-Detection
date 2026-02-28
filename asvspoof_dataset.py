# asvspoof_dataset.py
import os

def load_asvspoof_manifest(protocol_txt_path, audio_dir):
    """
    Parses the ASVspoof 2019 LA protocol file.
    Format: SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY
    Example: LA_0079 LA_E_2834763 - A08 spoof
    """
    MAP = {"bonafide": 0, "spoof": 1}
    rows = []
    
    print(f"Reading protocol file: {protocol_txt_path}")
    with open(protocol_txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                file_name = parts[1]
                label_text = parts[4].lower()
                
                y = MAP.get(label_text)
                if y is not None:
                    # ASVspoof uses .flac files
                    wav_path = os.path.join(audio_dir, f"{file_name}.flac")
                    rows.append((wav_path, y))
                    
    print(f"Loaded {len(rows)} audio paths.")
    return rows