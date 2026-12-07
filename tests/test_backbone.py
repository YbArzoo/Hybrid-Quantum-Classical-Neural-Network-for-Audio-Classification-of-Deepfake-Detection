from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from hqcnn.backbone import SEG, SR, embed_files, frame_samples, windows
from hqcnn.data import read_protocol


def test_frame_samples_matches_original_rules():
    assert frame_samples(30000, SR, 4.0, 2.0) == [(0, 30000)]  # short file: one window
    assert frame_samples(SEG, SR, 4.0, 2.0) == [(0, SEG)]
    # 9 s: starts 0, 2, 4 s, then a last window aligned to the end (5 s)
    assert frame_samples(9 * SR, SR, 4.0, 2.0) == [(0, SEG), (32000, 96000), (64000, 128000), (80000, 144000)]


def test_windows_pad_and_count(tmp_path):
    short, long_ = tmp_path / "s.flac", tmp_path / "l.flac"
    sf.write(short, np.full(1000, 0.5, np.float32), SR)
    sf.write(long_, np.random.default_rng(0).uniform(-.5, .5, 9 * SR).astype(np.float32), SR)
    w = windows(short)
    assert w.shape == (1, SEG) and w[0, 999] != 0 and np.all(w[0, 1000:] == 0)  # zero-padded, not repeated
    assert windows(long_).shape == (4, SEG)


def test_embed_files_averages_windows_per_file(tmp_path):
    files = []
    for i, n in enumerate([1000, 9 * SR, 5 * SR]):  # 1, 4 and 2 windows
        f = tmp_path / f"{i}.flac"
        sf.write(f, np.random.default_rng(i).uniform(-.5, .5, n).astype(np.float32), SR)
        files.append(f)
    # stubs: "embedding" of a window = mean of its first 199 samples, repeated 160 times
    ssl = lambda x: SimpleNamespace(last_hidden_state=x[:, :, None].expand(-1, -1, 1024)[:, :199])
    aasist = lambda h: (h.mean(dim=(1, 2, 3))[:, None].expand(-1, 160), None)
    out = embed_files(files, ssl, aasist, device="cpu", max_windows=3)  # batches cross file boundaries
    for f, row in zip(files, out):
        w = torch.from_numpy(windows(f))
        expected = w[:, :199].mean(1).mean().item()
        assert np.allclose(row, expected, atol=1e-6)


def test_read_protocol(tmp_path):
    proto = tmp_path / "ASVspoof2019_LA_cm_protocols"
    proto.mkdir()
    (proto / "ASVspoof2019.LA.cm.dev.trl.txt").write_text(
        "LA_0069 LA_D_1047731 - - bonafide\nLA_0069 LA_D_1105538 - A01 spoof\n")
    rows = read_protocol(tmp_path, "dev")
    assert [r[:3] for r in rows] == [("LA_D_1047731", "-", 0), ("LA_D_1105538", "A01", 1)]
    assert rows[1][3] == tmp_path / "ASVspoof2019_LA_dev" / "flac" / "LA_D_1105538.flac"
