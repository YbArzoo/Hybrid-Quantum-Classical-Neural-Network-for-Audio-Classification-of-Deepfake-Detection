"""Phase 2 gate 1: check the downloaded ASVspoof 2019 LA folder (PLAN.md section 4).

Usage: python scripts/phase2_check_la.py <LA folder that contains ASVspoof2019_LA_train/dev/eval>
Writes results/phase2_la_integrity.json. Any failed check raises before anything is written.
"""
import re
import sys
from collections import Counter
from pathlib import Path

from hqcnn.data import LA_PARTS, SPLITS, load, read_protocol
from hqcnn.results import save

ATTACKS = {"train": {f"A{i:02d}" for i in range(1, 7)}, "dev": {f"A{i:02d}" for i in range(1, 7)},
           "eval": {f"A{i:02d}" for i in range(7, 20)}}


def main(la_root):
    la_root = Path(la_root)
    found = sorted(p.name for p in la_root.iterdir()) if la_root.is_dir() else "folder missing"
    for audio_dir, _ in LA_PARTS.values():
        assert (la_root / audio_dir / "flac").is_dir(), f"{la_root / audio_dir / 'flac'} missing; found {found}"

    report = {}
    for part in LA_PARTS:
        rows = read_protocol(la_root, part)
        _, n, n_bona, n_spoof = SPLITS[part]
        labels = Counter(r[2] for r in rows)
        flacs = {p.stem for p in (la_root / LA_PARTS[part][0] / "flac").glob("*.flac")}
        utts = [r[0] for r in rows]
        attacks = {r[1] for r in rows if r[2] == 1}
        assert len(rows) == n and labels[0] == n_bona and labels[1] == n_spoof, (
            f"{part}: {len(rows)} rows, {labels[0]} bonafide / {labels[1]} spoof; expected {n} / {n_bona} / {n_spoof}")
        assert len(set(utts)) == n, f"{part}: duplicate utterance ids in protocol"
        missing = set(utts) - flacs
        assert not missing, f"{part}: {len(missing)} protocol utterances have no flac file"
        # the official dev/eval folders also hold ASV enrollment audio (LA_D_A*, LA_E_A*), listed in the ASV
        # protocols; anything else is unexpected
        extra = flacs - set(utts)
        enrol = set(re.findall(r"LA_[DE]_A\d+", " ".join(f.read_text() for f in (
            la_root / "ASVspoof2019_LA_asv_protocols").glob(f"*.{part}.*.trn.txt"))))  # comma-separated lists
        assert extra <= enrol, f"{part}: {len(extra - enrol)} flac files in neither the CM nor the ASV protocols"
        assert attacks == ATTACKS[part], f"{part}: spoof attacks {sorted(attacks)}"
        report[part] = {"n": n, "bonafide": labels[0], "spoof": labels[1], "flac_files": len(flacs),
                        "asv_enrollment_files_ignored": len(extra),
                        "attacks": dict(sorted(Counter(r[1] for r in rows).items()))}

        if part in ("train", "eval"):  # saved embeddings must cover exactly these utterances
            _, y_saved, ids_saved = load(part)
            assert set(ids_saved) == set(utts), f"{part}: saved embedding ids != protocol ids"
            lab = {r[0]: r[2] for r in rows}
            assert all(lab[i] == y for i, y in zip(ids_saved, y_saved)), f"{part}: saved labels != protocol labels"
            report[part]["saved_embeddings_match_protocol"] = True
            report[part]["saved_order_equals_protocol_order"] = ids_saved == utts

    path = save("phase2_la_integrity", {"la_root": str(la_root)}, report)
    for part, r in report.items():
        print(part, {k: v for k, v in r.items() if k != "attacks"})
    print("all checks passed ->", path)


if __name__ == "__main__":
    main(sys.argv[1])
