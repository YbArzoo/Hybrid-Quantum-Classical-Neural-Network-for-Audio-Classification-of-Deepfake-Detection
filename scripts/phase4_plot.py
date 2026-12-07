"""Phase 4 key figure: eval EER vs trainable head parameters, every method on one axis (mean ± std over 5 seeds).

Reads results/phase3_eval.json, results/phase4_torch_eval.json, results/phase4_l1_curves.json.
Writes figures/params_vs_eer.pdf/.png and figures/params_vs_eer.csv (table view of every point, nothing omitted).
Palette: dataviz categorical slots 1-6 (validated light mode); identity is also carried by marker + legend.
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hqcnn.results import ROOT, RESULTS  # noqa: E402

FIG = ROOT / "figures"
YMAX = 6.0  # % EER; points above (L1 fits with ~0-2 weights) are listed in the CSV and noted on the figure
INK, MUTED = "#1f1f1f", "#6b6b6b"
SERIES = {  # name: (colour, marker)
    "Quantum head, θ trained": ("#257de0", "o"),
    "Classical head, trained (logistic / tiny MLP)": ("#f47230", "s"),
    "L1 read-out on raw embedding": ("#00b894", "^"),
    "L1 read-out on untrained quantum circuit": ("#f2a600", "D"),
    "L1 read-out on random Fourier features": ("#ee7fac", "v"),
    "L1 read-out on _LiteVQC (classical)": ("#008a17", "P"),
}


def load_points():
    p3 = json.loads((RESULTS / "phase3_eval.json").read_text())
    t4 = json.loads((RESULTS / "phase4_torch_eval.json").read_text())
    l1 = json.loads((RESULTS / "phase4_l1_curves.json").read_text())
    pts = []  # (series, label, params, eer_mean, eer_std, source)
    sel = p3["config"]["selected"]
    for name, r in p3["metrics"].items():
        series = "L1 read-out on untrained quantum circuit" if name.endswith("frozen") else "Quantum head, θ trained"
        label = name + (" (dev-selected)" if name == sel else "") + (" (dense read-out)" if name.endswith("frozen") else "")
        pts.append((series, label, r["n_trainable"], 100 * r["eval"]["eer"]["mean"], 100 * r["eval"]["eer"]["std"],
                    "results/phase3_eval.json"))
    p3b = RESULTS / "phase3b_eval.json"  # pre-declared re-uploading / RZ variants, if run
    for name, r in (json.loads(p3b.read_text())["metrics"].items() if p3b.exists() else []):
        pts.append(("Quantum head, θ trained", name, r["n_trainable"], 100 * r["eval"]["eer"]["mean"],
                    100 * r["eval"]["eer"]["std"], "results/phase3b_eval.json"))
    for name, r in t4["metrics"].items():
        pts.append(("Classical head, trained (logistic / tiny MLP)", name, r["n_trainable"],
                    100 * r["eval"]["eer"]["mean"], 100 * r["eval"]["eer"]["std"], "results/phase4_torch_eval.json"))
    names = {"raw_scaled": "L1 read-out on raw embedding", "quantum_untrained": "L1 read-out on untrained quantum circuit",
             "rff": "L1 read-out on random Fourier features", "lite_vqc": "L1 read-out on _LiteVQC (classical)"}
    for key, series in names.items():
        for row in l1["metrics"][key]["curve"]:
            pts.append((series, f"{key} C={row['C']}", row["params_mean"], 100 * row["eval_eer_mean"],
                        100 * row["eval_eer_std"], "results/phase4_l1_curves.json"))
    return pts, sel


def main():
    pts, sel = load_points()
    FIG.mkdir(exist_ok=True)
    with open(FIG / "params_vs_eer.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["series", "config", "trainable_params", "eval_eer_pct_mean", "eval_eer_pct_std", "source"])
        w.writerows(sorted(pts, key=lambda p: (p[0], p[2])))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    hidden = 0
    for series, (colour, marker) in SERIES.items():
        sp = [p for p in pts if p[0] == series]  # L1 curves stay in C order (params can tie or dip as C grows)
        if not series.startswith("L1"):
            sp.sort(key=lambda p: p[2])
        shown = [p for p in sp if p[3] <= YMAX]
        hidden += len(sp) - len(shown)
        dense = [p for p in shown if "dense" in p[1] or p[1] == "linear_tile"]  # drawn hollow, labelled
        main_pts = [p for p in shown if p not in dense]
        x, y, e = [p[2] for p in main_pts], [p[3] for p in main_pts], [p[4] for p in main_pts]
        line = "-" if series.startswith("L1") or series.startswith("Classical") else "none"
        ax.errorbar(x, y, yerr=e, color=colour, marker=marker, ms=6, lw=1.5 if line == "-" else 0, ls=line,
                    elinewidth=1, capsize=2, label=series, mec="white", mew=0.8, zorder=3)
        for p in dense:  # frozen-theta circuit + dense read-out (Phase 3), and logistic on the circuit's input
            ax.errorbar([p[2]], [p[3]], yerr=[p[4]], color=colour, marker=marker, ms=7, mfc="white", mec=colour,
                        mew=1.5, ls="none", elinewidth=1, capsize=2, zorder=3)
            tile = p[1] == "linear_tile"
            note = "logistic on the circuit's input\n(per-tile standardised)" if tile else "untrained circuit,\ndense read-out"
            ax.annotate(note, (p[2], p[3]), xytext=(-150, -38) if tile else (-120, 22), textcoords="offset points",
                        fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    s = next(p for p in pts if p[1].endswith("(dev-selected)"))
    ax.annotate(f"dev-selected quantum\n({sel}, {s[2]} params)", (s[2], s[3]), xytext=(40, -62),
                textcoords="offset points", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xscale("log")
    ax.set_ylim(0, YMAX)
    ax.set_xlabel("Trainable head parameters (log scale; weights + biases, θ and scales)")
    ax.set_ylabel("Eval EER (%), mean ± std over 5 seeds")
    ax.set_title("ASVspoof 2019 LA eval: EER vs trainable parameters (frozen Wav2Vec2-AASIST backbone)",
                 fontsize=9.5, color=INK, loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    if hidden:
        ax.text(0.01, 0.01, f"{hidden} L1 points with EER > {YMAX:.0f}% (0-3 params) not drawn; see params_vs_eer.csv",
                transform=ax.transAxes, fontsize=7, color=MUTED)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"params_vs_eer.{ext}", dpi=200)
    print("wrote", FIG / "params_vs_eer.pdf", "and .csv;", hidden, "points above the y-limit")


if __name__ == "__main__":
    main()
