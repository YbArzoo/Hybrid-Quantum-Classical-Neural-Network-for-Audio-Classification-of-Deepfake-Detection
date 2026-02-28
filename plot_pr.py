# plot_pr.py
import os, argparse, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

MAP={"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}
def normpath(p): return os.path.normcase(os.path.normpath(str(p)))

ap=argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
args=ap.parse_args()

s=pd.read_csv(args.scores); s["k"]=s["file"].map(normpath)
m=pd.read_csv(args.manifest); m["k"]=m["path"].map(normpath)
df=s.merge(m[["k","label_text"]],"inner","k")
y=df["label_text"].str.lower().map(MAP).astype(int).to_numpy()
p=df["prob_spoof"].astype(float).to_numpy()

prec, rec, thr = precision_recall_curve(y, p)
ap_score = float(average_precision_score(y, p))

plt.figure(figsize=(5.2,4.2))
plt.plot(rec, prec, lw=2)
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title(f"PR curve (AP={ap_score:.3f})")
plt.grid(alpha=.3); plt.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
plt.savefig(args.out, dpi=200)
print(json.dumps({"saved":args.out,"AP":ap_score}, indent=2))
