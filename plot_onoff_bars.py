# plot_onoff_bars.py
import os, json, argparse, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--metrics_off_json", required=True)
ap.add_argument("--metrics_on_json",  required=True)
ap.add_argument("--out",              required=True)
args = ap.parse_args()

with open(args.metrics_off_json) as f: off=json.load(f)
with open(args.metrics_on_json)  as f: on =json.load(f)

labels = ["AUC","ACC@0.5","EER"]
off_v = [off["AUC"], off["ACC@0.5"], off["EER"]]
on_v  = [on ["AUC"], on ["ACC@0.5"], on ["EER"]]

x = range(len(labels))
w = 0.38
plt.figure(figsize=(6.2,3.8))
plt.bar([i - w/2 for i in x], off_v, width=w, label="OFF")
plt.bar([i + w/2 for i in x], on_v,  width=w, label="ON")
for i,(a,b) in enumerate(zip(off_v,on_v)):
    plt.text(i - w/2, a+0.005, f"{a:.3f}", ha="center", va="bottom")
    plt.text(i + w/2, b+0.005, f"{b:.3f}", ha="center", va="bottom")
plt.xticks(x, labels)
plt.title("Denoiser ablation (dev)")
plt.ylim(0, 1.02)
plt.legend(); plt.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
plt.savefig(args.out, dpi=200)
print(json.dumps({"saved":args.out}, indent=2))
