# main.py — thin CLI wrapper for thesis pipeline
import argparse, subprocess, sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(ROOT, r"features\w2v2aasist_xlsr_qpre_v5")
ART  = os.path.join(ROOT, "artifacts")
MAN_DEV = os.path.join(ROOT, r"manifests\spoofceleb_dev_balanced.csv")
MAN_TRN = os.path.join(ROOT, r"manifests\spoofceleb_train_balanced.csv")
CKPT = os.path.join(ROOT, r"checkpoints\vocoder_w2v2aasist\anti-spoofing_feat_model.pt")

def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd)

def cmd_build(args):
    run([sys.executable, "build_features_v5.py",
        "--train-manifest", MAN_TRN,
        "--dev-manifest",   MAN_DEV,
        "--out", FEAT,
        "--cnn-ckpt", CKPT,
        "--tiles", "16", "--layers", "2", "--angle-scale", "1.0", "--shots", "0",
        "--seg-sec", "4.0", "--hop-sec", "2.0"])

def cmd_train_vqc(args):
    # Inline Python one-liner that trains compact head (same as you used)
    code = r"""
import os, numpy as np, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
OUT=r'%s'
Ztr=np.load(os.path.join(OUT,'Z_train_vqc.npy')); ytr=np.load(os.path.join(OUT,'y_train.npy'))
Zdv=np.load(os.path.join(OUT,'Z_dev_vqc.npy'));   ydv=np.load(os.path.join(OUT,'y_dev.npy'))
sc1=StandardScaler().fit(Ztr); Ztr1=sc1.transform(Ztr); Zdv1=sc1.transform(Zdv)
clf_l1=LogisticRegression(penalty='l1', solver='liblinear', C=0.105, class_weight='balanced', max_iter=6000).fit(Ztr1,ytr)
import numpy as np
keep=np.flatnonzero(np.abs(clf_l1.coef_)>1e-8)
Ztr2,Zdv2=Ztr1[:,keep],Zdv1[:,keep]
sc2=StandardScaler().fit(Ztr2); Ztr2=sc2.transform(Ztr2); Zdv2=sc2.transform(Zdv2)
clf2=LogisticRegression(max_iter=6000, class_weight='balanced').fit(Ztr2,ytr)
p=clf2.predict_proba(Zdv2)[:,1]
from sklearn.metrics import roc_curve
fpr,tpr,thr=roc_curve(ydv,p); idx=int(np.argmin(np.abs(tpr-(1-fpr))))
joblib.dump({'scaler_l1':sc1,'keep_idx':keep.tolist(),'scaler_2':sc2,'clf':clf2,'thr_eer':float(thr[idx]),
             'classes':[0,1],'spoof_class_id':1,'spoof_index':1}, os.path.join(OUT,'vqc_compact_inferpack.joblib'))
print('saved inferpack, dims=',len(keep))
""" % FEAT
    run([sys.executable, "-c", code])

def cmd_score_dev(args):
    os.makedirs(ART, exist_ok=True)
    run([sys.executable, "score_manifest.py",
        "--manifest", MAN_DEV,
        "--out", os.path.join(ART, "dev_scores_vqc.csv"),
        "--cnn-ckpt", CKPT,
        "--inferpack", os.path.join(FEAT, "vqc_compact_inferpack.joblib"),
        "--tiles", "16", "--layers", "2", "--shots", "0", "--angle-scale", "1.0",
        "--seg-sec", "4.0", "--hop-sec", "2.0"])

def cmd_eval_dev(args):
    run([sys.executable, "evaluate_scores.py",
        "--scores",   os.path.join(ART, "dev_scores_vqc.csv"),
        "--manifest", MAN_DEV,
        "--inferpack", os.path.join(FEAT, "vqc_compact_inferpack.joblib"),
        "--label-col", "label_text",
        "--out", os.path.join(ART, "dev_metrics_vqc.json"),
        "--debug"])
    run([sys.executable, "plot_results.py",
        "--scores",   os.path.join(ART, "dev_scores_vqc.csv"),
        "--manifest", MAN_DEV,
        "--inferpack", os.path.join(FEAT, "vqc_compact_inferpack.joblib"),
        "--label-col", "label_text",
        "--tag", "vqc_shots0_v5",
        "--outdir", ART])


def cmd_train_baselines(args):
    run([sys.executable, "train_baselines.py"])

def cmd_eval_baselines(args):
    run([sys.executable, "evaluate_baselines.py",
         "--featdir", FEAT,
         "--out", os.path.join(ART, "dev_metrics_baselines_v5.json")])



def cmd_baselines(args):
    run([sys.executable, "train_baselines.py"])
    run([sys.executable, "evaluate_baselines.py",
        "--featdir", FEAT,
        "--out", os.path.join(ART, "dev_metrics_baselines_v5.json")])

def cmd_all(args):
    cmd_build(args); cmd_train_vqc(args); cmd_score_dev(args); cmd_eval_dev(args); cmd_baselines(args)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    sub.add_parser("build").set_defaults(func=cmd_build)
    sub.add_parser("train_vqc").set_defaults(func=cmd_train_vqc)
    sub.add_parser("score_dev").set_defaults(func=cmd_score_dev)
    sub.add_parser("eval_dev").set_defaults(func=cmd_eval_dev)
    sub.add_parser("baselines").set_defaults(func=cmd_baselines)
    sub.add_parser("train_baselines").set_defaults(func=cmd_train_baselines)
    sub.add_parser("eval_baselines").set_defaults(func=cmd_eval_baselines)

    sub.add_parser("all").set_defaults(func=cmd_all)
    args = ap.parse_args(); args.func(args)
