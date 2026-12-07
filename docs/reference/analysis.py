import sys; sys.path.insert(0,'/home/user/scripts'); sys.path.insert(1,'/tmp/repo/r')
import numpy as np, joblib, warnings; warnings.filterwarnings('ignore')
from qsim import *
import q_eval_pqc_v3 as q
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
lite=q._LiteVQC(mode='vqc',n_qubits=8,layers=2,seed=688)
def litef(X):
    N,D=X.shape; out=np.empty((N,D),np.float32)
    for t in range(D//8):
        v=to_angles(X[:,t*8:(t+1)*8].astype(np.float32)).astype(np.float32)
        for L in range(2): v=(v+lite.theta[L])@lite.U.T
        out[:,t*8:(t+1)*8]=np.tanh(np.cos(v))
    return out
def m(y,s,pred=None):
    a=roc_auc_score(y,s); e=eer(y,s); acc=accuracy_score(y,pred) if pred is not None else float('nan')
    return f"AUC {a:.4f}  EER {100*e:5.2f}%  ACC {100*acc:5.2f}%"
saved=joblib.load('/tmp/ck/artifacts/vqc_compact_inferpack_new.joblib')['classifier']
Xt,yt=load('train_embeddings'); Xe,ye=load('eval_embeddings')
sets={k:load(k) for k in ['noisy_eval_embeddings_10dB','noisy_eval_embeddings_10dB_QDC','wiener_eval_embeddings','reverb_eval_embeddings']}
print("10dB first-2000 labels == QDC labels:", np.array_equal(sets['noisy_eval_embeddings_10dB'][1][:2000], sets['noisy_eval_embeddings_10dB_QDC'][1]))
print("\n[A] Paper's saved model (on non-quantum Lite features):")
for name,(X,y) in [('clean',(Xe,ye))]+list(sets.items()):
    L=litef(X); print(f"  {name:32s}", m(y,saved.decision_function(L),saved.predict(L)))
X10,y10=sets['noisy_eval_embeddings_10dB']; L=litef(X10[:2000]); print(f"  {'10dB first 2000 (same as QDC set)':32s}", m(y10[:2000],saved.decision_function(L),saved.predict(L)))

print("\n[B] REAL quantum circuit (PennyLane-equivalent), read-out retrained exactly as repo (C=0.5):")
Qt=np.load('/tmp/Qt.npy'); Qe=np.load('/tmp/Qe.npy')
cq=LogisticRegression(penalty='l1',solver='liblinear',class_weight='balanced',C=0.5,max_iter=1000).fit(Qt,yt)
print("  non-zero weights:",int((cq.coef_!=0).sum()))
for name,(X,y) in [('clean',(Xe,ye))]+list(sets.items()):
    Q=Qe if name=='clean' else qfeatures(X,THETA); print(f"  {name:32s}", m(y,cq.decision_function(Q),cq.predict(Q)))
Q=qfeatures(X10[:2000],THETA); print(f"  {'10dB first 2000 (same as QDC set)':32s}", m(y10[:2000],cq.decision_function(Q),cq.predict(Q)))

print("\n[D] Paper's classical ablation reproduced (80/20 split of EVAL set, C=0.105, scaled):")
a,b,c,d=train_test_split(Xe,ye,test_size=0.2,random_state=42); sc=StandardScaler().fit(a)
cl=LogisticRegression(penalty='l1',solver='liblinear',C=0.105,class_weight='balanced',max_iter=6000).fit(sc.transform(a),c)
print("  nz",int((np.abs(cl.coef_)>1e-8).sum()), m(d,cl.decision_function(sc.transform(b)),cl.predict(sc.transform(b))), "on", len(d),"utts")

print("\n[C] FAIR sweep: train on ASVspoof TRAIN, test on full EVAL (71,237), same settings:")
sc=StandardScaler().fit(Xt); Rt,Re=sc.transform(Xt),sc.transform(Xe)
for name,(A,B) in {'classical raw 160-D':(Rt,Re),'real quantum 160-D':(Qt,Qe)}.items():
    for C in [0.002,0.003,0.005,0.008,0.01,0.02,0.05,0.1,0.5]:
        cf=LogisticRegression(penalty='l1',solver='liblinear',class_weight='balanced',C=C,max_iter=6000).fit(A,yt)
        print(f"  {name:22s} C={C:<6} nz={int((cf.coef_!=0).sum()):3d}  ", m(ye,cf.decision_function(B),cf.predict(B)))
