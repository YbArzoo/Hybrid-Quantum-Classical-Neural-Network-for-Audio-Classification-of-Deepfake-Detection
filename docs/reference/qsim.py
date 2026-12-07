import numpy as np, glob
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

def load(d):
    Z=sorted(glob.glob(f'/tmp/emb/{d}/Z_*.npy')); Y=sorted(glob.glob(f'/tmp/emb/{d}/y_*.npy'))
    return np.vstack([np.load(f) for f in Z]), np.concatenate([np.load(f) for f in Y])

NQ=8
# CNOT ring permutation (wire 0 = most significant bit, PennyLane convention)
def bit(idx,w): return (idx>>(NQ-1-w))&1
idx=np.arange(2**NQ)
def cnot_perm(c,t):
    out=idx.copy(); m=bit(idx,c)==1; out[m]=idx[m]^(1<<(NQ-1-t)); return out
ring=idx.copy()
for (c,t) in [(i,i+1) for i in range(NQ-1)]+[(NQ-1,0)]:
    p=cnot_perm(c,t); ring=ring[p]   # apply sequentially: new_state[j]=old_state[p[j]]
ZSIGN=np.stack([1-2*bit(idx,w) for w in range(NQ)],1).astype(np.float64)  # (256,8)

def product_state(ang):  # ang (M,8) -> (M,256)
    c=np.cos(ang/2); s=np.sin(ang/2)
    st=np.ones((ang.shape[0],1))
    for w in range(NQ):
        q=np.stack([c[:,w],s[:,w]],1)            # (M,2)
        st=(st[:,:,None]*q[:,None,:]).reshape(ang.shape[0],-1)
    return st

def ry_all(st,th):
    M=st.shape[0]; t=st.reshape([M]+[2]*NQ)
    for w in range(NQ):
        a=np.take(t,0,axis=w+1); b=np.take(t,1,axis=w+1)
        c,s=np.cos(th[w]/2),np.sin(th[w]/2)
        t=np.stack([c*a-s*b, s*a+c*b],axis=w+1)
    return t.reshape(M,-1)

def circuit(ang,theta,shots=None,rng=None):
    st=product_state(ang+theta[0])      # encoding RY(x) then RY(theta0) merge
    st=st[:,ring]
    for L in range(1,theta.shape[0]):
        st=ry_all(st,theta[L]); st=st[:,ring]
    p=st**2
    if shots:
        # sample bitstrings
        cnt=np.stack([rng.multinomial(shots,pi/pi.sum()) for pi in p]).astype(np.float64)/shots
        p=cnt
    return p@ZSIGN

def to_angles(X8):
    x=(X8-X8.mean(1,keepdims=True))/(X8.std(1,keepdims=True)+1e-6)
    return np.clip(x*(np.pi/4),-np.pi/2+1e-4,np.pi/2-1e-4).astype(np.float32)

def qfeatures(X,theta,shots=None,seed=0,chunk=20000):
    N,D=X.shape; T=D//NQ; rng=np.random.default_rng(seed)
    out=np.empty((N,T*NQ),np.float32)
    for t in range(T):
        A=to_angles(X[:,t*NQ:(t+1)*NQ].astype(np.float32)).astype(np.float64)
        for i in range(0,N,chunk):
            out[i:i+chunk,t*NQ:(t+1)*NQ]=circuit(A[i:i+chunk],theta,shots,rng)
    return out

THETA=np.random.default_rng(688).uniform(-0.1,0.1,size=(2,NQ))

def eer(y,s):
    fpr,tpr,thr=roc_curve(y,s); fnr=1-tpr; i=np.nanargmin(np.abs(fnr-fpr)); return fpr[i]
