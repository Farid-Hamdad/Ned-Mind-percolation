import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
rng=np.random.default_rng(0)

# ---- 1. LCR v1 corrigée : e+ = e + eta*(-lam*e + F), |F|<=Fm (pire cas F=Fm*sign(e))
print("== LCR scalaire corrigée ==")
for eta,lam in [(0.1,1.0),(0.5,1.0),(1.0,1.0),(1.9,1.0),(2.1,1.0)]:
    Fm=0.5; e=3.0
    for t in range(4000):
        F=Fm*(1 if e>=0 else -1)*(1 if t%2==0 else 1)   # forçage adverse
        e=e+eta*(-lam*e+F)
        if abs(e)>1e9: break
    bound=eta*Fm/(1-abs(1-eta*lam)) if abs(1-eta*lam)<1 else np.inf
    print(f"eta*lam={eta*lam:.1f}  |e|_final={abs(e):.3g}  borne eta*Fm/(1-|1-eta*lam|)={bound:.3g}  (Fm/lam={Fm/lam:.3g})")

# ---- 2. NeD-Mind
N,Cc=200,8
G=np.zeros(Cc); G[0]=1.0
phi=np.tanh
def er(d,w=1.0):
    p=d/(N-1); U=(rng.random((N,N))<p).astype(float); U=np.triu(U,1); return w*(U+U.T)
def gcc(W):
    n,l=connected_components(csr_matrix(W>0),directed=False); return np.bincount(l).max()/N
def coh(A):
    a=A.mean(0); return float(a@G/(np.linalg.norm(a)+1e-12))
def run(W,T=800,eta=0.2,lam=0.3,alpha=0.0,S=None,g=0.0,A0=None):
    A=A0.copy() if A0 is not None else 0.01*rng.standard_normal((N,Cc))+0.01
    for t in range(T):
        Si=0 if S is None else S
        A=A+eta*W@phi(A)+alpha*Si-lam*A+g*(G-A.mean(0))
    return A
print("\n== Seuils : percolation (GCC) vs activation (rayon spectral), eta=0.2, lam=0.3, w=1 ==")
print("deg moy | GCC | eta*lmax/lam | activité moy |A|")
for d in (0.5,1.0,1.5,2.0,3.0,5.0):
    r=[]
    for s in range(5):
        W=er(d); lm=np.linalg.eigvalsh(W).max(); A=run(W)
        r.append((gcc(W),0.2*lm/0.3,np.abs(A).mean()))
    r=np.mean(r,0); print(f"{d:5.1f}  | {r[0]:.2f} | {r[1]:.2f}        | {r[2]:.3f}")

print("\n== Théorème 3 : témoins ==")
Wd=er(0.0)  # W=0
S=np.tile(G,(N,1))
A=run(Wd,alpha=0.3,S=S); print(f"W=0, S=G : C={coh(A):.3f}, GCC={gcc(Wd):.3f}  (cohérence sans aucune structure)")
Cs=[]
for s in range(30):
    W=er(10.0); A=run(W); Cs.append(coh(A))
print(f"S=0, W dense (d=10), sans terme but : C moyen={np.mean(Cs):.3f}, ecart-type={np.std(Cs):.3f}, min={min(Cs):.2f}, max={max(Cs):.2f}")
Wd=er(0.0); A=run(Wd,g=0.3); print(f"W=0, S=0, terme but g=0.3 : C={coh(A):.3f}")

print("\n== Borne ISS de NeD-Mind corrigé (terme but g) ==")
eta,lam,g,alpha=0.2,0.3,0.3,0.3
W=er(10.0); A=0.01*rng.standard_normal((N,Cc)); Fmax=0; emax=0; es=[]
for t in range(1500):
    Sv=np.tile(rng.standard_normal(Cc)*0.3,(N,1))
    F=eta*(W@phi(A)).mean(0)+alpha*Sv.mean(0)-lam*G
    Fmax=max(Fmax,np.linalg.norm(F))
    A=A+eta*W@phi(A)+alpha*Sv-lam*A+g*(G-A.mean(0))
    es.append(np.linalg.norm(A.mean(0)-G))
print(f"max_t ||<A>-G|| après transitoire = {max(es[300:]):.3f} ; borne sup||F||/(lam+g) = {Fmax/(lam+g):.3f} ; C finale={coh(A):.3f}")

print("\n== Théorème 2 : distance W_post-W_pre vs bruit d'exécution ==")
def plastic(seed_noise,ablate,T=2500,gam=0.02,eps=0.05,thr=0.02,eta=0.05,lam=0.3,seed_init=1):
    r0=np.random.default_rng(seed_init); rn=np.random.default_rng(seed_noise)
    U=(r0.random((N,N))<0.1).astype(float); U=np.triu(U,1); W=0.1*(U+U.T)
    A=0.1*r0.standard_normal((N,Cc)); mod=np.arange(N)%4; u=rn.standard_normal((4,Cc)); W0=None
    for t in range(T):
        if t%20==0: u=rn.standard_normal((4,Cc))
        S=u[mod]+0.3*rn.standard_normal((N,Cc))
        A=A+eta*W@phi(A)+0.5*S-lam*A
        P=phi(A); F=np.maximum(0,P@P.T)/Cc
        W=(1-gam)*W+eps*F; W[W<thr]=0; np.fill_diagonal(W,0); W=np.clip(W,0,1)
        if t==1200:
            W0=W.copy()
            if ablate:
                idx=r0.choice(N,int(0.4*N),replace=False); W[idx,:]=0; W[:,idx]=0
    return W,W0
def rel(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)
Wa,_=plastic(11,False); Wb,_=plastic(22,False); Wc,_=plastic(11,True); Wd2,_=plastic(22,True)
print(f"témoin sans ablation, 2 bruits différents : {rel(Wa,Wb):.3f}")
print(f"ablation vs sans ablation, même bruit       : {rel(Wc,Wa):.3f}")
print(f"ablation vs ablation, 2 bruits différents   : {rel(Wc,Wd2):.3f}")
print(f"GCC finale: sans abl {gcc(Wa):.2f}, avec abl {gcc(Wc):.2f} ; densité: {np.mean(Wa>0):.3f} / {np.mean(Wc>0):.3f}")
