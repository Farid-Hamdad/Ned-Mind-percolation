import numpy as np
def run(k, phi, seed, T=20000, shift_p=0.002):
    rng=np.random.default_rng(seed)
    S=np.zeros((T,5)); mu=np.zeros(5)
    for t in range(1,T):
        if rng.random()<shift_p: mu=rng.normal(0,3,5)      # perturbations
        S[t]=mu+phi*(S[t-1]-mu)+rng.normal(0,1,5)
    R=np.zeros(T); R[1:]=np.linalg.norm(S[1:]-S[:-1],axis=1)   # prediction = persistance
    C=np.full(T,np.nan)
    for t in range(k,T): C[t]=1/(1+S[t-k:t+1].std(0).mean())   # "stabilité" sur fenêtre k
    taus=range(-20,21); cs=[]
    for tau in taus:
        a=C[k+25:T-25]; b=R[k+25+tau:T-25+tau]
        cs.append(np.corrcoef(a,b)[0,1])
    cs=np.array(cs); taus=np.array(list(taus))
    return taus[cs.argmax()], taus[np.abs(cs).argmax()], cs.max()
for phi in (0.5,0.9):
    for k in (4,8,16,32):
        r=[run(k,phi,s) for s in range(3)]
        print(f"phi={phi} k={k:2d} argmax corr:",[x[0] for x in r]," argmax|corr|:",[x[1] for x in r]," max corr:",[round(x[2],2) for x in r])
