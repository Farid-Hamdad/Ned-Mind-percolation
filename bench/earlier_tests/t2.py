import numpy as np, sys
sys.argv=['x']
src=open('verif.py').read()
# réutilise uniquement la définition de plastic/rel/gcc
start=src.index("N,Cc=200,8")
pre=src[:src.index("# ---- 1.")]
ns={}
exec(pre,ns)
exec(src[start:src.index("print(\"\\n== Seuils")],ns)
exec(src[src.index("def plastic"):src.index("Wa,_=plastic(11")],ns)
plastic,rel,gcc=ns['plastic'],ns['rel'],ns['gcc']
print("graine | d(sans abl, même bruit)=ablation oubliée? | d(sans abl, autre bruit) | GCC sans/avec | densité sans/avec")
base=[]
for s in (11,22,33,44,55,66):
    Wa,_=plastic(s,False); Wc,_=plastic(s,True); Wn,_=plastic(s+1000,False)
    print(f"{s:3d} | {rel(Wc,Wa):.3f} | {rel(Wn,Wa):.3f} | {gcc(Wa):.2f}/{gcc(Wc):.2f} | {np.mean(Wa>0):.3f}/{np.mean(Wc>0):.3f}")
