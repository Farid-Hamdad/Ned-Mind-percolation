#!/usr/bin/env python3
"""Banc LCR v1.2 / NeD-Mind : percolation, ablation, hysteresis, estimateur de delai.

Modele (LCR v1.1, eq. 1) :  dA/dt = -delta*A + eta*W*phi(A),  delta = 1,
  W symetrique >= 0, g = eta*phi'(0)*kappa/delta, kappa = lambda_max(W).
  phi_sup = tanh            (saturation supercritique, phi3 > 0)
  phi_sub = tanh(x+2x^3)    (terme sous-critique, phi3 < 0)

Usage : python3 nedmind_lcr_bench.py [graine] [chemin_csv_depot]
Ecrit results.json et bench_results.png dans le dossier courant.
"""
import json
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.signal import correlate

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 11
CSV = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}
T0 = time.time()


def phi_sup(x):
    return np.tanh(x)


def phi_sub(x):
    return np.tanh(x + 2.0 * x ** 3)


def er_sparse(N, d):
    p = min(1.0, d / (N - 1))
    iu = np.triu_indices(N, 1)
    m = rng.random(len(iu[0])) < p
    r, c = iu[0][m], iu[1][m]
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    return (A + A.T).tocsr()


def ba_sparse(N, m):
    ends, edges = [], []
    for i in range(m + 1):
        for j in range(i):
            edges.append((i, j)); ends += [i, j]
    for i in range(m + 1, N):
        tg = set()
        while len(tg) < m:
            tg.add(ends[rng.integers(len(ends))])
        for j in tg:
            edges.append((i, j)); ends += [i, j]
    r = np.array([e[0] for e in edges]); c = np.array([e[1] for e in edges])
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    return (A + A.T).tocsr()


def kappa(W):
    if W.nnz == 0:
        return 0.0
    if W.shape[0] <= 300:
        return float(np.linalg.eigvalsh(W.toarray())[-1])
    try:
        return float(eigsh(W.astype(float), k=1, which="LA", return_eigenvectors=False)[0])
    except Exception:
        return float(np.linalg.eigvalsh(W.toarray())[-1])


def gcc_frac(W, keep=None):
    if keep is not None:
        W = W[keep][:, keep]
    n = W.shape[0]
    if n == 0:
        return 0.0
    _, lab = connected_components(W, directed=False)
    return float(np.bincount(lab).max() / n)


def relax(W, eta, phi, A, T, dt=0.2):
    for _ in range(int(T / dt)):
        A = A + dt * (-A + eta * (W @ phi(A)))
    return A


def crossing(x, y, level):
    """premiere abscisse ou y atteint `level` par le bas (interpolation lineaire)."""
    for i in range(1, len(x)):
        if y[i - 1] < level <= y[i]:
            return float(x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))
    return None


# ------------------------------------------------------------------ E1 hysteresis
print("== E1. Hysteresis sur reseau (ER N=300, degre moyen 24) ==")
N1 = 300
W1 = er_sparse(N1, 24)
k1 = kappa(W1)
gs = np.round(np.arange(0.50, 1.301, 0.02), 2)
E1 = {"kappa": k1, "g": gs.tolist()}
for name, phi in (("sup", phi_sup), ("sub", phi_sub)):
    A = 0.05 * np.ones(N1)
    up = []
    for g in gs:
        A = np.maximum(A, 2e-3)          # germe de nucleation (l'etat nul decroit sous le seuil)
        A = relax(W1, g / k1, phi, A, 500)
        up.append(float(A.mean()))
    dn = []
    for g in gs[::-1]:
        A = relax(W1, g / k1, phi, A, 500)
        dn.append(float(A.mean()))
    dn = dn[::-1]
    alive_up = [g for g, a in zip(gs, up) if a > 0.05]
    alive_dn = [g for g, a in zip(gs, dn) if a > 0.05]
    g_up = float(min(alive_up)) if alive_up else None
    g_dn = float(min(alive_dn)) if alive_dn else None
    jump = None
    if g_up is not None:
        i = int(np.where(gs == g_up)[0][0])
        jump = up[i]
    E1[name] = {"up": up, "down": dn, "g_naissance": g_up, "g_extinction": g_dn,
                "amplitude_au_seuil_montant": jump}
    print(f"  {name}: naissance g={g_up}, extinction g={g_dn}, amplitude a la naissance={jump:.3f}")
OUT["E1"] = E1

# ------------------------------------------------------------------ E2 percolation vs activation
print("== E2. Seuils en taille finie : percolation (GCC) et activation ==")
Ns = [16, 64, 256, 1024]
ds = np.round(np.arange(0.4, 6.01, 0.4), 2)
etas = [0.5, 1.0]
REPS = 12
E2 = {"N": Ns, "d": ds.tolist(), "eta": etas, "reps": REPS, "gcc": {}, "act": {}}
for N in Ns:
    gcc_m = []
    act_m = {e: [] for e in etas}
    for d in ds:
        gg = []
        aa = {e: [] for e in etas}
        for _ in range(REPS):
            W = er_sparse(N, d)
            gg.append(gcc_frac(W))
            for e in etas:
                A = relax(W, e, phi_sup, 0.05 * np.ones(N), 150)
                aa[e].append(float(np.mean(A > 0.05)))
        gcc_m.append(float(np.mean(gg)))
        for e in etas:
            act_m[e].append(float(np.mean(aa[e])))
    E2["gcc"][str(N)] = gcc_m
    E2["act"][str(N)] = {str(e): act_m[e] for e in etas}
thr = {"perc": {}, "act": {str(e): {} for e in etas}}
for N in Ns:
    thr["perc"][str(N)] = crossing(ds, E2["gcc"][str(N)], 0.5)
    for e in etas:
        thr["act"][str(e)][str(N)] = crossing(ds, E2["act"][str(N)][str(e)], 0.5)
E2["seuil_degre_moyen"] = thr
OUT["E2"] = E2
print("  degre moyen au seuil (fraction 0,5) :")
print("   N      percolation  activation(eta=0.5)  activation(eta=1.0)")
for N in Ns:
    f = lambda v: "  -  " if v is None else f"{v:5.2f}"
    print(f"  {N:5d}      {f(thr['perc'][str(N)])}          {f(thr['act']['0.5'][str(N)])}              {f(thr['act']['1.0'][str(N)])}")

# ------------------------------------------------------------------ E3 ablation
print("== E3. Ablation de hubs vs noeuds aleatoires (N=300, degre moyen ~24, g0=1,5) ==")
fs = np.round(np.arange(0.0, 0.801, 0.05), 2)
RAND = 4
E3 = {"f": fs.tolist()}
for gname, mk in (("BA", lambda: ba_sparse(300, 12)), ("ER", lambda: er_sparse(300, 24))):
    W0 = mk()
    k0 = kappa(W0)
    eta = 1.5 / k0
    deg = np.asarray(W0.sum(axis=1)).ravel()
    order = np.argsort(-deg)
    E3[gname] = {"kappa0": k0, "eta": eta}
    for pname, phi in (("sup", phi_sup), ("sub", phi_sub)):
        A_pre = relax(W0, eta, phi, 0.05 * np.ones(300), 500)
        res = {"hub": {"amp": [], "g": [], "gcc": []}, "rand": {"amp": [], "g": [], "gcc": []}}
        for f in fs:
            k = int(round(f * 300))
            for mode in ("hub", "rand"):
                reps = 1 if mode == "hub" else RAND
                a_l, g_l, c_l = [], [], []
                for _ in range(reps):
                    out = order[:k] if mode == "hub" else rng.choice(300, k, replace=False)
                    keep = np.ones(300, bool)
                    keep[out] = False
                    D = sp.diags(keep.astype(float))
                    Wa = (D @ W0 @ D).tocsr()
                    ka = kappa(Wa)
                    A = relax(Wa, eta, phi, A_pre.copy(), 300)
                    a_l.append(float(A[keep].mean()) if keep.any() else 0.0)
                    g_l.append(eta * ka)
                    c_l.append(gcc_frac(W0, keep))
                res[mode]["amp"].append(float(np.mean(a_l)))
                res[mode]["g"].append(float(np.mean(g_l)))
                res[mode]["gcc"].append(float(np.mean(c_l)))
        # fraction observee d'effondrement (amplitude < 0,05) et fraction prevue (g_apres < 1)
        for mode in ("hub", "rand"):
            amp = np.array(res[mode]["amp"]); gg = np.array(res[mode]["g"])
            f_obs = next((float(f) for f, a in zip(fs, amp) if a < 0.05), None)
            f_pred = next((float(f) for f, g in zip(fs, gg) if g < 1.0), None)
            res[mode]["f_effondrement_obs"] = f_obs
            res[mode]["f_g_sous_1"] = f_pred
        E3[gname][pname] = res
        print(f"  {gname}/{pname}: hubs f_obs={res['hub']['f_effondrement_obs']} (g<1 des f={res['hub']['f_g_sous_1']}) ;"
              f" aleatoire f_obs={res['rand']['f_effondrement_obs']} (g<1 des f={res['rand']['f_g_sous_1']})")
OUT["E3"] = E3

# ------------------------------------------------------------------ E4 estimateur de delai
print("== E4. Estimateur de delai du depot (logique reproduite) sur signaux independants ==")


def ar1(n, phi):
    x = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def repo_estimator(R, C, window=50, corr_thr=0.08):
    lags_kept = []
    for t in range(window, len(R) + 1):
        r = R[t - window:t]; c = C[t - window:t]
        if r.std() < 1e-8 or c.std() < 1e-8:
            continue
        rn = (r - r.mean()) / (r.std() + 1e-8)
        cn = (c - c.mean()) / (c.std() + 1e-8)
        corr = correlate(rn, cn, mode="full")
        lags = np.arange(-len(rn) + 1, len(rn))
        m = lags > 0
        i = int(np.argmax(np.abs(corr[m])))
        if abs(float(corr[m][i])) > corr_thr:
            lags_kept.append(int(lags[m][i]))
    return np.array(lags_kept, dtype=int)


def surrogate_test(R, C, window=50, step=10, nsur=99, maxlag=10):
    sig, tot, lags_sig = 0, 0, []
    for t in range(window, len(R) + 1, step):
        r = R[t - window:t]; c = C[t - window:t]
        rn = (r - r.mean()) / (r.std() + 1e-12)
        cn = (c - c.mean()) / (c.std() + 1e-12)

        def stat(a, b):
            # correlation circulaire : meme loi pour l'observation et les surrogats
            best, bl = 0.0, 0
            for L in range(-maxlag, maxlag + 1):
                v = float(np.dot(np.roll(a, -L), b) / window)
                if abs(v) > abs(best):
                    best, bl = v, L
            return best, bl

        obs, bl = stat(rn, cn)
        sur = [abs(stat(np.roll(rn, int(rng.integers(maxlag + 1, window - maxlag - 1))), cn)[0]) for _ in range(nsur)]
        tot += 1
        if abs(obs) > np.quantile(sur, 0.95):
            sig += 1
            lags_sig.append(bl)
    return sig, tot, lags_sig


E4 = {}
for label, ph in (("bruit_blanc", 0.0), ("AR1_0.9", 0.9)):
    R = ar1(3000, ph); C = ar1(3000, ph)
    lk = repo_estimator(R, C)
    sig, tot, ls = surrogate_test(R[:1500], C[:1500])
    E4[label] = {
        "fenetres_retenues": int(len(lk)),
        "fenetres_totales": 3000 - 50 + 1,
        "fraction_retards_positifs": float(np.mean(lk > 0)) if len(lk) else None,
        "retard_median": float(np.median(lk)) if len(lk) else None,
        "retard_q25_q75": [float(np.quantile(lk, 0.25)), float(np.quantile(lk, 0.75))] if len(lk) else None,
        "validate_significatif": bool(len(lk) >= 3 and np.mean(lk > 0) > 0.6),
        "retards_hist": np.bincount(lk, minlength=50).tolist() if len(lk) else [],
        "corrige_fraction_significative": sig / tot,
        "corrige_fenetres": tot,
    }
    e = E4[label]
    print(f"  {label}: retenues {e['fenetres_retenues']}/{e['fenetres_totales']}, retards>0 {e['fraction_retards_positifs']}, "
          f"median {e['retard_median']} IQR {e['retard_q25_q75']}, validate={e['validate_significatif']} ; "
          f"test corrige (surrogats) : {100 * e['corrige_fraction_significative']:.1f} % significatif (attendu ~5 %)")
OUT["E4"] = E4
if CSV:
    d = np.genfromtxt(CSV, delimiter=",", skip_header=1, usecols=(1, 5))
    coh, Rt = d[:, 0], d[:, 1]
    lk = repo_estimator(Rt, coh)
    OUT["E4"]["csv_depot"] = {"retards": lk.tolist()}
    print(f"  CSV du depot (50 pas, 1 fenetre) : retard retenu = {lk.tolist()}")

OUT["duree_s"] = round(time.time() - T0, 1)
with open("results.json", "w") as f:
    json.dump(OUT, f)
print(f"termine en {OUT['duree_s']} s -> results.json")
