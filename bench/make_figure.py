#!/usr/bin/env python3
"""Trace bench_results.png a partir de results.json (meme dossier)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("results.json"))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.0))
for a in ax.ravel():
    a.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def title(a, t, sub):
    a.set_title(t, loc="left", fontsize=11, fontweight="bold", pad=22)
    a.text(0, 1.03, sub, transform=a.transAxes, fontsize=8.5, color=MUTE, va="bottom")


# (a) hysteresis
a = ax[0, 0]
E1 = r["E1"]; g = np.array(E1["g"])
a.plot(g, E1["sup"]["up"], color=BLUE, lw=2)
a.plot(g, E1["sub"]["up"], color=ORANGE, lw=2)
a.plot(g, E1["sub"]["down"], color=ORANGE, lw=2, ls=(0, (4, 2)))
a.axvline(1.0, color=MUTE, lw=1, ls=":")
a.text(1.005, 1.28, "g = 1", color=MUTE, fontsize=8.5)
a.text(1.12, 0.12, "supercritique : montée = descente", color=BLUE, fontsize=8.5)
a.text(0.985, 0.25, "sous-critique,\nmontée", color=ORANGE, fontsize=8.5, ha="right", va="center")
a.text(0.80, 0.78, "sous-critique,\ndescente", color=ORANGE, fontsize=8.5, ha="right", va="center")
a.set_xlabel("g = η·κ / δ"); a.set_ylabel("amplitude moyenne")
a.set_ylim(-0.05, 1.45); a.set_xlim(0.5, 1.3)
title(a, "Hystérésis seulement si φ est sous-critique",
      f"ER, N = 300, degré moyen 24 ; extinction à g = {str(E1['sub']['g_extinction']).replace('.', ',')} contre naissance à {str(E1['sub']['g_naissance']).replace('.', ',')}")

# (b) ablation ER
a = ax[0, 1]
E3 = r["E3"]; f = np.array(E3["f"]); ER = E3["ER"]
for ph, col in (("sup", BLUE), ("sub", ORANGE)):
    a.plot(f, ER[ph]["hub"]["amp"], color=col, lw=2, marker="o", ms=3.5)
    a.plot(f, ER[ph]["rand"]["amp"], color=col, lw=2, ls=(0, (4, 2)), marker="o", ms=3.5, mfc="white")
a.set_xlabel("fraction de nœuds ablatés"); a.set_ylabel("amplitude des survivants")
a.set_ylim(-0.05, 1.6)
a.text(0.01, 1.52, "ligne pleine : hubs · pointillé : nœuds aléatoires", fontsize=8.5, color=MUTE)
a.text(0.53, 0.8, "sous-critique :\nsaut abrupt", color=ORANGE, fontsize=8.5, ha="left")
a.text(0.53, 0.4, "supercritique :\ndéclin continu", color=BLUE, fontsize=8.5, ha="left")
title(a, "Effondrement : continu ou abrupt selon φ",
      "ER, N = 300, g₀ = 1,5 ; 4 tirages aléatoires par point")

# (c) seuils vs N
a = ax[1, 0]
Ns = r["E2"]["N"]; thr = r["E2"]["seuil_degre_moyen"]
a.plot(Ns, [thr["perc"][str(n)] for n in Ns], color=BLUE, lw=2, marker="o")
a.plot(Ns, [thr["act"]["0.5"][str(n)] for n in Ns], color=ORANGE, lw=2, marker="o")
a.plot(Ns, [thr["act"]["1.0"][str(n)] for n in Ns], color=AQUA, lw=2, marker="o")
a.plot([16], [0.88], marker="D", color=MUTE, ms=7, ls="none")
a.plot([10000], [1.0], marker="D", color=MUTE, ms=7, ls="none")
a.set_xscale("log"); a.set_ylim(0, 2.0); a.set_xlim(10, 20000)
a.set_xlabel("N"); a.set_ylabel("degré moyen au seuil")
a.text(1500, 1.53, "percolation (GCC = 0,5)", color=BLUE, fontsize=8.5, ha="right")
a.text(1500, 1.19, "activation, η = 0,5", color=ORANGE, fontsize=8.5, ha="right")
a.text(1500, 0.84, "activation, η = 1", color=AQUA, fontsize=8.5, ha="right")
a.annotate("README : p_c ≈ 0,055\n(N = 16 → 0,88)", xy=(16, 0.88), xytext=(13, 0.2), fontsize=8.5, color=MUTE,
           arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.8))
a.annotate("LCR v1.0 : ρ_mort = 10⁻⁴\n(N = 10⁴ → 1,0)", xy=(10000, 1.0), xytext=(1100, 0.2), fontsize=8.5, color=MUTE,
          arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.8))
title(a, "Les seuils sont un degré moyen ≈ 1 (ρ_c ∝ 1/N)",
      "ER, 12 graphes par point ; losanges : valeurs publiées")

# (d) estimateur
a = ax[1, 1]
e = r["E4"]["bruit_blanc"]
h = np.array(e["retards_hist"])
a.bar(np.arange(len(h)), h, color=BLUE, width=0.8)
a.set_xlim(0, 50)
a.set_xlabel("retard renvoyé par l'estimateur (pas)"); a.set_ylabel("fenêtres")
med = e["retard_median"]; q = e["retard_q25_q75"]
a.text(48, h.max() * 0.93, f"{100 * e['fraction_retards_positifs']:.0f} % des retards > 0\nmédiane {med:.0f}, IQR {q[0]:.0f}–{q[1]:.0f}\n"
       f"validate() : {'significatif' if e['validate_significatif'] else 'non significatif'}\n"
       f"test avec surrogats : {100 * e['corrige_fraction_significative']:.0f} % (≈ 5 % attendu)",
       fontsize=8.5, ha="right", va="top")
title(a, "Sur du bruit, l'estimateur du dépôt renvoie un retard médian de 8",
      "deux bruits blancs indépendants ; 2 951 fenêtres de 50 pas")

fig.tight_layout(h_pad=3.2, w_pad=2.5)
fig.savefig("bench_results.png", dpi=160, facecolor="white")
print("ok")
