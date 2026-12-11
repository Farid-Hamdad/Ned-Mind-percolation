# NeD-Mind tests run so far

Everything here is either (a) a check of the v10.4G result files and the v10.2K repository, or (b) a small
simulation of the NeD-Mind formalism written for these checks (`bench/earlier_tests/`). The simulations are
not the NeD-Mind pipeline; they test what the formalism implies. Run with `python3 -I`; outputs are in
`*_out.txt` next to each script (`t2.py` reads `verif.py` from the same folder).

## A. Checks on the v10.4G result files (two runs, N = 300, seed 42, 22 hubs ablated at step 120)

| Finding | Detail |
| --- | --- |
| Logged coherence differs from cos(⟨A⟩, G) | 0.880 / 0.885 computed vs 0.928 / 0.930 reported |
| "density" 0.0803 | equals exactly 7200 / 89700 entries, while k_mean = 154 implies about 0.52 |
| GCC threshold | 22 isolated nodes cap GCC at 278/300 = 0.927, below the 0.93 switch; one reconnected node gives 0.93 |
| Run 2 | final GCC 0.99 yet recovery is null; the recovery criterion is unclear |
| Recovery time ∝ 1/ε | would give about 650 steps, more than the 380 available |
| The two runs differ before the ablation | TOPO_EPS 0.003 vs 0.0015 is not the only difference |
| META_PULL ≈ 3.83 | probably drives coherence |

## B. Simulations (`bench/earlier_tests/`)

| Script | Test | Result (see the `*_out.txt` files) |
| --- | --- | --- |
| `verif.py` | scalar corrected LCR, e⁺ = e + η(−λe + F) | the bound F̄/λ is attained for ηλ = 0.1, 0.5, 1 (|e| = 0.5). For ηλ ≥ 2 divergence is analytic; the sampled forcing happened to damp at ηλ = 2.1, so the run does not show it |
| `verif.py` | percolation vs spectral activation, ER N = 200, η = 0.2, λ = 0.3 | activation (ηλ_max/λ > 1) occurs at a lower degree than the giant component, so the two thresholds differ and depend on η/δ |
| `verif.py` | decoupling controls | W = 0, S = G gives C = 1.000 with GCC = 0.005; S = 0, W dense, no goal term gives C = 0.354 (std 0.000 over 30 seeds, fixed by the initial condition); coherence does not need structure |
| `verif.py` | ISS bound with a goal term | max ‖⟨A⟩ − G‖ = 8.63 vs bound 9.05: holds but loose; W normalisation not tested |
| `verif.py`, `t2.py` | ablation memory, distance between W after/before | run-to-run baseline 0.24 (no ablation, two noises); with the same noise, ablation vs none gives 0.000 for 4 of 6 seeds (ablation forgotten) and 0.62–0.69 for the other 2 |
| `lag.py` | lead-time estimator on a minimal simulation | the signed argmax is noise (max corr ≈ 0.01, lag from −20 to +19); the \|corr\| peak is negative and its magnitude grows with the window |

Limits: one graph size per test (N = 200), few seeds (6 for the ablation memory), a minimal model.
The same protocol on the real pipeline is still open (see the README).
