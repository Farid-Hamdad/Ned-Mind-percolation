# Ned-Mind-percolation

Exploratory code and one 50-step run (N = 16) for the NeD-Mind v10.2K percolation experiments.
**Status: exploratory. No phase transition, critical density or anticipation effect is claimed here.**
The theory this code is meant to probe is the LCR (Loi de Cohérence Réflexive), v1.2, in French
(`docs/LCR_v1.2_corrigee.tex`).

**Author**: Farid Hamdad ([ORCID](https://orcid.org/0009-0009-2097-1625)) — NeD-Mind Laboratory (independent research)

---

## What the data in this repository show

`ablation_results.csv` (N = 16, 50 steps, seed 42, `perc_test.yaml`):

| Quantity | Value |
| --- | --- |
| coherence | rises slowly from 0.0021 to 0.0033; no jump at the ablations (steps 10, 25, 40) |
| density (nnz / N²) | 0.152 → 0.074 (step 10) → 0.012 (step 25) → 0.000 (step 40) |
| `phase` column | `ALIVE` on all 50 rows, including at density 0 |

The coherence/density values previously quoted in this README (0.967 → 0.000, density 0.097 → 0.046) do not
appear in this file and were removed. `coherence_plot.png` is not in the repository.

## Known issues in v10.2K

1. **Almost no coupling.** In `compute_delta_vectorized` the self-recall term `eta*(1-tau_mem)*A` is positive
   (units grow on their own until `H_CLIP`); the coupling through `W` enters with coefficient 0.15·(1 − τ) = 0.0375
   on the neighbours' mean activity, i.e. 15 % of the self-term coefficient (0.25) per unit of neighbour
   influence. With a few neighbours per node the self term still dominates, so removing edges barely changes
   the dynamics and no structural transition can appear. (The smooth, structure-independent growth of the coherence in the CSV is
   consistent with this.)
2. **Coherence bound.** `compute_coherence` returns (mean norm) × (mean |projection on the goal|). With
   `H_CLIP = 0.1` and C = 8 it cannot exceed (0.1·√8)² = 0.08.
3. **`p_c ≈ 0.055` is a size-dependent scale.** At N = 16 it is a mean degree of about 0.9. The LCR v1.0
   reported ρ_mort = 10⁻⁴ at N = 10⁴, which is again a mean degree of 1. Both are the giant-component scale
   of a random graph (mean degree ≈ 1, ρ_c ∝ 1/N), not a universal constant (see Bench E2).
4. **Lead-time estimator** (`reflexive_monitor_v10_2k.py`): only lags > 0 are searched, and `validate()` then
   tests that more than 60 % of the stored lags are > 0, which is true by construction. The unnormalised
   `full` correlation favours small lags, and the 0.08 threshold is almost always exceeded. The "reflexive signal"
   R is a heuristic mix of meta-parameter margins plus uniform noise, not the prediction error ‖S_t − Ŝ_{t−1}‖.
5. Quick-start in the previous README pointed to files that do not exist (`nedmind_runner.py`,
   `requirements.txt`) and to a different clone URL.

## Reproducible bench (`nedmind_lcr_bench.py`)

Model (LCR v1.1/v1.2): `dA/dt = −δA + ηWφ(A)`, δ = 1, W symmetric ≥ 0, g = η·κ/δ with κ = λ_max(W).
`φ_sup = tanh` (supercritical); `φ_sub = tanh(x + 2x³)` (subcritical term).

```bash
pip install numpy scipy matplotlib
cd bench
python3 -I nedmind_lcr_bench.py 11 ../ablation_results.csv   # ~40 s, writes results.json here
python3 -I make_figure.py                                    # writes bench_results.png here
```

![bench results](bench/bench_results.png)

| # | Test | Result (seed 11) |
| --- | --- | --- |
| E1 | hysteresis sweep in g (ER, N = 300, mean degree 24) | supercritical: birth and extinction both at g = 1.02 (grid 0.02), amplitude 0.22 at birth; subcritical: birth at 1.02 with amplitude 0.95, extinction at 0.80 |
| E2 | mean degree at the threshold, N = 16…1024 | percolation (GCC = 0.5): 1.07, 1.41, 1.44, 1.45; activation η = 0.5: 1.24, 1.34, 1.34, 1.31; activation η = 1: 1.01, 1.03, 1.01, 1.02 |
| E3 | hub vs random ablation, g₀ = 1.5 | collapse where g_after falls below 1 for φ_sup (continuous); delayed (g_after 0.66–0.78) and abrupt for φ_sub; hub ablation in BA drops g from 1.50 to 0.93 in one 5 % step |
| E4 | repo's lead-time logic on two independent white noises | 2951/2951 windows retained, all lags > 0, median 8 (IQR 4–15), `validate()` = significant; a surrogate-shift test gives 6.2 % (≈ 5 % expected) |

Reading: a collapse of coherence follows g = η·κ/δ crossing 1 (or g_mort for a subcritical φ). A "one-step
collapse" after hub ablation is the jump of g itself, not evidence of a first-order transition; first-order
behaviour and hysteresis need a subcritical nonlinearity. A lead time returned by this estimator is, on noise, a median of 8 steps, so it
cannot be read as anticipation without a surrogate test.

Earlier checks (v10.4G result files, repository analysis, small simulations of the formalism) are listed in
[`bench/NEDMIND_TESTS.md`](bench/NEDMIND_TESTS.md).

## What is still open

* the same protocol on the real NeD-Mind pipeline (measure κ on the actual W(t), ≥ 10 seeds, controls with the
  goal pull and plasticity switched off);
* N up to 10⁵ for the ρ_c ∝ 1/N scaling; the bench stops at N = 1024 and uses only ER and BA graphs.

## License

MIT (see `LICENSE`).
