# Two-phase filtration with non-equilibrium adsorption and heat transfer: computations

Code and data accompanying the article

> A. A. Mussina, *Stefan-Type Limit and Self-Similar Computations for Two-Phase Filtration
> with Non-Equilibrium Adsorption and Heat Transfer in Porous Media*,
> Transport in Porous Media (revised version).

Version 2.0 corresponds to the revised manuscript and its Online Resource 2 (ESM 2).
Version 1.0 (release `v1.0`) corresponds to the submitted version and uses its heat capacities;
its results are kept in `code/out/` for reference, and its scripts are available in release `v1.0`.
All versions are archived at Zenodo: https://doi.org/10.5281/zenodo.23133953

## What is computed

"ESM 2" denotes Online Resource 2 of the article (Appendices A–D, Fig. S1, Tables S1–S6).

| Article | Script | Output in `code/results/` |
|---|---|---|
| Sect. 4.1–4.3, Fig. 2, grid study (Table S1 of ESM 2, Fig. 3) | `selfsimilar_imbibition.py`, `make_fig3_data.py` | `base_lam*_N*.dat`, `grid_lam2.5.txt`, `fig3_errors.dat` |
| Sect. 4.3.1, McWhorter–Sunada benchmark (Table S2 of ESM 2) | `mcwhorter_sunada.py` | `mcwhorter_sunada.json` |
| Sect. 4.4: Γ_a and viscosity ratio (Table 3); thermal conductivity and heat capacities (Tables S3–S4 of ESM 2) | `sensitivity_lambda.py` | `sensitivity.txt`, `sensitivity.json` |
| Sect. 4.4 (last paragraph) and Appendix D of ESM 2: capillary pressure depending on c (Table S5, Fig. S1 of ESM 2) | `selfsimilar_pkc.py`, `run_pkc.py`, `fig6_pkc.py` | `pk_*.dat`, `pk_*.json` |
| Sect. 4.5, Figs. 4–5, limit τ → 0 with the step isotherm (Table S6 of ESM 2) | `relaxation_limit.py`, `make_figures.py` | `results_N4000.json`, `table.json` |

The self-similar solver uses the realistic baseline of Table 2: C₁ = 4180, C₂ = 1800,
C_r = 2000 kJ/(m³ K), λ = 2.5 W/(m K). The additive front is located by a sub-cell estimate
(zero of 𝒲 = ξ/2 − u/(s + Γ_a/m)), and the water front by a non-adsorbing tracer
(zero of ξ/2 − u/s). The residual of the stationary discrete equations includes the
equations for s, c and T and is reduced below 10⁻¹⁰ on every grid.

Notation in the code: the coefficient Ψ and the scaled capillary pressure J of the article are
called `F` and `P`; the scaled additive diffusivity ν of Appendix D is called `delta`
(`d` in the file names `pk_l<λ>_o<ω>_d<ν>_N<N>`).

## Requirements

Python 3 with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`).
Figures 1–3: a LaTeX distribution with PGFPlots/TikZ.

## Reproducing the results

Run all commands from the `code/` directory.

```bash
# Fig. 2, grid study (Table S1) and Fig. 3 (finest grids take several minutes)
python selfsimilar_imbibition.py --save results/base_lam2.5 > results/grid_lam2.5.txt
python selfsimilar_imbibition.py --lam 36 --save results/base_lam36
python make_fig3_data.py

# Table S2: McWhorter–Sunada exact solution
python mcwhorter_sunada.py

# Table 3 and Tables S3–S4: sensitivity studies (parallel, about 30 min on 4 cores)
python sensitivity_lambda.py

# Table S5 and Fig. S1: concentration-dependent capillary pressure
python run_pkc.py 1920 0.05 2.5
python run_pkc.py 1920 0.02 2.5
python run_pkc.py 1920 0.05 36
python fig6_pkc.py

# Figs. 4–5 and Table S6: limit tau -> 0
python relaxation_limit.py 4000
python make_figures.py
```

Use `--Nmax 240` with `selfsimilar_imbibition.py` for a quick test.

## Files

* `code/results/base_lam<λ>_N<N>.dat`, `code/results/pk_*.dat` – profiles: columns ξ, s, c/c⁰, T/T⁰
* `code/results/grid_lam2.5.txt` – grid study (front positions, errors, observed orders)
* `code/results/fig3_errors.dat` – relative errors of the front positions (columns N, h, ξ_c, ξ_tr, ξ_s, ξ_T)
* `code/results/mcwhorter_sunada.json` – exact and numerical positions of saturation levels
* `code/results/sensitivity.txt`, `sensitivity.json` – front positions and imbibed volume for all sensitivity runs
* `code/results/pk_l<λ>_d<ν>_N<N>.json` – front positions, minimum saturation and imbibed volume for ω = 0, 0.3, 0.5, 0.8
* `code/results/results_N4000.json`, `table.json` – profiles and convergence data for the limit τ → 0
* `figures/` – LaTeX/PGFPlots sources of Figs. 1–3 (they read data from `../code/results/`)
  and PDF files of the figures; `Fig6.pdf` is Fig. S1 of ESM 2
* `code/out/` – results of version 1.0 (submitted manuscript)

## License

MIT, see `LICENSE`.
