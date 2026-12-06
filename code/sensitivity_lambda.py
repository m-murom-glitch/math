"""
Sensitivity studies of Section 4.4 (N = 960, realistic baseline of Table 2):
  Table S3 (Online Resource 2) - thermal conductivity lambda,
  Table S4 (Online Resource 2) - heat capacities of oil and rock grains,
  Table 3 - adsorption constant Gamma_a and viscosity ratio mu_2^0/mu_1.
Writes results/sensitivity.txt and results/sensitivity.json.

    python sensitivity_lambda.py            # all runs in parallel (about 30 min on 4 cores)
"""
import json
from multiprocessing import Pool
import numpy as np
from selfsimilar_imbibition import Params, solve, fronts, fronts_subcell

N = 960
JOBS = ([("lambda", v) for v in (2.5, 5, 10, 20, 30, 36, 50)]
        + [("C2", v) for v in (1700e3, 2000e3)] + [("Cr", v) for v in (1800e3, 2400e3)]
        + [("Gamma_a", v) for v in (0.0, 0.05, 0.2, 0.4)]
        + [("mu_ratio", v) for v in (1.0, 2.0, 10.0, 20.0)])


def run(job, n=N):
    kind, val = job
    if kind == "lambda":
        p = Params(lam=val)
    elif kind == "C2":
        p = Params(C2=val)
    elif kind == "Cr":
        p = Params(Cr=val)
    else:
        p = Params()
    if kind == "Gamma_a":
        p.Gamma_a = val
    if kind == "mu_ratio":
        p.mu_ratio0 = val
    xi, s, c, T, it, res = solve(n, p, maxit=1500000)
    _, xs, xT = fronts(xi, s, c, T, p)
    xc, xtr = fronts_subcell(xi, s, c, T, p)
    I = float(np.trapezoid(s - p.s_init, xi))          # imbibed water volume
    return dict(kind=kind, value=val, beta=p.beta, kappa=p.kappa, xi_c=xc, xi_tr=xtr,
                xi_s=xs, xi_T=xT, I=I, iterations=it, residual=res)


if __name__ == "__main__":
    with Pool() as pool:
        out = pool.map(run, JOBS)
    json.dump(out, open("results/sensitivity.json", "w"), indent=1)
    with open("results/sensitivity.txt", "w") as fh:
        fh.write(f"{'parameter':>9} {'value':>10} {'beta':>6} {'kap/a2':>7} {'xi_c':>7} {'xi_tr':>7} "
                 f"{'xi_s':>7} {'xi_T':>7} {'I':>7}\n")
        for r in out:
            fh.write(f"{r['kind']:>9} {r['value']:10.4g} {r['beta']:6.2f} {r['kappa']:7.2f} {r['xi_c']:7.3f} "
                     f"{r['xi_tr']:7.3f} {r['xi_s']:7.3f} {r['xi_T']:7.3f} {r['I']:7.3f}\n")
    print(open("results/sensitivity.txt").read())
