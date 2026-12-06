"""
Appendix D of Online Resource 2 (summarised in Section 4.4): imbibition with a
concentration-dependent capillary pressure
P_k = E (1 - omega c/c0) (s - 0.2)^-2, additive dispersion delta = D/alpha^2 (denoted nu in the article).
Realistic heat capacities (defaults of selfsimilar_pkc.Params).

    python run_pkc.py 1920 0.05 2.5     # Table S5 (delta = 0.05) and Fig. S1b
    python run_pkc.py 1920 0.02 2.5     # last column of Table S5
    python run_pkc.py 1920 0.05 36      # Fig. S1a
    python run_pkc.py 960 0.05 2.5      # grid check
Writes results/pk_l<lam>_o<omega>_d<delta>_N<N>.dat (xi, s, c/c0, T/T0) and a summary json.
"""
import sys
import json
import numpy as np
from selfsimilar_pkc import Params, solve, crossing

N = int(sys.argv[1])
delta = float(sys.argv[2])
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5
out = {}
for om in (0.0, 0.3, 0.5, 0.8):
    p = Params(lam=lam, omega=om)
    p.delta = delta
    xi, s, c, T, it, res = solve(N, p, maxit=400000)
    xc = crossing(xi, c, 0.5)
    xT = crossing(xi, T, 0.5)
    smin = float(s[xi <= xc].min())                       # minimum saturation behind the additive front
    I = float(np.trapezoid(s - p.s_init, xi))             # imbibed water volume
    np.savetxt(f"results/pk_l{lam:g}_o{om}_d{delta:g}_N{N}.dat", np.column_stack([xi, s, c, T]),
               header="xi  s  c/c0  T/T0")
    out[str(om)] = dict(xi_c=xc, xi_T=xT, s_min=smin, I=I, iterations=it, residual=res)
    print(f"omega={om}: xi_c={xc:.3f} xi_T={xT:.3f} min s={smin:.3f} I={I:.3f} (res {res:.1e})", flush=True)
json.dump(out, open(f"results/pk_l{lam:g}_d{delta:g}_N{N}.json", "w"), indent=1)
