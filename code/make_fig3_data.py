"""
Data file for Fig. 3: relative errors of the front positions versus the grid step
(realistic baseline, lambda = 2.5 W/(m K)).

Reads the profiles of the grid study written by
    python selfsimilar_imbibition.py --save results/base_lam2.5
and writes results/fig3_errors.dat (columns N, h, err_c, err_tr, err_s, err_T; errors relative
to the Richardson-extrapolated values from the two finest grids).

    python make_fig3_data.py
"""
import numpy as np
from selfsimilar_imbibition import Params, fronts, fronts_subcell

NS = (60, 120, 240, 480, 960, 1920)
p = Params(lam=2.5)
rows = []
for N in NS:
    xi, s, c, T = np.loadtxt(f"results/base_lam2.5_N{N}.dat", unpack=True)
    _, xs, xT = fronts(xi, s, c, T, p)
    xc, xtr = fronts_subcell(xi, s, c, T, p)
    rows.append((N, p.xi_max / N, xc, xtr, xs, xT))
ext = np.array([2 * rows[-1][k] - rows[-2][k] for k in (2, 3, 4, 5)])

with open("results/fig3_errors.dat", "w") as fh:
    fh.write("# N h err_c err_tr err_s err_T (relative to Richardson-extrapolated values; realistic baseline)\n")
    for N, h, *x in rows:
        e = np.abs(np.array(x) - ext) / ext
        fh.write(f"{N} {h:.6f} " + " ".join(f"{v:.6e}" for v in e) + "\n")
