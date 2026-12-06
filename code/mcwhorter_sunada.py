"""Verification against the McWhorter-Sunada (1990) exact solution for countercurrent imbibition.

Isothermal, no additive (c = 0, T = 0, viscosity ratio 5). In the Boltzmann variable the code solves
    xi/2 s' + (D(s) s')' = 0,   s(0) = S0, s(inf) = Si,   D(s) = F(s) P'(s) > 0.
With the flux q(s) = -D ds/dxi one has xi(s) = 2 q'(s) and q'' = -D/(2q), q(Si) = 0, q'(S0) = 0, i.e.
    q(s) = int_Si^S0 (min(beta, s) - Si) D(beta) / (2 q(beta)) dbeta,      xi(s) = int_s^S0 D/q dbeta,
which is the McWhorter-Sunada integral equation (porosity is contained in D). It is solved by the
damped fixed-point iteration q <- sqrt(q * T[q]) on a grid clustered at Si.
"""
import json
import numpy as np
from selfsimilar_imbibition import Params, Fcoef, dPcap, solve

p = Params(lam=2.5); p.c_inj = 0.0; p.T_inj = 0.0
S0, Si = p.s_inj, p.s_init
D = lambda s: Fcoef(s, 0.0 * s, 0.0 * s, p) * dPcap(s)


def exact(M=20000):
    eta = np.linspace(0, 1, M + 1)
    b = Si + (S0 - Si) * eta**2                      # clustered at Si
    Db = D(b)
    q = (b - Si) * (S0 - b + 0.05)                   # initial guess
    q[0] = 0.0
    for it in range(2000):
        g = np.zeros_like(b); g[1:] = Db[1:] / (2 * q[1:])
        w = g * (b - Si)                             # integrand weight for beta < s part
        # q(s) = int_Si^s (beta - Si) g dbeta + (s - Si) int_s^S0 g dbeta
        cumw = np.concatenate(([0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(b))))
        cumg = np.concatenate(([0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(b))))
        Tq = cumw + (b - Si) * (cumg[-1] - cumg)
        qn = np.sqrt(np.maximum(q * Tq, 0))
        if np.max(np.abs(qn - q)) < 1e-14:
            break
        q = qn
    g = np.zeros_like(b); g[1:] = Db[1:] / q[1:]
    cumg = np.concatenate(([0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(b))))
    xi = cumg[-1] - cumg                             # xi(s) = int_s^S0 D/q
    return b, xi, it


if __name__ == "__main__":
    b, xi_ex, it = exact()
    b2, xi2, _ = exact(40000)
    levels = np.array([0.30, 0.40, 0.50, 0.60, 0.70])
    ex = np.interp(levels, b, xi_ex); ex2 = np.interp(levels, b2, xi2)
    print("exact xi(s) at", levels, ":", np.round(ex, 5), " (M=40000:", np.round(ex2, 5), ") iterations", it)
    rows = []
    for N in (60, 120, 240, 480, 960, 1920):
        xi, s, c, T, itc, res = solve(N, p, maxit=1500000)
        num = np.array([xi[np.where(s >= L)[0][-1]] + (s[np.where(s >= L)[0][-1]] - L) /
                        (s[np.where(s >= L)[0][-1]] - s[np.where(s >= L)[0][-1] + 1]) * (xi[1] - xi[0]) for L in levels])
        err = np.abs(num - ex) / ex
        rows.append(dict(N=N, num=num.tolist(), maxrel=float(err.max()), err50=float(err[2])))
        print(N, np.round(num, 5), "max rel err %.2e" % err.max(), flush=True)
    json.dump(dict(levels=levels.tolist(), exact=ex.tolist(), rows=rows), open("results/mcwhorter_sunada.json", "w"), indent=1)
