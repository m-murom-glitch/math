"""1D additive transport with first-order adsorption kinetics and a step isotherm.

    m c_t + a_t = D c_xx - v c_x,   tau a_t = xi - a,   xi in chi(c)   on (0, L)
    c(0,t) = c_in (injection, Dirichlet),  D c_x(L,t) = 0 (free outflow)
    c(x,0) = 0, a(x,0) = 0 (well-prepared: 0 < c*, a0 = chi(0) = 0)

tau = 0 is the Stefan-type (equilibrium) limit  (m c + a)_t = D c_xx - v c_x, a in chi(c).

Scheme: finite volumes, central advection (cell Peclet < 2), explicit transport step,
then a per-cell implicit-Euler reaction step that conserves U = m c + a and solves the
monotone-graph inclusion exactly (unconditionally stable; tau = 0 gives the equilibrium
projection). Splitting error O(dt).
"""
import json
import sys
import numpy as np

M, D, V, CSTAR, CIN, L = 0.3, 1.0e-3, 1.0, 0.5, 1.0, 1.0
T = 0.65


def reaction(c_tr, a, kappa):
    """Implicit Euler for tau a_t = xi - a, xi in chi(c), with m c + a conserved.
    kappa = dt/tau (np.inf for equilibrium)."""
    U = M * c_tr + a
    if np.isinf(kappa):
        a1 = np.ones_like(a); a0 = np.zeros_like(a)
    else:
        a1 = (a + kappa) / (1 + kappa); a0 = a / (1 + kappa)
    c1 = (U - a1) / M          # branch xi = 1, valid if c1 > c*
    c0 = (U - a0) / M          # branch xi = 0, valid if c0 < c*
    am = U - M * CSTAR         # branch c = c*, a = U - m c*
    a_new = np.where(c1 > CSTAR, a1, np.where(c0 < CSTAR, a0, am))
    c_new = np.where(c1 > CSTAR, c1, np.where(c0 < CSTAR, c0, CSTAR))
    if np.isinf(kappa):
        xi = np.where(c1 > CSTAR, 1.0, np.where(c0 < CSTAR, 0.0, am))
    else:
        xi = np.where(c1 > CSTAR, 1.0, np.where(c0 < CSTAR, 0.0, ((1 + kappa) * am - a) / kappa))
    return c_new, a_new, xi


def run(tau, N=2000):
    h = L / N
    x = (np.arange(N) + 0.5) * h
    dt = 0.4 * min(M * h / V, M * h * h / (2 * D))
    nsteps = int(np.ceil(T / dt)); dt = T / nsteps
    kappa = np.inf if tau == 0 else dt / tau
    c = np.zeros(N); a = np.zeros(N)
    dev = 0.0  # int int |xi - a| dx dt
    for _ in range(nsteps):
        g_left = 2 * CIN - c[0]                    # ghost cell: c = CIN at x = 0
        cl = np.concatenate(([g_left], c[:-1]))
        cr = np.concatenate((c[1:], [c[-1]]))       # zero gradient at x = L
        # fluxes F = v c - D c_x at faces (central advection)
        F_left = V * 0.5 * (cl + c) - D * (c - cl) / h
        F_right = V * 0.5 * (c + cr) - D * (cr - c) / h
        F_right[-1] = V * c[-1]                     # outflow: advective only
        F_left[0] = V * CIN - D * (c[0] - g_left) / h
        c_tr = c - dt / (M * h) * (F_right - F_left)
        c, a, xi = reaction(c_tr, a, kappa)
        dev += np.sum(np.abs(xi - a)) * h * dt
    return x, c, a, dev


def front(x, a, level):
    i = np.where(a >= level)[0]
    if len(i) == 0:
        return np.nan
    j = i[-1]
    if j + 1 >= len(x):
        return x[j]
    # linear interpolation between j (a >= level) and j+1 (a < level)
    return x[j] + (a[j] - level) / (a[j] - a[j + 1]) * (x[j + 1] - x[j])


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    taus = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0]
    out = {"params": dict(m=M, D=D, v=V, cstar=CSTAR, cin=CIN, L=L, T=T, N=N), "runs": {}}
    for tau in taus:
        x, c, a, dev = run(tau, N)
        out["runs"][str(tau)] = dict(c=c.tolist(), a=a.tolist(), dev=dev,
                                     x10=front(x, a, 0.1), x50=front(x, a, 0.5), x90=front(x, a, 0.9),
                                     mass=float(np.sum(M * c + a) * (L / N)))
        print(tau, "dev", dev, "x50", out["runs"][str(tau)]["x50"],
              "width", out["runs"][str(tau)]["x10"] - out["runs"][str(tau)]["x90"], flush=True)
    out["x"] = x.tolist()
    json.dump(out, open(f"results/results_N{N}.json", "w"))
