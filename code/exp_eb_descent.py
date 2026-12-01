"""Report v2 (empirical Bayes). The quadratics of exp_descent.py with the spectral + bulk EB estimator
(bulk weight learned by James-Stein instead of the fixed 1/kappa of 'two-level')."""
import numpy as np, json, os
from shrink import *
import exp_descent as ed

m, n, N, T = ed.m, ed.n, ed.N, ed.T


def run(L, R, Ws, eta, seed):
    rng = np.random.default_rng(seed)
    W = np.zeros((m, n)); curve, wb = [], []
    for t in range(T):
        D = W - Ws; G = (L[:, None] * D) * R[None, :]; f = 0.5 * (D * G).sum(); curve.append(f)
        if not np.isfinite(f) or f > 1e6 * curve[0]:
            curve += [np.inf] * (T - len(curve)); break
        P = probes(rng, N, m, n, "rank1", 1); y = measure(G, P)
        nu = np.sqrt((y ** 2).mean() / N)
        U, w, k = eb_two_level(es_estimate(y, P), nu, noise_energy(y, P), scale=flip_scale(y, P, nu, rng))
        wb.append(w)
        W = W - eta * U
    return np.array(curve), np.array(wb)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Ws = low_rank(rng, m, n, np.array([3.0, 2.0, 1.0]))          # same target as exp_descent.py
    specs = {"isotropic": (np.ones(m), np.ones(n)), "decaying": (1.0 / np.arange(1, m + 1), 1.0 / np.arange(1, n + 1))}
    out = {}
    for name, (L, R) in specs.items():
        e0 = 1.0 if name == "isotropic" else 4.0
        best = None
        for eta in [e0 * 2.0 ** k for k in range(-2, 2)]:
            runs = [run(L, R, Ws, eta, s) for s in range(2)]
            c = np.mean([r[0] for r in runs], 0); wb = np.mean([r[1] for r in runs], 0) if np.isfinite(c[-1]) else None
            print(name, "eta %.3g" % eta, "final/initial %.3e" % (c[-1] / c[0]),
                  "steps to 1e-2,1e-4:", [int(np.argmax(c < t * c[0])) if (c < t * c[0]).any() else None for t in [1e-2, 1e-4]],
                  "bulk weight at steps 0,5,20,60:", None if wb is None else np.round(wb[[0, 5, 20, 60]], 4), flush=True)
            if np.isfinite(c[-1]) and (best is None or c[-1] < best[0][-1]):
                best = (c, eta, wb)
        out[name] = {"eta": best[1], "curve": (best[0] / best[0][0]).tolist(), "bulk_weight": best[2].tolist(), "kappa": 1 + m * n / N}
    json.dump(out, open("results_eb_descent.json", "w"))
