"""Report v2 (empirical Bayes). Network 64-512-512-10, exact slopes, rank-one probes on all three layers with one
shared scalar. Same states, probes and sign flips as exp_nn_wide.py (same seed and order of random draws), so the
ES / spectral numbers equal those of report v1. Added estimators:
  lw : layer-wise EB (block James-Stein):  w_l * Ghat_l,  w_l = (1 - noise_l / ||Ghat_l||^2)_+
  eb : spectral + bulk EB: optimal shrinker on detected directions + James-Stein weight on the rest
  js : isotropic EB (one James-Stein weight for the whole gradient)"""
import numpy as np, json
import exp_nn
from shrink import *

exp_nn.h = 512
X, y = exp_nn.data()
rng = np.random.default_rng(3)
Ws = exp_nn.init(0)
Ns = [1024, 4096, 16384, 65536]
out = {"Ns": Ns, "states": {}}
KEYS = ["es", "js", "lw", "shrink", "eb"]


def state(tag):
    G = exp_nn.grad(Ws, X, y); gall = sum((g ** 2).sum() for g in G); d = sum(g.size for g in G)
    res = {"loss": float(exp_nn.loss(Ws, X, y)), "d": d, "g2": float(gall), "layers": []}
    for l in range(3):
        m, n = G[l].shape; sv = np.linalg.svd(G[l], compute_uv=False)
        res["layers"].append({"shape": [m, n], "share": float((sv ** 2).sum() / gall), "Nstar": float(np.sqrt(m * n) * gall / sv[0] ** 2),
                              "err": {k: [] for k in KEYS}, "w_lw": [], "w_bulk": [], "k_det": [], "noise_ratio": []})
    res["cos"] = {k: [] for k in KEYS}; res["cos_lw_pred"] = []
    for N in Ns:
        A = [rng.standard_normal((N, g.shape[0])) for g in G]; B = [rng.standard_normal((N, g.shape[1])) for g in G]
        yv = sum(((A[l] @ G[l]) * B[l]).sum(1) for l in range(3))
        nu = np.sqrt((yv ** 2).mean() / N)
        est = {k: [] for k in KEYS}
        Us = []
        for l in range(3):
            P = (A[l][:, :, None], B[l][:, :, None])
            U = es_estimate(yv, P); sc = flip_scale(yv, P, nu, rng)          # same random draws as exp_nn_wide.py
            noise = noise_energy(yv, P)
            S = shrink(U, nu, scale=sc)
            E2, wb, kd = eb_two_level(U, nu, noise, scale=sc)
            wl = js_weight(U, noise)
            est["es"].append(U); est["shrink"].append(S); est["eb"].append(E2); est["lw"].append(wl * U)
            Us.append((U, noise))
            L = res["layers"][l]
            L["w_lw"].append(wl); L["w_bulk"].append(wb); L["k_det"].append(kd)
            m, n = G[l].shape
            L["noise_ratio"].append(noise / ((m * n * gall + (2 * m + 2 * n + 3) * (G[l] ** 2).sum()) / N))
        wjs = max(0.0, 1.0 - sum(nz for _, nz in Us) / sum((U ** 2).sum() for U, _ in Us))   # one weight for all layers
        est["js"] = [wjs * U for U, _ in Us]
        for k in KEYS:
            num = sum((V * Gl).sum() for V, Gl in zip(est[k], G)); den = sum((V ** 2).sum() for V in est[k])
            res["cos"][k].append(float(num / np.sqrt(gall * den + 1e-300)))
            for l in range(3):
                res["layers"][l]["err"][k].append(float(((est[k][l] - G[l]) ** 2).sum() / (G[l] ** 2).sum()))
        Bl = np.array([(Gl ** 2).sum() for Gl in G]); nl = np.array([Gl.size for Gl in G]) * gall / N
        res["cos_lw_pred"].append(float(np.sqrt((Bl ** 2 / (Bl + nl)).sum() / gall)))
        print(tag, "N", N, "cos", {k: round(v[-1], 3) for k, v in res["cos"].items()}, "lw pred %.3f" % res["cos_lw_pred"][-1],
              "| w_lw", [round(L["w_lw"][-1], 3) for L in res["layers"]], "w_bulk", [round(L["w_bulk"][-1], 3) for L in res["layers"]],
              "k", [L["k_det"][-1] for L in res["layers"]], "noise est/formula", [round(L["noise_ratio"][-1], 3) for L in res["layers"]], flush=True)
    out["states"][tag] = res


state("init")
for t in range(100):
    Ws = [W - 0.3 * g for W, g in zip(Ws, exp_nn.grad(Ws, X, y))]
    if t + 1 in (10, 100):
        state("gd%d" % (t + 1))
json.dump(out, open("results_nn_eb.json", "w"))
