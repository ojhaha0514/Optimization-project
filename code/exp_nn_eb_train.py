"""Report v2 (empirical Bayes). Training the network 64-512-512-10 as in exp_nn_wide_train.py (N = 16384 rank-one
probes, exact slopes, plain updates, 60 steps, seed 0) with the two EB estimators:
  lw : layer-wise EB (block James-Stein weights)      eb : spectral + bulk EB (learned bulk weight)"""
import numpy as np, json, os, sys
import exp_nn
from shrink import *

exp_nn.h = 512
T, N = 60, 16384
X, y = exp_nn.data()


def train(method, eta, seed=0):
    Ws = exp_nn.init(seed); rng = np.random.default_rng(seed)
    curve, wts = [], []
    for t in range(T):
        G = exp_nn.grad(Ws, X, y)
        if t % 2 == 0:
            curve.append(float(exp_nn.loss(Ws, X, y)))
            if not np.isfinite(curve[-1]) or curve[-1] > 1e4:
                curve += [float("inf")] * (T // 2 - len(curve)); break
        A = [rng.standard_normal((N, g.shape[0])) for g in G]; B = [rng.standard_normal((N, g.shape[1])) for g in G]
        yv = sum(((A[l] @ G[l]) * B[l]).sum(1) for l in range(3))
        nu = np.sqrt((yv ** 2).mean() / N)
        U, w = [], []
        for l in range(3):
            P = (A[l][:, :, None], B[l][:, :, None]); u = es_estimate(yv, P); noise = noise_energy(yv, P)
            if method == "lw":
                wl = js_weight(u, noise); u = wl * u; w.append(wl)
            else:
                u, wb, kd = eb_two_level(u, nu, noise, scale=flip_scale(yv, P, nu, rng, k=1)); w.append(wb)
            U.append(u)
        wts.append(w)
        Ws = [W - eta * u for W, u in zip(Ws, U)]
    return curve, np.mean(wts, 0).tolist()


if __name__ == "__main__":
    out = json.load(open("results_nn_eb_train.json")) if os.path.exists("results_nn_eb_train.json") else {"T": T, "N": N}
    runs = [(m, e) for m in ("lw", "eb") for e in (1.2, 2.4, 4.8, 9.6, 19.2)]
    for method, eta in runs:
        key = "%s|eta=%g" % (method, eta)
        if key in out:
            continue
        curve, w = train(method, eta)
        out[key] = {"curve": curve, "mean_weights": w}
        print(key, "loss at steps 0,10,..,50:", np.array2string(np.array(curve[::5]), precision=4), "mean weights", np.round(w, 3), flush=True)
        json.dump(out, open("results_nn_eb_train.json", "w"))
