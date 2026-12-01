"""Report v2, inside the window N <~ T: training the network 64-512-512-10 with few probes (N = 64, 256), where
plain ES becomes unstable. Methods: es, lw (layer-wise EB); 'eb' equals 'lw' here because spectral EB detects
nothing below N* (630 to 6641). Exact slopes, rank-one probes, plain updates, 60 steps, seeds 0-2."""
import numpy as np, json, os
import exp_nn
from shrink import *

exp_nn.h = 512
T = 60
X, y = exp_nn.data()


def train(method, eta, N, seed):
    Ws = exp_nn.init(0); rng = np.random.default_rng(1000 + seed)
    curve = []
    for t in range(T):
        G = exp_nn.grad(Ws, X, y)
        if t % 2 == 0:
            curve.append(float(exp_nn.loss(Ws, X, y)))
            if not np.isfinite(curve[-1]) or curve[-1] > 1e4:
                curve += [float("inf")] * (T // 2 - len(curve)); break
        A = [rng.standard_normal((N, g.shape[0])) for g in G]; B = [rng.standard_normal((N, g.shape[1])) for g in G]
        yv = sum(((A[l] @ G[l]) * B[l]).sum(1) for l in range(3))
        U = []
        for l in range(3):
            P = (A[l][:, :, None], B[l][:, :, None]); u = es_estimate(yv, P)
            if method == "lw":
                u = js_weight(u, noise_energy(yv, P)) * u
            U.append(u)
        Ws = [W - eta * u for W, u in zip(Ws, U)]
    return curve


if __name__ == "__main__":
    out = json.load(open("results_nn_eb_smallN.json")) if os.path.exists("results_nn_eb_smallN.json") else {}
    grids = {"es": (0.0375, 0.075, 0.15, 0.3, 0.6), "lw": (0.6, 1.2, 2.4, 4.8, 9.6, 19.2, 38.4, 76.8)}
    for N in (256, 64):
        for method, etas in grids.items():
            for eta in etas:
                key = "%s|N=%d|eta=%g" % (method, N, eta)
                if key in out:
                    continue
                out[key] = [train(method, eta, N, s) for s in range(3)]
                fin = [c[25] for c in out[key]]
                print(key, "loss after 50 steps (3 seeds):", np.array2string(np.array(fin), precision=4), flush=True)
                json.dump(out, open("results_nn_eb_smallN.json", "w"))
