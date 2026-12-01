"""Control for report v2: exact-gradient descent with fixed per-layer stepsizes eta_l = eta * wbar_l, where wbar_l
are the mean layer-wise EB weights of the run 'lw|eta' in results_nn_eb_train.json. If this is as fast as layer-wise
EB, the gain of layer-wise EB in training comes from its per-layer stepsizes (preconditioning), not from denoising."""
import numpy as np, json, os
import exp_nn

exp_nn.h = 512
T = 60
X, y = exp_nn.data()


def train_gd(etas, seed=0):
    Ws = exp_nn.init(seed); curve = []
    for t in range(T):
        G = exp_nn.grad(Ws, X, y)
        if t % 2 == 0:
            curve.append(float(exp_nn.loss(Ws, X, y)))
            if not np.isfinite(curve[-1]) or curve[-1] > 1e4:
                curve += [float("inf")] * (T // 2 - len(curve)); break
        Ws = [W - e * g for W, g, e in zip(Ws, G, etas)]
    return curve


if __name__ == "__main__":
    te = json.load(open("results_nn_eb_train.json"))
    out = json.load(open("results_nn_gd_layerwise.json")) if os.path.exists("results_nn_gd_layerwise.json") else {}
    for eta in (4.8, 9.6, 19.2):
        key = "lw|eta=%g" % eta
        if key not in te or key in out:
            continue
        etas = [eta * w for w in te[key]["mean_weights"]]
        c = train_gd(etas)
        out[key] = {"layer_etas": etas, "curve": c}
        print("GD with per-layer stepsizes", np.round(etas, 3), "loss at steps 0,10,..,50:", np.array2string(np.array(c[::5]), precision=4), flush=True)
    json.dump(out, open("results_nn_gd_layerwise.json", "w"))
