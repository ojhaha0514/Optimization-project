"""Experiment: ZO gradient estimation as penalized least squares.

The data are y_j = <E_j, G> with rank-one probes E_j = a_j b_j' (EGGROLL). The ZO estimate Ghat = (1/N) sum_j y_j E_j
is one gradient step from X = 0 on the least-squares loss (1/2N) sum_j (y_j - <E_j, X>)^2. Adding a penalty and one
proximal step gives:
  ridge         (1/2)||X||_F^2 : a rescaling of Ghat; here with the data-driven James-Stein weight;
  lasso         ||X||_1        : soft-thresholding of the entries of Ghat (universal threshold nu_e sqrt(2 log d));
  nuclear norm  ||X||_*        : soft-thresholding of the singular values of Ghat at the noise edge (empirical null);
  ours                          : optimal shrinkage of the singular values (Algorithm 1, spectral step);
  full nuclear-norm regression  : many proximal steps (FISTA with backtracking), lambda decreased from the noise
                                  edge to 1e-3 of it (continuation); the end point nearly interpolates the data.
Part A: synthetic G (80 x 120, rank 3, setting of Figure 2), 10 draws per N, with exact slopes and with noisy
slopes y_j = <E_j, G> + eps_j, eps_j ~ N(0, ||G||^2) (noise as large as the slope itself).
Part B: the real gradient of Figure 3 (hidden 512 x 512 matrix after 100 gradient steps), one draw per N."""
import numpy as np, json, time, sys
from shrink import shrinker, low_rank, flip_scale

rng = np.random.default_rng(31)


def fwd(X, A, B):
    return ((A @ X) * B).sum(1)


def adj(r, A, B):
    return (A * r[:, None]).T @ B / len(r)


def svt(Z, t):
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return (U * np.maximum(s - t, 0)) @ Vt, int((s > t).sum())


def nuclear_full(y, A, B, lam0, G, stages=8, iters=40, tol=1e-6):
    """FISTA with backtracking for (1/2N)||y - A(X)||^2 + lam ||X||_*, lam from lam0 down to 1e-3 lam0.
    Returns the relative error at the end of each stage and the final rank."""
    g2 = (G ** 2).sum(); X = np.zeros_like(G); L = 1.0; path = []; k = 0
    for lam in lam0 * np.logspace(0, -3, stages):
        Y = X.copy(); t = 1.0
        for _ in range(iters):
            rY = fwd(Y, A, B) - y; fY = 0.5 * (rY ** 2).mean(); gY = adj(rY, A, B)
            while True:
                Xn, k = svt(Y - gY / L, lam / L); D = Xn - Y
                fX = 0.5 * ((fwd(Xn, A, B) - y) ** 2).mean()
                if fX <= fY + (gY * D).sum() + 0.5 * L * (D ** 2).sum() + 1e-14 * max(fY, 1e-300):
                    break
                L *= 2.0
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Y = Xn + ((t - 1) / tn) * (Xn - X)
            ch = np.linalg.norm(Xn - X) / max(np.linalg.norm(Xn), 1e-300); X = Xn; t = tn
            if ch < tol:
                break
        L = max(L / 4, 0.25)
        path.append(float(((X - G) ** 2).sum() / g2))
    return path, k


def one_draw(G, N, noise_sd=0.0):
    m, n = G.shape; d = m * n; g2 = (G ** 2).sum()
    A = rng.standard_normal((N, m)); B = rng.standard_normal((N, n))
    y = fwd(G, A, B) + noise_sd * np.sqrt(g2) * rng.standard_normal(N)
    Gh = adj(y, A, B)
    nu = np.sqrt((y ** 2).sum()) / N                                      # noise level of one entry (white part)
    noise = (y ** 2 * (A ** 2).sum(1) * (B ** 2).sum(1)).sum() / N ** 2   # noise energy E||Ghat - G||^2
    c = flip_scale(y, (A[:, :, None], B[:, :, None]), nu, rng)            # empirical null
    edge = c * nu * (np.sqrt(m) + np.sqrt(n))
    e = lambda X: float(((X - G) ** 2).sum() / g2)
    out = {"zo": e(Gh)}
    out["ridge"] = e(max(0.0, 1 - noise / (Gh ** 2).sum()) * Gh)
    lam_e = np.sqrt(noise / d) * np.sqrt(2 * np.log(d))
    out["lasso"] = e(np.sign(Gh) * np.maximum(np.abs(Gh) - lam_e, 0))
    out["soft"] = e(svt(Gh, edge)[0])
    U, s, Vt = np.linalg.svd(Gh, full_matrices=False)
    beta = min(m, n) / max(m, n); tau = c * nu * np.sqrt(max(m, n))
    out["ours"] = e((U * (shrinker(s / tau, beta) * tau)) @ Vt)
    t0 = time.time()
    path, k = nuclear_full(y, A, B, edge, G)
    out["full_path"] = path; out["full"] = path[-1]; out["full_best"] = min(path); out["full_rank"] = k
    out["full_time"] = time.time() - t0
    return out


def summarize(rs):
    keys = ("zo", "ridge", "lasso", "soft", "ours", "full", "full_best", "full_rank")
    return {k: float(np.median([r[k] for r in rs])) for k in keys} | {"full_path": np.median([r["full_path"] for r in rs], 0).tolist()}


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "AB"
    res = json.load(open("results_penalties.json")) if part == "B" else {}
    if "A" in part:
        m, n = 80, 120; sv = np.array([1.0, 0.6, 0.35]); sv = sv / np.linalg.norm(sv)
        Ns = (100, 250, 640, 1000, 1600, 2500, 4000, 10000); R = 10
        for tag, sd in (("A", 0.0), ("A_noisy", 1.0)):
            res[tag] = {"m": m, "n": n, "sv": sv.tolist(), "Ns": Ns, "reps": R, "noise_sd": sd, "dof": int(len(sv) * (m + n - len(sv))), "N": {}}
            for N in Ns:
                rs = [one_draw(low_rank(rng, m, n, sv), N, sd) for _ in range(R)]
                res[tag]["N"][str(N)] = summarize(rs)
                print("%s N=%5d  " % (tag, N) + "  ".join("%s %.3g" % (k, v) for k, v in res[tag]["N"][str(N)].items() if k != "full_path"), flush=True)
            json.dump(res, open("results_penalties.json", "w"))
    if "B" in part:
        import exp_nn
        exp_nn.h = 512
        X, Y = exp_nn.data(); Ws = exp_nn.init(0)
        for _ in range(100):
            Ws = [W - 0.3 * Gw for W, Gw in zip(Ws, exp_nn.grad(Ws, X, Y))]
        G = exp_nn.grad(Ws, X, Y)[1]
        res["B"] = {"Ns": [4096, 16384, 65536], "N": {}}
        for N in res["B"]["Ns"]:
            r = one_draw(G, N)
            res["B"]["N"][str(N)] = r
            print("B N=%5d  " % N + "  ".join("%s %.3g" % (k, v) for k, v in r.items() if k != "full_path"), flush=True)
            json.dump(res, open("results_penalties.json", "w"))
    print("done")
