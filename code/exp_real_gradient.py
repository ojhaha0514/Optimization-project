"""Experiment: a real gradient matrix. G is the exact gradient of the 512x512 hidden weight matrix of the network
64-512-512-10 (exp_nn.py, digits data), at initialization and after 10 and 100 gradient steps (step size 0.3).
We (1) record its singular values (how close to low rank it is) and the same statistics for the other two matrices;
(2) treat G as the unknown of the regression y_j = <E_j, G> with rank-one probes on this matrix only, and compare
the relative error of the ES estimate, singular-value shrinkage (empirical null), Algorithm 1 (with the bulk step),
the oracle that knows the singular vectors of G (projection on the best number k of them), and Theorem 3."""
import numpy as np, json, time
import exp_nn
from shrink import shrinker, predicted_risk

exp_nn.h = 512
X, Y = exp_nn.data()
rng = np.random.default_rng(21)
NS = (256, 1024, 4096, 16384, 65536, 262144)
REPS = 3
CHUNK = 16384
FLIPS = 3


def regression(G, N):
    """One draw of N rank-one probes on G, processed in chunks. Returns the ES estimate, the noise level nu,
    the sign-flip ratio (empirical null) and the noise-energy estimate."""
    m, n = G.shape
    Gh = np.zeros_like(G); Gf = np.zeros((FLIPS, m, n)); s2 = 0.0; ne = 0.0
    for c in range(0, N, CHUNK):
        k = min(CHUNK, N - c)
        A = rng.standard_normal((k, m)); B = rng.standard_normal((k, n))
        y = ((A @ G) * B).sum(1)                                   # exact slopes y_j = a_j' G b_j
        Gh += (A * y[:, None]).T @ B
        for f in range(FLIPS):
            Gf[f] += (A * (y * rng.choice([-1.0, 1.0], k))[:, None]).T @ B
        s2 += (y ** 2).sum(); ne += (y ** 2 * (A ** 2).sum(1) * (B ** 2).sum(1)).sum()
    Gh /= N; Gf /= N
    nu = np.sqrt(s2 / N ** 2)
    edge = nu * (np.sqrt(m) + np.sqrt(n))
    c = max(1.0, 1.1 * max(np.linalg.norm(F, 2) for F in Gf) / edge)
    return Gh, nu, c, ne / N ** 2


def shrink_all(Gh, nu, c, noise):
    """Singular-value shrinkage (spectral step) and Algorithm 1 (spectral + bulk step) from one SVD."""
    m, n = Gh.shape
    U, s, Vt = np.linalg.svd(Gh, full_matrices=False)
    beta = min(m, n) / max(m, n); tau = c * nu * np.sqrt(max(m, n))
    sh = shrinker(s / tau, beta) * tau; det = sh > 0; k = int(det.sum())
    w = max(0.0, 1.0 - noise * (len(s) - k) / len(s) / max(float((s[~det] ** 2).sum()), 1e-300))
    return (U * sh) @ Vt, (U * np.where(det, sh, w * s)) @ Vt, k, w


def spectrum_stats(G):
    s = np.linalg.svd(G, compute_uv=False); e = s ** 2 / (s ** 2).sum(); cum = np.cumsum(e)
    return {"shape": list(G.shape), "sv": s.tolist(), "share_top": {str(k): float(cum[k - 1]) for k in (1, 2, 5, 10, 20, 50) if k <= len(s)},
            "rank90": int(np.searchsorted(cum, 0.9) + 1), "rank99": int(np.searchsorted(cum, 0.99) + 1),
            "stable_rank": float((s ** 2).sum() / s[0] ** 2)}


def state(Ws, tag):
    grads = exp_nn.grad(Ws, X, Y)
    out = {"loss": float(exp_nn.loss(Ws, X, Y)), "matrices": [spectrum_stats(G) for G in grads]}
    G = grads[1]; m, n = G.shape; g2 = (G ** 2).sum()
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    st = out["matrices"][1]
    print("%s: loss %.4f | 512x512 matrix: energy of top 1/5/10/20 directions %s, 90%% of the energy in %d directions, stable rank %.1f" % (
        tag, out["loss"], [round(st["share_top"][k], 2) for k in ("1", "5", "10", "20")], st["rank90"], st["stable_rank"]), flush=True)
    out["Nstar"] = (np.sqrt(m * n) * g2 / s[:10] ** 2).tolist()
    res = {k: [] for k in ("es", "svs", "alg1", "oracle", "oracle_k", "kept", "w", "c", "pred", "es_theory")}
    for N in NS:
        acc = {k: [] for k in ("es", "svs", "alg1", "oracle", "oracle_k", "kept", "w", "c")}
        for _ in range(REPS):
            Gh, nu, c, noise = regression(G, N)
            S1, S2, k, w = shrink_all(Gh, nu, c, noise)
            proj = np.einsum("im,mn,in->i", U.T, Gh, Vt)          # u_i' Ghat v_i
            err_k = np.cumsum((proj - s) ** 2) + (g2 - np.cumsum(s ** 2))   # oracle projection on the top k
            kb = int(np.argmin(err_k))
            acc["es"].append(((Gh - G) ** 2).sum() / g2); acc["svs"].append(((S1 - G) ** 2).sum() / g2)
            acc["alg1"].append(((S2 - G) ** 2).sum() / g2); acc["oracle"].append(min(1.0, err_k[kb] / g2))
            acc["oracle_k"].append(kb + 1); acc["kept"].append(k); acc["w"].append(w); acc["c"].append(c)
        for k in acc:
            res[k].append(float(np.mean(acc[k])))
        res["pred"].append(float(predicted_risk(s, m, n, N))); res["es_theory"].append((m * n + 1) / N)
        print("  N=%7d  relative error: ES %.3g (theory %.3g) | SV shrinkage %.3f | Algorithm 1 %.3f | oracle %.4f (k=%.0f) | Theorem 3 (dense) %.3f | kept %.1f, bulk weight %.3f, null ratio %.2f" % (
            N, res["es"][-1], res["es_theory"][-1], res["svs"][-1], res["alg1"][-1], res["oracle"][-1], res["oracle_k"][-1], res["pred"][-1],
            res["kept"][-1], res["w"][-1], res["c"][-1]), flush=True)
    out.update(res)
    return out


if __name__ == "__main__":
    t0 = time.time(); out = {"Ns": list(NS), "reps": REPS}
    Ws = exp_nn.init(0)
    out["init"] = state(Ws, "initialization")
    for t in range(100):
        Ws = [W - 0.3 * G for W, G in zip(Ws, exp_nn.grad(Ws, X, Y))]
        if t + 1 in (10, 100):
            out["gd%d" % (t + 1)] = state(Ws, "after %d gradient steps" % (t + 1))
    json.dump(out, open("results_real_gradient.json", "w"))
    print("done in %.0f s" % (time.time() - t0))
