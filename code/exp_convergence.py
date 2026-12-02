"""Experiment: does ZO-SGD converge with a shrunk estimate? Quadratic f(W) = 1/2 ||W - W*||^2 (L = mu = 1, so
f - f* = ||W - W*||^2 / 2 and grad f = W - W*), W* of size 200 x 200 and rank 3 (target of exp_descent.py), N = 4000
rank-one probes per step, exact slopes. Estimators U of the gradient G = W - W*:
  zo     the ZO estimate (1/N) sum_j y_j E_j;
  one    one-step shrinkage (spectral step of Algorithm 1, measured threshold);
  alg1   Algorithm 1 (spectral step + data-driven ridge weight on the other directions);
  split  sample split (Proposition 5): directions found on half of the probes, estimate from the other half,
         weight 1 on the found directions and w = 1/sqrt(kappa') on the rest.
Along each run we measure, at checkpoints and with fresh probes, a = E<G,U>/||G||^2, b = E||U||^2/||G||^2 and
q = a^2/b, the quantities of Theorem 4 (for this f, the best expected one-step decrease is q (f - f*))."""
import numpy as np, json
from shrink import probes, measure, es_estimate, shrinker, flip_scale, eb_two_level, noise_energy, low_rank

m = n = 200; d = m * n; N, T = 4000, 120; beta = 1.0
KAP = 1 + (d + 2 * (m + n) + 3) / N                 # E||U||^2/||G||^2 of the ZO estimate, rank-one probes
KAP2 = 1 + (d + 2 * (m + n) + 3) / (N // 2)         # the same with half of the probes
CHECK = (0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 119)


def estimate(G, method, rng):
    if method == "split":
        PA = probes(rng, N // 2, m, n, "rank1", 1); yA = measure(G, PA)
        PB = probes(rng, N - N // 2, m, n, "rank1", 1); yB = measure(G, PB)
        GA = es_estimate(yA, PA); nuA = np.sqrt((yA ** 2).mean() / (N // 2))
        cA = flip_scale(yA, PA, nuA, rng)
        Uf, s, Vt = np.linalg.svd(GA, full_matrices=False); tau = cA * nuA * np.sqrt(max(m, n))
        k = int((shrinker(s / tau, beta) > 0).sum()); Uk, Vk = Uf[:, :k], Vt[:k].T
        GB = es_estimate(yB, PB); PG = Uk @ (Uk.T @ GB @ Vk) @ Vk.T
        return PG + (GB - PG) / np.sqrt(KAP2)
    P = probes(rng, N, m, n, "rank1", 1); y = measure(G, P); Gh = es_estimate(y, P)
    if method == "zo":
        return Gh
    nu = np.sqrt((y ** 2).mean() / N); c = flip_scale(y, P, nu, rng)
    if method == "alg1":
        return eb_two_level(Gh, nu, noise_energy(y, P), scale=c)[0]
    Uf, s, Vt = np.linalg.svd(Gh, full_matrices=False); tau = c * nu * np.sqrt(max(m, n))
    return (Uf * (shrinker(s / tau, beta) * tau)) @ Vt


def moments(G, method, rng, R=16):
    g2 = (G ** 2).sum(); Us = [estimate(G, method, rng) for _ in range(R)]
    a = np.mean([(G * U).sum() for U in Us]) / g2; b = np.mean([(U ** 2).sum() for U in Us]) / g2
    return float(a), float(b)


def run(Ws, method, eta, seed, measure_moments=False):
    rng = np.random.default_rng(seed); W = np.zeros((m, n)); curve, mom = [], {}
    for t in range(T):
        G = W - Ws; f = 0.5 * (G ** 2).sum(); curve.append(f)
        if not np.isfinite(f) or f > 1e6 * curve[0]:
            curve += [np.inf] * (T - len(curve)); break
        if measure_moments and t in CHECK:
            mom[t] = moments(G, method, np.random.default_rng(1000 + t))
        W = W - eta * estimate(G, method, rng)
    return np.array(curve), mom


if __name__ == "__main__":
    Ws = low_rank(np.random.default_rng(0), m, n, np.array([3.0, 2.0, 1.0]))
    grids = {"zo": [1 / KAP], "one": [0.25, 0.5, 1.0], "alg1": [0.25, 0.5, 1.0], "split": [0.125, 0.25, 0.5, 1.0]}
    out = {"m": m, "n": n, "N": N, "T": T, "kappa": KAP, "kappa_half": KAP2, "check": list(CHECK)}
    for method, grid in grids.items():
        best = None
        for eta in grid:
            c = np.mean([run(Ws, method, eta, s)[0] for s in range(2)], 0)
            steps = [int(np.argmax(c < t * c[0])) if (c < t * c[0]).any() else None for t in (1e-2, 1e-4)]
            print(method, "eta %.4g" % eta, "final/initial %.3e" % (c[-1] / c[0]), "steps to 1e-2, 1e-4:", steps, flush=True)
            if np.isfinite(c[-1]) and (best is None or c[-1] < best[1][-1]):
                best = (eta, c, steps)
        eta = best[0]
        _, mom = run(Ws, method, eta, 0, measure_moments=True)
        out[method] = {"eta": eta, "curve": (best[1] / best[1][0]).tolist(), "steps": best[2],
                       "a": [mom[t][0] for t in CHECK if t in mom], "b": [mom[t][1] for t in CHECK if t in mom],
                       "q": [mom[t][0] ** 2 / mom[t][1] for t in CHECK if t in mom], "t": [t for t in CHECK if t in mom]}
        print(method, "best eta %.4g" % eta, "q along the run:", np.round(out[method]["q"], 3), flush=True)
        json.dump(out, open("results_convergence.json", "w"))
    out["theory_zo_steps"] = [float(np.log(1 / t) / -np.log(1 - 1 / KAP)) for t in (1e-2, 1e-4)]
    json.dump(out, open("results_convergence.json", "w"))
    print("Theorem 4 for the ZO estimate: steps to 1e-2, 1e-4 =", np.round(out["theory_zo_steps"], 1))
