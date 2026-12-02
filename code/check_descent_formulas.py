"""Monte Carlo checks of two formulas of Appendix A (they print; no results file).
1. Rank-r probes, several layers, one shared scalar (Lemma 8, used in Proposition 5):
   E<ghat, H ghat> = (1 + 1/N) <g,Hg> + ( |g|^2 tr(H) + (2/r) sum_l tr(H_ll K_{G_l}) ) / N.
2. The control-variate example: error and best expected decrease of the ES estimate and of the control variate."""
import numpy as np

rng = np.random.default_rng(0)


def K_matrix(G):
    """Matrix of U -> G G'U + U G'G + G U'G in row-major coordinates."""
    m, n = G.shape; K = np.zeros((m * n, m * n))
    for k in range(m * n):
        U = np.zeros(m * n); U[k] = 1; U = U.reshape(m, n)
        K[:, k] = (G @ G.T @ U + U @ G.T @ G + G @ U.T @ G).ravel()
    return K


def probes(nb, N, shape, r):
    m, n = shape
    if r is None:
        return rng.standard_normal((nb, N, m * n))
    A = rng.standard_normal((nb, N, m, r)); B = rng.standard_normal((nb, N, n, r))
    return (np.einsum("bjir,bjkr->bjik", A, B) / np.sqrt(r)).reshape(nb, N, m * n)


# 1. two layers (4x5 and 3x6), a random positive semidefinite Hessian on all 38 coordinates, N = 7 probes
shapes = [(4, 5), (3, 6)]; d = sum(m * n for m, n in shapes); N = 7
M = rng.standard_normal((d, d)); H = M @ M.T / d
G = [rng.standard_normal(s) for s in shapes]; g = np.concatenate([x.ravel() for x in G]); g2 = g @ g; h = g @ H @ g
off = np.cumsum([0] + [m * n for m, n in shapes])
chi = sum(np.trace(H[off[l]:off[l + 1], off[l]:off[l + 1]] @ K_matrix(G[l])) for l in range(2))
print("1. E<ghat,H ghat>, two layers, N = %d  (T = %.1f, S = %.1f)" % (N, np.trace(H) * g2 / h, chi / h))
for r in (1, 2, 8, None):
    q = []
    for _ in range(20):
        E = np.concatenate([probes(20000, N, s, r) for s in shapes], axis=2)
        gh = np.einsum("bj,bjd->bd", E @ g, E) / N
        q.append(np.einsum("bd,de,be->b", gh, H, gh))
    q = np.concatenate(q)
    formula = h * (1 + 1 / N) + (g2 * np.trace(H) + (0 if r is None else 2 / r) * chi) / N
    print("   rank %-5s simulation %.2f +- %.2f   formula %.2f" % ("dense" if r is None else r, q.mean(), q.std() / np.sqrt(len(q)), formula))

# 2. control variate on a 2x2 layer: G = e11, H = diag(1,1,1,100), G - v = e22/2, N = 32
Hd = np.array([1, 1, 1, 100.0]); Gv = np.array([1, 0, 0, 0.0]); D = np.array([0, 0, 0, 0.5]); N = 32
print("2. control variate: error and best decrease, simulation (formula)")
for r in (1, 2, 3, None):
    E = probes(400000, N, (2, 2), r); ir = 0 if r is None else 1 / r; out = []
    for probed, base in ((Gv, 0 * Gv), (D, Gv - D)):
        U = base + np.einsum("bj,bjd->bd", E @ probed, E) / N
        out += [((U - Gv) ** 2).sum(1).mean(), (U @ Gv).mean() ** 2 / (2 * ((U ** 2) @ Hd).mean())]
    print("   rank %-5s ES: error %.4f (%.4f), decrease %.4f (%.4f)   control variate: error %.4f (%.4f), decrease %.4f (%.4f)" % (
        "dense" if r is None else r, out[0], (5 + 10 * ir) / 32, out[1], 16 / (136 + 10 * ir), out[2], (5 + 10 * ir) / 128, out[3], 64 / (331 + 604 * ir)))
