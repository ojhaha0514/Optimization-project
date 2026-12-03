"""The experiment of the report. A d x d matrix, rank-one probes E_j = a_j b_j' (EGGROLL), exact slopes
y_j = <E_j, G>. Estimators of G:
  naive    Ghat = (1/N) sum_j y_j E_j                      (least squares with E'E/N replaced by its mean I);
  ridge    min ||X||_F   subject to <E_j, X> = y_j        (penalized least squares, lambda -> 0; closed form);
  lasso    min ||X||_1   subject to <E_j, X> = y_j        (lambda -> 0 by continuation);
  nuclear  min ||X||_*   subject to <E_j, X> = y_j        (lambda -> 0 by continuation);
  rank     min sum_j (y_j - <E_j, X>)^2 over rank(X) <= s (alternating least squares on X = U V').
Parts (each has its own seed, so each can be run alone: python3 exp_square.py a|b|c|p|r):
(a) relative error against the number of probes N; d = 100, rank(G) = 3, median of 5 draws (the same draws for
    all estimators);
(b) ZO-SGD on F(W) = 1/2 ||W - W*||^2 with rank(W0 - W*) = 3 and N = 2000 probes per step: F against the number
    of steps (2N function evaluations per step);
(c) number of function evaluations needed to reduce F by the factor 1e-3, against d (rank 3):
    nuclear, rank: one step; the smallest N on a grid of multiples of s(2d-s) with error <= 1e-3 in 3 of 3 draws;
    naive ZO-SGD (N = d probes per step, best constant step) on two functions: F(W) = 1/2 ||W - W*||^2
    (same curvature in all directions) and F(W) = 1/2 ||(W - W*) X||^2 with X in R^{d x s}, X'X = I (one layer,
    s examples: the gradient has rank <= s at every W, and so has the curvature); simulation and exact value;
(p) the lasso error for every lambda of the path (not only lambda -> 0), N = 1000, 2000, 4000;
(r) the nuclear-norm estimate with probes of rank r = 1, 2, 4 (d = 100, s = 3, 3 draws)."""
import numpy as np, json, sys, time

rng = np.random.default_rng(0)


def low_rank(d, s):
    U, _ = np.linalg.qr(rng.standard_normal((d, s))); V, _ = np.linalg.qr(rng.standard_normal((d, s)))
    return (U * np.linspace(1.0, 0.5, s)) @ V.T


def draw(d, N, r=1):
    """N probes: rank one, E_j = a_j b_j' (arrays N x d), or rank r, E_j = A_j B_j'/sqrt(r) (arrays N x r x d)."""
    if r == 1:
        return rng.standard_normal((N, d)), rng.standard_normal((N, d))
    return rng.standard_normal((N, r, d)), rng.standard_normal((N, r, d))


def fwd(X, A, B):                       # the slopes <E_j, X>
    if A.ndim == 2:
        return ((A @ X) * B).sum(1)
    N, r, d = A.shape
    return ((A.reshape(N * r, d) @ X) * B.reshape(N * r, d)).sum(1).reshape(N, r).sum(1) / np.sqrt(r)


def adj(res, A, B):                     # (1/N) sum_j res_j E_j
    if A.ndim == 2:
        return (A * res[:, None]).T @ B / len(res)
    N, r, d = A.shape
    return (A * res[:, None, None]).reshape(N * r, d).T @ B.reshape(N * r, d) / (N * np.sqrt(r))


def naive(y, A, B, s=None):
    return adj(y, A, B)


def ridge(y, A, B, s=None):
    """Minimum Frobenius norm interpolant: X = sum_j c_j a_j b_j' with K c = y, K_jk = <E_j, E_k>."""
    K = (A @ A.T) * (B @ B.T)
    c = np.linalg.solve(K + 1e-10 * np.trace(K) / len(y) * np.eye(len(y)), y)
    return (A * c[:, None]).T @ B


def prox_l1(Z, t):
    return np.sign(Z) * np.maximum(np.abs(Z) - t, 0)


def prox_nuc(Z, t):
    U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
    return (U * np.maximum(sv - t, 0)) @ Vt


def penalized(y, A, B, prox, lam0, decades, stages, iters, tol, record=None):
    """FISTA with backtracking for (1/2N)||y - A(X)||^2 + lam R(X); lam decreases from lam0 to 10^-decades lam0
    (warm starts). record(X) is called with the solution for each lam."""
    d = A.shape[-1]; X = np.zeros((d, d)); L = 1.0
    for lam in lam0 * np.logspace(0, -decades, stages):
        Y = X.copy(); t = 1.0
        for _ in range(iters):
            rY = fwd(Y, A, B) - y; fY = 0.5 * (rY ** 2).mean(); gY = adj(rY, A, B)
            while True:
                Xn = prox(Y - gY / L, lam / L); D = Xn - Y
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
        if record is not None:
            record(X)
    return X


def lasso(y, A, B, s=None):
    return penalized(y, A, B, prox_l1, np.abs(adj(y, A, B)).max(), decades=3, stages=8, iters=100, tol=1e-7)


def nuclear(y, A, B, s=None):
    return penalized(y, A, B, prox_nuc, np.linalg.norm(adj(y, A, B), 2), decades=6, stages=15, iters=40, tol=1e-9)


def rank(y, A, B, s, iters=300, tol=1e-11):
    """Alternating least squares for min sum_j (y_j - a_j' U V' b_j)^2; start: top-s right singular vectors of the
    naive estimate. Works on the factors only (d s numbers each)."""
    N, d = A.shape; ny = np.linalg.norm(y)
    V = np.linalg.svd(adj(y, A, B))[2][:s].T

    def solve(P, Q):                    # least squares for M in y_j = p_j' M q_j
        Phi = (P[:, :, None] * Q[:, None, :]).reshape(N, d * s)
        H = Phi.T @ Phi
        m = np.linalg.solve(H + 1e-12 * np.trace(H) / (d * s) * np.eye(d * s), Phi.T @ y)
        return m.reshape(d, s), np.linalg.norm(Phi @ m - y) / ny
    for _ in range(iters):
        U, _ = solve(A, B @ V); U, _ = np.linalg.qr(U)
        V, res = solve(B, A @ U)
        if res < tol:
            break
        X = U @ V.T; V, _ = np.linalg.qr(V)
    return U @ V.T if res < tol else X


EST = {"naive": naive, "ridge": ridge, "lasso": lasso, "nuclear": nuclear, "rank": rank}


def err(X, G):
    return float(((X - G) ** 2).sum() / (G ** 2).sum())


def D1(m, n):
    """N times the relative error of the naive estimate of an m x n matrix (rank-one probes)."""
    return (m + 2) * (n + 2) - 1


def evals_naive(D, N, factor=1e-3):
    """Function evaluations of naive ZO-SGD (best constant step) to reduce a quadratic by `factor`: exact value."""
    return float(2 * N * np.log(1 / factor) / -np.log(1 - 1 / (1 + D / N)))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "abcpr"
    try:
        out = json.load(open("results_square.json"))
    except FileNotFoundError:
        out = {}
    t0 = time.time()
    if "a" in part:
        rng = np.random.default_rng(1)
        d, s = 100, 3; dof = s * (2 * d - s); ident = 4 * s * (d - s)
        Ns = [250, 500, 750, 900, 1000, ident, 1300, 1500, 3 * dof, 2000, 2500, 3000, 4000]; reps = 5
        res = {"d": d, "s": s, "dof": dof, "ident": ident, "Ns": Ns, "reps": reps}
        all_err = {name: np.zeros((len(Ns), reps)) for name in EST}
        for i, N in enumerate(Ns):
            for rep in range(reps):
                G = low_rank(d, s); A, B = draw(d, N); y = fwd(G, A, B)
                for name in EST:
                    all_err[name][i, rep] = err(EST[name](y, A, B, s), G)
            print("a N=%d" % N, {name: "%.3g" % np.median(all_err[name][i]) for name in EST}, "%.0fs" % (time.time() - t0), flush=True)
        for name in EST:
            res[name] = np.median(all_err[name], 1).tolist(); res[name + "_max"] = all_err[name].max(1).tolist()
        res["naive_theory"] = [D1(d, d) / N for N in Ns]
        out["a"] = res; json.dump(out, open("results_square.json", "w"))
    if "b" in part:
        rng = np.random.default_rng(2)
        d, s, N = 100, 3, 2000; kap = 1 + D1(d, d) / N
        Wstar = low_rank(d, s) * 5; res = {"d": d, "s": s, "N": N, "kappa": kap}
        # step sizes: naive 1/kappa (the best constant step); ridge, nuclear, rank: 1 (= 1/L);
        # lasso: the best step at every iteration, computed with the true gradient (most favourable to it)
        for name, steps in (("naive", 90), ("ridge", 90), ("lasso", 90), ("nuclear", 2), ("rank", 2)):
            W = np.zeros((d, d)); curve = []; etas = []
            for t in range(steps + 1):
                G = W - Wstar; curve.append(float(0.5 * (G ** 2).sum()))
                A, B = draw(d, N); Gs = EST[name](fwd(G, A, B), A, B, s)
                eta = 1 / kap if name == "naive" else float((Gs * G).sum() / (Gs ** 2).sum()) if name == "lasso" else 1.0
                W = W - eta * Gs; etas.append(eta)
            res[name] = {"eta": float(np.mean(etas)), "curve": [c / curve[0] for c in curve]}
            print("b", name, "F/F0 after 1, 2, last step: %.3g %.3g %.3g; mean step %.3f" % (
                res[name]["curve"][1], res[name]["curve"][2], res[name]["curve"][-1], res[name]["eta"]), "%.0fs" % (time.time() - t0), flush=True)
        out["b"] = res; json.dump(out, open("results_square.json", "w"))
    if "c" in part:
        rng = np.random.default_rng(3)
        s = 3; ds = [40, 60, 80, 100, 140, 200]
        grid = {"nuclear": [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 5.0], "rank": [1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0]}
        res = {"s": s, "ds": ds, "grid": grid, "ident": [4 * s * (d - s) for d in ds], "dof": [s * (2 * d - s) for d in ds]}
        for name in grid:
            res[name + "_N"] = []; res[name + "_c"] = []
            for d in ds:
                dof = s * (2 * d - s); found = (None, None)
                for c in grid[name]:
                    N = int(round(c * dof)); worst = 0.0
                    for _ in range(3):
                        G = low_rank(d, s); A, B = draw(d, N); worst = max(worst, err(EST[name](fwd(G, A, B), A, B, s), G))
                    if worst <= 1e-3:
                        found = (N, c); break
                res[name + "_N"].append(found[0]); res[name + "_c"].append(found[1])
                print("c %s d=%d: N=%s (%s x s(2d-s)); 4s(d-s)=%d" % (name, d, found[0], found[1], 4 * s * (d - s)), "%.0fs" % (time.time() - t0), flush=True)
        for key in ("iso", "layer"):
            res["naive_%s_sim" % key] = []; res["naive_%s_theory" % key] = []
        for d in ds:
            N = d
            # same curvature in all directions: F = 1/2 ||W - W*||^2
            D = D1(d, d); Wstar = low_rank(d, s); W = np.zeros((d, d)); f0 = 0.5 * (Wstar ** 2).sum(); steps = 0
            while 0.5 * ((W - Wstar) ** 2).sum() > 1e-3 * f0:
                G = W - Wstar; A, B = draw(d, N); W = W - naive(fwd(G, A, B), A, B) / (1 + D / N); steps += 1
            res["naive_iso_sim"].append(2 * N * steps); res["naive_iso_theory"].append(evals_naive(D, N))
            # one layer, s examples: F = 1/2 ||(W - W*) X||^2, gradient (W - W*) X X'
            D = D1(d, s); X, _ = np.linalg.qr(rng.standard_normal((d, s))); P = X @ X.T
            Wstar = rng.standard_normal((d, d)); W = np.zeros((d, d)); f0 = 0.5 * ((Wstar @ X) ** 2).sum(); steps = 0
            while 0.5 * (((W - Wstar) @ X) ** 2).sum() > 1e-3 * f0:
                G = (W - Wstar) @ P; A, B = draw(d, N); W = W - naive(fwd(G, A, B), A, B) / (1 + D / N); steps += 1
            res["naive_layer_sim"].append(2 * N * steps); res["naive_layer_theory"].append(evals_naive(D, N))
            print("c naive d=%d: same curvature %d (exact %.0f); one layer %d (exact %.0f)" % (
                d, res["naive_iso_sim"][-1], res["naive_iso_theory"][-1], res["naive_layer_sim"][-1], res["naive_layer_theory"][-1]), "%.0fs" % (time.time() - t0), flush=True)
        # the gradient of the one-layer function at W0 is recovered like any other rank-s matrix (d = 100)
        d = 100; X, _ = np.linalg.qr(rng.standard_normal((d, s))); G = -rng.standard_normal((d, d)) @ X @ X.T
        res["layer_check"] = {}
        for name, N in (("nuclear", 3 * s * (2 * d - s)), ("rank", 4 * s * (d - s))):
            A, B = draw(d, N); res["layer_check"][name] = {"N": N, "err": err(EST[name](fwd(G, A, B), A, B, s), G)}
        print("c one-layer gradient, d=100:", res["layer_check"], flush=True)
        out["c"] = res; json.dump(out, open("results_square.json", "w"))
    if "p" in part:
        rng = np.random.default_rng(4)
        d, s = 100, 3; Ns = [1000, 2000, 4000]; reps = 3
        res = {"d": d, "s": s, "Ns": Ns, "reps": reps, "lam": np.logspace(0, -3, 8).tolist(), "lasso": []}
        for N in Ns:
            path = []
            for rep in range(reps):
                G = low_rank(d, s); A, B = draw(d, N); y = fwd(G, A, B); row = []
                penalized(y, A, B, prox_l1, np.abs(adj(y, A, B)).max(), decades=3, stages=8, iters=100, tol=1e-7,
                          record=lambda X: row.append(err(X, G)))
                path.append(row)
            res["lasso"].append(np.median(np.array(path), 0).tolist())
            print("p N=%d lasso error along the path:" % N, np.round(res["lasso"][-1], 3), "%.0fs" % (time.time() - t0), flush=True)
        out["p"] = res; json.dump(out, open("results_square.json", "w"))
    if "r" in part:
        rng = np.random.default_rng(5)
        d, s = 100, 3; Ns = [1500, 1773, 2000, 2500]; reps = 3
        res = {"d": d, "s": s, "Ns": Ns, "rs": [1, 2, 4], "reps": reps}
        for r in res["rs"]:
            e = np.zeros((len(Ns), reps))
            for i, N in enumerate(Ns):
                for rep in range(reps):
                    G = low_rank(d, s); A, B = draw(d, N, r)
                    e[i, rep] = err(nuclear(fwd(G, A, B), A, B), G)
            res["r%d" % r] = np.median(e, 1).tolist(); res["r%d_max" % r] = e.max(1).tolist()
            print("r r=%d nuclear-norm error, median of %d draws:" % (r, reps), np.array2string(np.median(e, 1), precision=2),
                  "%.0fs" % (time.time() - t0), flush=True)
        out["r"] = res; json.dump(out, open("results_square.json", "w"))
    print("done")
