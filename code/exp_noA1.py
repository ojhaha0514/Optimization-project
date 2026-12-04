"""Without A1: slopes by real central finite differences of a NON-quadratic loss (2 function evaluations each).
F(W) = (1/n) sum_i psi(||(W - W*) q_i||),  psi(t) = sqrt(1 + t^2) - 1: the pseudo-Huber loss of a linear layer against a
teacher W*, with orthonormal inputs q_i (n = d = 100). The update W* - W0 has rank s = 3 and the inputs span R^d, so the
gradient (1/n) R D Q' (R = (W - W*) Q, D = diag(1/sqrt(1 + ||r_i||^2))) has rank <= 3 along gradient descent, while the
curvature is in all directions. L = 1/n.
(s) relative error of the finite-difference slopes at W0 against sigma (N = 2000 probes);
(t) ZO-SGD, N = 2000 rank-one probes per step: nuclear-norm estimate (lambda -> 0) with exact slopes (A1) and with finite
    differences (sigma = 1e-3, 1e-2, 1e-1), step 1/L; naive estimate with finite differences (sigma = 1e-3), step
    1/(L kappa). Writes results_noA1.json."""
import json, time, numpy as np
import exp_square as ex

rng = np.random.default_rng(0); ex.rng = rng
d = n = 100; s = 3; N = 2000
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
U, _ = np.linalg.qr(rng.standard_normal((d, s))); V, _ = np.linalg.qr(rng.standard_normal((d, s)))
M0 = 40 * (U * np.array([1, .75, .5])) @ V.T          # W0 - W*
L = 1.0 / n; kappa = 1 + ex.D1(d, d) / N


def F(M):
    R = M @ Q
    return float(np.mean(np.sqrt(1 + (R ** 2).sum(0)) - 1))


def grad(M):
    R = M @ Q
    return (R / np.sqrt(1 + (R ** 2).sum(0))) @ Q.T / n


def slopes_fd(M, A, B, sig):
    """(F(W + sig E_j) - F(W - sig E_j)) / (2 sig) for E_j = a_j b_j', all j at once: the columns of (W +- sig E_j) Q
    are r_i +- sig (b_j' q_i) a_j."""
    R = M @ Q; nr = (R ** 2).sum(0); P = A @ R; C = B @ Q; na = (A ** 2).sum(1)[:, None]
    Fp = np.mean(np.sqrt(1 + nr + 2 * sig * C * P + sig ** 2 * C ** 2 * na) - 1, 1)
    Fm = np.mean(np.sqrt(1 + nr - 2 * sig * C * P + sig ** 2 * C ** 2 * na) - 1, 1)
    return (Fp - Fm) / (2 * sig)


def nuclear(y, A, B):
    return ex.penalized(y, A, B, ex.prox_nuc, np.linalg.norm(ex.adj(y, A, B), 2), decades=6, stages=15, iters=40, tol=1e-9)


def run(est, eta, steps, target=1e-6):
    M = M0.copy(); F0 = F(M0); curve = [1.0]; errs = []
    for _ in range(steps):
        G = grad(M); Gt = est(M, G)
        errs.append(float(np.linalg.norm(Gt - G) ** 2 / np.linalg.norm(G) ** 2))
        M = M - eta * Gt; curve.append(F(M) / F0)
        if curve[-1] <= target:
            break
    return {"eta": eta, "evals": [2 * N * t for t in range(len(curve))], "F": curve, "est_err": errs}


if __name__ == "__main__":
    t0 = time.time(); out = {"d": d, "s": s, "N": N, "kappa": kappa, "F0": F(M0)}
    # sanity check: the vectorized evaluation equals F itself
    A, B = ex.draw(d, 5); sig = 1e-2
    direct = [(F(M0 + sig * np.outer(A[j], B[j])) - F(M0 - sig * np.outer(A[j], B[j]))) / (2 * sig) for j in range(5)]
    assert np.allclose(direct, slopes_fd(M0, A, B, sig), rtol=1e-10, atol=1e-12)
    G = grad(M0); A, B = ex.draw(d, N); y0 = ex.fwd(G, A, B); sigmas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    out["slope_error"] = {"sigma": sigmas, "rel_err": [float(np.linalg.norm(slopes_fd(M0, A, B, sg) - y0) / np.linalg.norm(y0)) for sg in sigmas]}
    print("slope error:", ["%.1e" % e for e in out["slope_error"]["rel_err"]], flush=True)

    def est_nuc(sig):
        def f(M, G):
            A, B = ex.draw(d, N)
            return nuclear(ex.fwd(G, A, B) if sig is None else slopes_fd(M, A, B, sig), A, B)
        return f

    def est_naive(sig):
        def f(M, G):
            A, B = ex.draw(d, N)
            return ex.adj(slopes_fd(M, A, B, sig), A, B)
        return f
    runs = {"gd": run(lambda M, G: G, 1 / L, 60), "nuclear_exact": run(est_nuc(None), 1 / L, 30)}
    for sig in (1e-3, 1e-2, 1e-1):
        runs["nuclear_fd_%g" % sig] = run(est_nuc(sig), 1 / L, 30)
    runs["naive_fd_0.001"] = run(est_naive(1e-3), 1 / (L * kappa), 600)
    for k, v in runs.items():
        Fc = np.array(v["F"]); hit = lambda e: int(2 * N * np.argmax(Fc <= e)) if (Fc <= e).any() else None
        print("%-18s steps %3d  last F/F0 %.1e  evaluations to 1e-3: %s, to 1e-6: %s" % (k, len(Fc) - 1, Fc[-1], hit(1e-3), hit(1e-6)), flush=True)
    out["runs"] = runs
    json.dump(out, open("results_noA1.json", "w"))
    print("done %.0fs" % (time.time() - t0))
