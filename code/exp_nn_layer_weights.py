"""Experiment: which layer weights are best for descent? Network 64-512-512-10, three states along gradient descent.

For an update U(a) = (a_l * Ghat_l)_l with layer weights a, the best expected one-step decrease of a quadratic is
Delta(a) = (a.b)^2 / (2 a'Qa), with b_l = |G_l|^2 and Q_{lk} = E<Ghat_l, H_{lk} Ghat_k> (Proposition 8). We
(1) measure the curvature per layer, tr(H_ll), and the rank-one term chi_l = tr(H_ll K_{G_l}) of Proposition 5
    with Hessian-vector products (central differences of backpropagation gradients);
(2) predict Delta for plain ES (a = 1), the Bayes weights of Proposition 3 and the best layer weights (a = Q^{-1} b);
(3) simulate rank-one probes with exact slopes and measure, for the same weights and for the estimated block
    James-Stein weights, the moments E<g,U>, E<U,HU> and the decrease of the true loss on a grid of step sizes."""
import numpy as np, json, sys, time
import exp_nn

exp_nn.h = 512
X, y = exp_nn.data()
rng = np.random.default_rng(11)
NS = (64, 256, 1024, 16384)
GRID = np.array([0.125, 0.25, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 8.0])   # step sizes tried, relative to the predicted best one
METHODS = ("es", "bayes", "opt", "bjs")


def dot(A, B):
    return sum((a * b).sum() for a, b in zip(A, B))


def hvp(Ws, V):
    eps = 1e-3 * np.sqrt(dot(Ws, Ws) / dot(V, V))
    gp = exp_nn.grad([W + eps * v for W, v in zip(Ws, V)], X, y)
    gm = exp_nn.grad([W - eps * v for W, v in zip(Ws, V)], X, y)
    return [(a - b) / (2 * eps) for a, b in zip(gp, gm)]


def only(V, l):
    return [v if k == l else np.zeros_like(v) for k, v in enumerate(V)]


def K_op(G, Z):
    """K_G[Z] = G G'Z + Z G'G + G Z'G: the extra noise covariance of rank-one probes (Proposition 7)."""
    return G @ (G.T @ Z) + (Z @ G.T) @ G + G @ (Z.T @ G)


def block_curvature(Ws, U):
    """L x L matrix with entries <U_l, H_{lk} U_k>."""
    L = len(U); Q = np.zeros((L, L))
    for k in range(L):
        HU = hvp(Ws, only(U, k))
        for l in range(L):
            Q[l, k] = (U[l] * HU[l]).sum()
    return (Q + Q.T) / 2


def state(Ws, K=200):
    g = exp_nn.grad(Ws, X, y); L = len(g); f0 = float(exp_nn.loss(Ws, X, y))
    B = np.array([(G ** 2).sum() for G in g]); d = np.array([G.size for G in g]); g2 = B.sum()
    mn = np.array([G.shape[0] + G.shape[1] for G in g])
    Mg = block_curvature(Ws, g); h = Mg.sum()                      # h = <g, Hg>
    tr = np.zeros((L, K)); chi = np.zeros((L, K))
    for l in range(L):
        for k in range(K):
            Z = rng.standard_normal(g[l].shape)
            HZ = hvp(Ws, only([Z if j == l else G for j, G in enumerate(g)], l))[l]
            tr[l, k] = (Z * HZ).sum(); chi[l, k] = (HZ * K_op(g[l], Z)).sum()
    trl, chil = tr.mean(1), chi.mean(1)
    Dg = g2 ** 2 / (2 * h)                                         # quadratic best decrease along the exact gradient
    mult = np.array([0.25, 0.35, 0.5, 0.71, 1, 1.41, 2, 2.83, 4, 5.66, 8, 11.3, 16])
    gd_curve = [f0 - float(exp_nn.loss([W - m * (g2 / h) * G for W, G in zip(Ws, g)], X, y)) for m in mult]
    gd_true = max(gd_curve)
    out = {"loss": f0, "g2": float(g2), "gHg": float(h), "shares": (B / g2).tolist(), "d": d.tolist(),
           "trH": trl.tolist(), "trH_se": (tr.std(1) / np.sqrt(K)).tolist(), "chi": chil.tolist(), "chi_se": (chi.std(1) / np.sqrt(K)).tolist(),
           "Mg": Mg.tolist(), "T": float(trl.sum() * g2 / h), "S": float(chil.sum() / h),
           "S_bound_over_T": float(3 * max(np.linalg.norm(G, 2) ** 2 for G in g) / g2),
           "weight_threshold": (np.sqrt(2 * d) * g2 / B).tolist(),          # N above which a layer weight is learnable
           "Delta_g_quadratic": float(Dg), "Delta_g_true": float(gd_true), "Delta_g_true_at": float(mult[int(np.argmax(gd_curve))]), "N": {}}
    print("  loss %.4f  T %.1f  S %.2f  tr(H_ll)/d_l x 1e4: %s  true/quadratic decrease along g: %.3f (at %.2f x the quadratic step)" % (
        f0, out["T"], out["S"], np.round(1e4 * trl / d, 2), gd_true / Dg, out["Delta_g_true_at"]), flush=True)
    for N in NS:
        R = 240 if N <= 1024 else 60
        Q = (1 + 1 / N) * Mg + np.diag(g2 * trl + 2 * chil) / N    # rank-one probes: r = 1
        v = (d * g2 + (2 * mn + 3) * B) / N; w = B / (B + v)       # Bayes weights (rank-one noise energies)
        a_opt = np.linalg.solve(Q, B)
        has_opt = bool(np.linalg.eigvalsh(Q).min() > 0 and (a_opt > 0).all())
        weights = {"es": np.ones(L), "bayes": w}
        if has_opt:
            weights["opt"] = a_opt / a_opt.max()
        pred = {k: float((a @ B) ** 2 / (2 * a @ Q @ a) / Dg) for k, a in weights.items()}
        eta = {k: (a @ B) / (a @ Q @ a) for k, a in weights.items()}; eta["bjs"] = eta["bayes"]
        Qs = np.zeros((R, L, L)); As = np.zeros((R, L)); whs = np.zeros((R, L)); Bh = np.zeros((R, L))
        dec = {k: np.zeros((R, len(GRID))) for k in METHODS if k in eta}
        for r in range(R):
            A_ = [rng.standard_normal((N, G.shape[0])) for G in g]; B_ = [rng.standard_normal((N, G.shape[1])) for G in g]
            yv = sum(((A_[l] @ g[l]) * B_[l]).sum(1) for l in range(L))            # exact slopes, one shared scalar
            U = [(A_[l] * yv[:, None]).T @ B_[l] / N for l in range(L)]            # ES estimate, layer by layer
            noise = np.array([(yv ** 2 * (A_[l] ** 2).sum(1) * (B_[l] ** 2).sum(1)).sum() / N ** 2 for l in range(L)])
            U2 = np.array([(u ** 2).sum() for u in U]); Bh[r] = U2 - noise                 # estimate of the layer energies B_l
            whs[r] = np.maximum(0, 1 - noise / U2)                                         # block James-Stein weights
            Qs[r] = block_curvature(Ws, U); As[r] = [(g[l] * U[l]).sum() for l in range(L)]
            for k in dec:
                a = whs[r] if k == "bjs" else weights[k]
                for i, m in enumerate(GRID):
                    dec[k][r, i] = f0 - exp_nn.loss([W - m * eta[k] * a[l] * U[l] for l, W in enumerate(Ws)], X, y)
        Qm, Am = Qs.mean(0), As.mean(0)
        mom = {k: float((a @ Am) ** 2 / (2 * a @ Qm @ a) / Dg) for k, a in weights.items()}
        mom["bjs"] = float((whs * As).sum(1).mean() ** 2 / (2 * np.einsum("rl,rlk,rk->r", whs, Qs, whs).mean()) / Dg)
        true = {}; true_se = {}; true_at = {}
        for k in dec:
            i = dec[k].mean(0).argmax(); true_at[k] = float(GRID[i])
            true[k] = float(dec[k].mean(0)[i] / gd_true); true_se[k] = float(dec[k].std(0)[i] / np.sqrt(R) / gd_true)
        out["N"][str(N)] = {"R": R, "w_bayes": w.tolist(), "a_opt": weights["opt"].tolist() if has_opt else None,
                            "w_hat_mean": whs.mean(0).tolist(), "w_hat_std": whs.std(0).tolist(), "w_hat_zero": (whs == 0).mean(0).tolist(),
                            "Q_theory_diag": np.diag(Q).tolist(), "Q_mc_diag": np.diag(Qm).tolist(),
                            "Q_mc_diag_se": (Qs.std(0) / np.sqrt(R)).diagonal().tolist(), "predicted": pred, "moments": mom,
                            "true_loss": true, "true_loss_se": true_se, "true_loss_at": true_at,
                            "true_loss_curve": {k: (dec[k].mean(0) / gd_true).tolist() for k in dec},
                            "B_hat_rel_std": (Bh.std(0) / B).tolist(), "B_hat_rel_mean": (Bh.mean(0) / B).tolist()}
        print("  N=%6d  E<Ghat_l,H Ghat_l>: theory/simulation %s" % (N, np.round(np.diag(Q) / np.diag(Qm), 3)))
        print("     energy estimate: relative std %s (formula N_w/N: %s)" % (np.round(Bh.std(0) / B, 2), np.round(np.sqrt(2 * d) * g2 / B / N, 2)))
        print("     Bayes weights %s   estimated: mean %s, std %s   best layer weights %s" % (
            np.round(w, 4), np.round(whs.mean(0), 4), np.round(whs.std(0), 4), np.round(weights["opt"], 3) if has_opt else "n/a"))
        for k in METHODS:
            if k in true:
                print("     %-5s decrease / exact gradient: predicted %s   from moments %.3f   true loss %.3f +- %.3f (at %.2f x the reference step)" % (
                    k, ("%.3f" % pred[k]) if k in pred else "  -  ", mom[k], true[k], true_se[k], true_at[k]), flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time(); out = {}
    Ws = exp_nn.init(0)
    print("initialization", flush=True); out["init"] = state(Ws)
    json.dump(out, open("results_nn_layer_weights.json", "w"))
    for t in range(100):
        Ws = [W - 0.3 * G for W, G in zip(Ws, exp_nn.grad(Ws, X, y))]
        if t + 1 in (10, 100):
            print("after %d gradient steps (%.0f s)" % (t + 1, time.time() - t0), flush=True); out["gd%d" % (t + 1)] = state(Ws)
            json.dump(out, open("results_nn_layer_weights.json", "w"))
    print("done in %.0f s" % (time.time() - t0))
