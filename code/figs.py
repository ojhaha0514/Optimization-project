"""Make the figures of the report from the results files.  Usage: python3 figs.py [1] [2] [3] [A]
Names: singular-value shrinkage = spectral step of Algorithm 1; Algorithm 1 = both steps (spectral step +
James-Stein weight for the rest); oracle = projection on the true singular vectors of G.
Colors: validated categorical palette (blue, orange, aqua for the estimators; green, violet, red for the
probe types), a blue-gray-red diverging map for the heatmaps, gray ink for references."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # ES estimate, shrinkage, recovery [3]
GREEN, VIOLET, RED = "#008a17", "#6a4ce2", "#ec4647"      # dense, rank-4, rank-1 probes
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4.6,
    "legend.frameon": False, "pdf.fonttype": 42, "axes.titlepad": 5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 0, "ytick.minor.size": 0, "axes.axisbelow": True})
MK = dict(markeredgecolor="white", markeredgewidth=0.5)   # white ring around markers
which = sys.argv[1:] or ["1", "2", "3", "A", "P"]


def title(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


if "1" in which:   # ------------------------------------------------------------- Figure 1: the idea
    z = np.load("results_illustration.npz"); zj = json.load(open("results_illustration.json"))
    G, Gh, S = (z[k].astype(float) for k in ("G", "Gh", "S"))
    e0, e1 = zj["rank1"]["es_error"], zj["rank1"]["shrunk_error"]; m, n = G.shape
    sv = z["sv"] / float(z["edge"])
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
    vmax = np.abs(G).max()
    fig = plt.figure(figsize=(6.5, 1.40))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1.22, 1, 0.045], wspace=0.16, left=0.012, right=0.955, top=0.87, bottom=0.115)
    for k, (M, t, sub) in enumerate([(G, "(a) true gradient $G$", "rank 2, $400\\times400$"),
                                     (Gh, "(b) ZO estimate", "relative error %.1f" % e0), (None, "", ""),
                                     (S, "(d) after shrinkage", "relative error %.2f" % e1)]):
        if M is None:
            continue
        ax = fig.add_subplot(gs[k]); im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); title(ax, t); ax.set_xlabel(sub, labelpad=3, color=INK)
        for sp in ax.spines.values():
            sp.set_visible(True)
    cax = fig.add_subplot(gs[4]); cb = fig.colorbar(im, cax=cax, ticks=[-vmax, 0, vmax]); cb.ax.set_yticklabels(["$-$", "0", "$+$"])
    cb.outline.set_linewidth(0.4); cb.outline.set_edgecolor(AXIS); cb.ax.tick_params(length=0)
    ax = fig.add_subplot(gs[2]); pos = ax.get_position(); ax.set_position([pos.x0 + 0.043, pos.y0 + 0.085, pos.width - 0.058, pos.height - 0.085])
    idx = np.arange(1, len(sv) + 1); det = sv > 1
    ax.axhline(1, color=INK2, lw=0.8)
    ax.plot(idx[~det], sv[~det], "o", color="#9c9c9c", ms=2.6, markeredgewidth=0)
    ax.plot(idx[det], sv[det], "o", color=ORANGE, ms=5.2, **MK)
    ax.set_xscale("log"); ax.set_xlim(0.8, 500); ax.set_ylim(0, 1.12 * sv.max()); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("index $i$", labelpad=1); title(ax, "(c) singular values"); ax.title.set_position((-0.22, 1))
    ax.text(480, 1.04, "noise edge", ha="right", va="bottom", color=INK2, fontsize=6.8)
    ax.text(2.6, sv[1] + 0.03, "the two directions of $G$", ha="left", va="bottom", fontsize=6.8)
    ax.text(3.0, 0.42, "noise", ha="left", va="center", color=INK2, fontsize=6.8)
    fig.savefig("../report/long_version/fig_idea.pdf")
    print("fig 1: ES error %.2f, after shrinkage %.3f, top singular values / edge" % (e0, e1), np.round(sv[:4], 2))

if "2" in which:   # ------------------------------------------------------------- Figure 2: error against N, and the penalties
    r = json.load(open("results_risk.json")); Ns = np.array(r["Ns"]); d = r["m"] * r["n"]
    pen = json.load(open("results_penalties.json"))
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 1.42))
    a = ax[0]
    s_, mn_ = len(r["sv"]), r["m"] + r["n"]
    a.loglog(Ns, (d + 1) / Ns, "-", color=BLUE, lw=1.1); a.loglog(Ns, r["dense"]["es"], "o", color=BLUE, **MK)
    a.loglog(Ns, s_ * mn_ / Ns, "--", color=INK2, lw=0.8); a.loglog(Ns, (s_ + 1) / Ns, ":", color=INK2, lw=1.0)
    a.loglog(Ns, r["pred"], "-", color=ORANGE, lw=1.1); a.loglog(Ns, r["dense"]["opt"], "o", color=ORANGE, **MK)
    for i, x in enumerate(r["Nstar"]):
        a.axvline(x, color=INK2, lw=0.7, ls=(0, (1, 2))); a.text(x * 1.08, 230, "$N^\\star_%d$" % (i + 1), fontsize=6.8, color=INK2, va="top")
    a.text(1500, 13, "ZO estimate", fontsize=6.8); a.text(66, 0.13, "one step", fontsize=6.8)
    a.text(1700, 0.9, "$s(m+n)/N$", fontsize=6.6, color=INK2, rotation=-12, rotation_mode="anchor")
    a.text(330, 4.0e-2, "oracle $(s+1)/N$", fontsize=6.6, color=INK2, rotation=-12, rotation_mode="anchor")
    a.set_ylim(3e-4, 300); a.set_ylabel("relative error"); title(a, "(a) theory check")
    for a, key, lab in [(ax[1], "A", "(b) exact slopes"), (ax[2], "A_noisy", "(c) noisy slopes")]:
        P = pen[key]; Np = np.array(P["Ns"]); g = lambda k: np.array([P["N"][str(N)][k] for N in Np])
        a.loglog(Np, g("ridge"), "-", color=INK2, lw=1.1, label="ridge")
        a.loglog(Np, g("lasso"), "-", color=VIOLET, lw=1.1, label="lasso")
        a.loglog(Np, g("soft"), "--", color=ORANGE, lw=1.1, label="nuclear, soft step")
        a.loglog(Np, g("ours"), "o-", color=ORANGE, lw=1.1, label="nuclear, one step (ours)", **MK)
        if key == "A":
            a.loglog(Np, np.maximum(g("full"), 1e-7), "s-", color=AQUA, lw=1.1, ms=3.6, label="nuclear, full solve", **MK)
            a.axvline(3 * P["dof"], color=INK2, lw=0.7, ls=(0, (1, 2))); a.text(3 * P["dof"] * 1.1, 1e-3, "$3\\times$dof", fontsize=6.6, color=INK2)
            a.set_ylim(1e-7, 2.5)
            a.legend(loc="lower left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.12, fontsize=6.0)
        else:
            a.loglog(Np, g("full"), "s-", color=AQUA, lw=1.1, ms=3.6, **MK)
            a.loglog(Np, g("full_best"), "s--", color=AQUA, lw=1.0, ms=3.2, **MK)
            a.text(5200, 3.2, "full solve,\n$\\lambda\\to0$", fontsize=6.4, color=AQUA, ha="center", linespacing=1.0)
            a.text(110, 0.13, "full solve,\nbest $\\lambda$ (dashed)", fontsize=6.4, color=AQUA, linespacing=1.0)
            a.set_ylim(0.08, 12)
        title(a, lab)
    for a in ax:
        a.set_xlabel("number of probes $N$", labelpad=1)
    fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig("../report/long_version/fig_risk.pdf")
    print("fig 2 written")

if "P" in which:   # ------------------------------------------------------------- appendix figure: probe types
    r = json.load(open("results_risk.json")); Ns = np.array(r["Ns"])
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 1.6))
    a = ax[0]
    for key, col, mk, lab in [("dense", GREEN, "o", "dense"), ("rank4", VIOLET, "^", "rank 4"), ("rank1", RED, "s", "rank 1")]:
        a.loglog(Ns, r[key]["flip"], mk + "-", color=col, lw=1.1, label=lab, **MK)
    a.legend(loc="lower left", title="probes", title_fontsize=7, handlelength=1.6, borderaxespad=0.2, labelspacing=0.2)
    a.set_ylim(0.03, 1.6); a.set_ylabel("relative error"); title(a, "(a) one step, measured threshold")
    a = ax[1]
    a.axhline(1, color=INK2, lw=0.8)
    for key, col, mk, lab in [("dense", GREEN, "o", "dense"), ("rank4", VIOLET, "^", "rank 4"), ("rank1", RED, "s", "rank 1")]:
        a.semilogx(Ns, r[key]["edge"], mk + "-", color=col, lw=1.1, label=lab, **MK)
    a.text(330, 1.78, "rank 1", fontsize=6.8); a.text(75, 1.52, "rank 4", fontsize=6.8); a.text(Ns[-1], 0.64, "dense", ha="right", fontsize=6.8)
    a.set_ylim(0.55, 2.7); a.set_ylabel("top singular value / edge"); title(a, "(b) size of the noise")
    for a in ax:
        a.set_xlabel("number of probes $N$", labelpad=1)
    fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig("../report/long_version/fig_probes.pdf")
    print("appendix probe figure written")

if "3" in which:   # ------------------------------------------------------------- Figure 3: a real gradient, and descent
    rg = json.load(open("results_real_gradient.json")); q = json.load(open("results_descent.json"))["isotropic"]
    qe = json.load(open("results_eb_descent.json"))["isotropic"]
    DASH = (0, (3, 1.5))
    fig, ax = plt.subplots(1, 4, figsize=(6.5, 1.47))
    a = ax[0]
    for key, col, lab in [("init", "#a6a6a6", "initialization"), ("gd10", "#7fb2ec", "after 10 steps"), ("gd100", "#1d5ea8", "after 100 steps")]:
        sv = np.array(rg[key]["matrices"][1]["sv"]); cum = np.cumsum(sv ** 2) / (sv ** 2).sum(); k = np.arange(1, len(sv) + 1)
        a.semilogx(k, cum, "-", color=col, lw=1.3, label=lab)
    a.axhline(0.9, color=INK2, lw=0.6, ls=(0, (1, 2))); a.text(300, 0.86, "90%", fontsize=6.6, color=INK2, ha="right", va="top")
    a.set_xlim(1, 512); a.set_ylim(0, 1.03); a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"])
    a.set_xlabel("number of directions $k$", labelpad=1); a.set_ylabel("share of $\\|G\\|^2$")
    a.legend(loc="lower right", handlelength=1.4, labelspacing=0.15, borderaxespad=0.1, fontsize=6.4)
    title(a, "(a) real gradient")
    a = ax[1]; Ns = np.array(rg["Ns"]); x = rg["gd100"]
    a.loglog(Ns, x["es_theory"], "-", color=BLUE, lw=1.1); a.loglog(Ns, x["es"], "o", color=BLUE, **MK)
    a.loglog(Ns, x["pred"], "-", color=ORANGE, lw=1.1); a.loglog(Ns, x["svs"], "s", color=ORANGE, ms=4.0, **MK)
    a.loglog(Ns, x["oracle"], "^", color=INK2, ms=4.2, **MK)
    pb = json.load(open("results_penalties.json")).get("B", {"N": {}})["N"]
    if pb:
        Nb = sorted(int(k) for k in pb)
        a.loglog(Nb, [pb[str(k)]["full"] for k in Nb], "s", color=AQUA, ms=4.0, **MK)
        a.text(Nb[-1] * 1.3, pb[str(Nb[-1])]["full"] * 0.55, "full\nsolve", fontsize=6.4, color=AQUA, va="top", linespacing=1.0)
    a.axvline(x["Nstar"][0], color=INK2, lw=0.7, ls=(0, (1, 2))); a.text(x["Nstar"][0] * 0.85, 2.5e-4, "$N^\\star_1$", fontsize=6.8, color=INK2, ha="right")
    a.text(2.6e4, 28, "ZO", fontsize=6.8); a.text(290, 2.4, "one step", fontsize=6.8); a.text(300, 2.0e-3, "oracle", fontsize=6.8, color=INK2)
    a.set_ylim(1e-4, 3e3); a.set_xlabel("number of probes $N$", labelpad=1); a.set_ylabel("relative error")
    title(a, "(b) regression")
    cv = json.load(open("results_convergence.json")); st = np.arange(cv["T"])
    SPLIT = "#6a4ce2"
    a = ax[2]
    a.semilogy(st, (1 - 1 / cv["kappa"]) ** st, ":", color=BLUE, lw=1.0)
    a.semilogy([0, 1, 1, 119], [1, 1, 1e-9, 1e-9], "-", color=INK2, lw=1.5)
    for key, col, ls, lw in [("zo", BLUE, "-", 1.5), ("one", ORANGE, "-", 1.5), ("alg1", ORANGE, DASH, 1.2), ("split", SPLIT, "-", 1.2)]:
        if key in cv:
            a.semilogy(st, np.maximum(np.array(cv[key]["curve"]), 1e-9), color=col, ls=ls, lw=lw)
    a.set_ylim(1e-6, 3); a.set_xlim(-3, 120); a.set_xlabel("step", labelpad=1); a.set_ylabel("$f-f^\\star$ (relative)")
    a.text(5, 2.2e-6, "exact\ngradient", fontsize=6.6, va="bottom", linespacing=1.0)
    a.text(118, 1.4e-2, "one-step", fontsize=6.6, ha="right", va="bottom", color=ORANGE)
    a.text(66, 3.5e-3, "ZO", fontsize=6.6, color=BLUE)
    a.text(118, 4e-6, "Alg. 1", fontsize=6.6, ha="right", color=ORANGE)
    a.text(96, 9e-4, "split", fontsize=6.6, color=SPLIT)
    title(a, "(c) convergence")
    a = ax[3]
    for key, col, mk, lab in [("zo", BLUE, "o", "ZO"), ("one", ORANGE, "s", "one-step"), ("alg1", ORANGE, "D", "Algorithm 1"), ("split", SPLIT, "^", "split")]:
        if key in cv:
            a.semilogy(cv[key]["t"], cv[key]["q"], mk + ("--" if key == "alg1" else "-"), color=col, lw=1.0, ms=3.2, label=lab, **MK)
    eps = 2 * (7 * 3 ** 2 + 1) / cv["N"]
    a.axhline(1 / ((1 + eps) * cv["kappa_half"]), color=SPLIT, lw=0.8, ls=(0, (1, 2)))
    a.text(118, 1 / ((1 + eps) * cv["kappa_half"]) * 0.62, "guarantee", fontsize=6.0, color=SPLIT, ha="right", va="top")
    a.set_ylim(2e-3, 1.2); a.set_xlim(-3, 122); a.set_xlabel("step", labelpad=1); a.set_ylabel("efficiency $q=a^2/b$")
    a.legend(loc="lower left", handlelength=1.6, labelspacing=0.12, borderaxespad=0.1, fontsize=6.0, ncol=1)
    title(a, "(d) efficiency")
    fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig("../report/long_version/fig_real.pdf")
    print("fig 3 written")

if "A" in which:   # ------------------------------------------------------------- appendix figure: decaying spectrum
    q = json.load(open("results_descent.json"))["decaying"]; qe = json.load(open("results_eb_descent.json"))["decaying"]
    fig, a = plt.subplots(figsize=(3.0, 1.9)); st = np.arange(120)
    for c, col, ls, lw, lab in [(q["gd"]["curve"], INK2, "-", 1.5, "exact gradient"), (q["es"]["curve"], BLUE, "-", 1.5, "ZO estimate"), (q["shrink"]["curve"], ORANGE, "-", 1.5, "one-step shrinkage"),
                                (qe["curve"], ORANGE, (0, (3, 1.5)), 1.2, "Algorithm 1")]:
        a.semilogy(st, c, color=col, ls=ls, lw=lw, label=lab)
    a.set_ylim(0.2, 1.1); a.set_yticks([0.2, 0.3, 0.5, 1.0]); a.set_yticklabels(["0.2", "0.3", "0.5", "1"]); a.set_xlabel("step", labelpad=1); a.set_ylabel("loss / initial loss")
    a.legend(loc="upper right", handlelength=1.8, labelspacing=0.2)
    fig.tight_layout(pad=0.3); fig.savefig("../report/long_version/fig_decaying.pdf")
    print("appendix figure written")
