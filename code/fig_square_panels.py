"""The three panels of Figure 1 as separate figures for the slides (same data, colors and markers as fig_square.py),
plus the legend as a strip: ../slides/fig1_recovery, fig1_training, fig1_cost, fig1_legend (.png and .pdf)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results_square.json"))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm"})
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
STYLE = {"nuclear": dict(color="#257de0", marker="o", ls="-", lw=1.8, label="nuclear norm"),
         "rank": dict(color="#f47230", marker="s", ls="--", lw=1.4, label=r"rank $\leq s$"),
         "naive": dict(color="#00b894", marker="^", ls="-", lw=1.4, label="naive (EGGROLL)"),
         "ridge": dict(color="#f2a600", marker="D", ls="-", lw=1.4, label="ridge"),
         "lasso": dict(color="#ee7fac", marker="v", ls="-", lw=1.4, label="lasso")}
ORDER = ["naive", "ridge", "lasso", "nuclear", "rank"]
FLOOR = 1e-12
OUT = "../slides"; os.makedirs(OUT, exist_ok=True)


def style(name, **kw):
    st = dict(STYLE[name]); st.update(markersize=4.2, markeredgecolor="white", markeredgewidth=0.5); st.update(kw)
    return st


def axes(size=(2.75, 2.6)):
    fig, a = plt.subplots(figsize=size)
    a.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(length=2.5, width=0.5, colors=INK)
    return fig, a


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig("%s/%s.pdf" % (OUT, name)); fig.savefig("%s/%s.png" % (OUT, name), dpi=300)
    plt.close(fig)


# recovery: relative error against the number of probes
fig, a = axes(); A = R["a"]; Ns = np.array(A["Ns"])
for name in ORDER:
    a.semilogy(Ns, np.maximum(A[name], FLOOR), **style(name))
for x, txt in ((A["ident"], r"$4s(d-s)$"), (3 * A["dof"], r"$3s(2d-s)$")):
    a.axvline(x, color=MUTED, lw=0.7, ls=":")
    a.text(x - 45, 3e-10, txt, rotation=90, color=MUTED, fontsize=7, va="bottom", ha="right")
a.set_ylim(FLOOR / 3, 3e2); a.set_xlim(0, 4150); a.set_yticks([1e-12, 1e-8, 1e-4, 1])
a.set_xlabel(r"number of probes $N$"); a.set_ylabel(r"relative error $\|\tilde G-G\|_F^2/\|G\|_F^2$")
save(fig, "fig1_recovery")

# training: ZO-SGD on F = 1/2 ||W - W*||^2
fig, a = axes(); B = R["b"]; per_step = 2 * B["N"] / 1e3
for name in ORDER:
    c = np.maximum(B[name]["curve"], FLOOR); x = per_step * np.arange(len(c))
    a.semilogy(x, c, **style(name, markevery=(1, 12) if len(c) > 5 else 1, markersize=3.8))
t = np.arange(len(B["naive"]["curve"]))
a.semilogy(per_step * t, (1 - 1 / B["kappa"]) ** t, color=INK, lw=0.7, ls=":")
a.text(per_step * 50, 3 * (1 - 1 / B["kappa"]) ** 50, r"$(1-1/\kappa)^t$", color=INK, fontsize=7.5, ha="left", va="bottom")
a.text(per_step * 4.5, 3e-10, "nuclear norm, rank:\none step", color=INK, fontsize=7.5, ha="left", va="center")
a.set_ylim(FLOOR / 3, 3); a.set_xlim(-6, per_step * (len(t) - 1) * 1.02); a.set_yticks([1e-12, 1e-8, 1e-4, 1])
a.set_xlabel(r"function evaluations ($\times10^3$)"); a.set_ylabel(r"$F(W_t)/F(W_0)$")
save(fig, "fig1_training")

# cost: function evaluations to reduce F by 10^3, against d
fig, a = axes((2.6, 2.6)); C = R["c"]; ds = np.array(C["ds"])
a.loglog(ds, C["naive_iso_sim"], **style("naive", ls="none"))
a.loglog(ds, C["naive_iso_theory"], color=STYLE["naive"]["color"], lw=1.4)
a.loglog(ds, C["naive_layer_sim"], **style("naive", ls="none", markerfacecolor="white",
                                           markeredgecolor=STYLE["naive"]["color"], markeredgewidth=1.0))
a.loglog(ds, C["naive_layer_theory"], color=STYLE["naive"]["color"], lw=1.4, ls=(0, (4, 1.5)))
a.loglog(ds, 2 * np.array(C["nuclear_N"], float), **style("nuclear"))
a.loglog(ds, 2 * np.array(C["rank_N"], float), **style("rank"))
a.loglog(ds, 2 * np.array(C["ident"], float), color=INK, lw=0.7, ls=":")
a.text(38, 4.6e5, "naive, same curvature\nin all directions " + r"($\propto d^2$)", color=INK, fontsize=7, ha="left", va="center")
a.text(215, 3.6e4, "naive, one layer with\n" + r"$s$ examples ($\propto d$)", color=INK, fontsize=7, ha="right", va="center")
a.text(205, 2 * C["ident"][-1] * 0.5, r"$8s(d-s)$", color=INK, fontsize=7, ha="right", va="top")
a.set_xticks([40, 60, 100, 200]); a.set_xticklabels(["40", "60", "100", "200"]); a.minorticks_off()
a.set_xlim(36, 222); a.set_ylim(5e2, 1.2e6)
a.set_xlabel(r"dimension $d$"); a.set_ylabel(r"evaluations to reach $F\leq10^{-3}F(W_0)$")
save(fig, "fig1_cost")

# legend strip (same order and look as Figure 1)
fig = plt.figure(figsize=(7.0, 0.5))
handles = [plt.Line2D([], [], **style(name)) for name in ORDER]
fig.legend(handles, [STYLE[n]["label"] for n in ORDER], loc="center", ncol=5, frameon=False,
           handlelength=2.6, columnspacing=1.8)
fig.savefig("%s/fig1_legend.pdf" % OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig("%s/fig1_legend.png" % OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", ", ".join("%s/%s.{png,pdf}" % (OUT, n) for n in ("fig1_recovery", "fig1_training", "fig1_cost", "fig1_legend")))
