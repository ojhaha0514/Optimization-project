"""Figure of the experiment without A1 (exp_noA1.py -> results_noA1.json): ../slides/fig_noA1.pdf and .png, and
../report/fig_noA1.pdf with the numbers quoted in the report (../report/numbers_noA1.tex).
(a) relative error of the finite-difference slopes against sigma; (b) ZO-SGD, F(W_t)/F(W_0) against the number of
function evaluations (2N per step)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results_noA1.json"))
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm"})
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
NAIVE = "#00b894"                                       # as in Figure 1
BLUES = {"nuclear_exact": "#173f8a", "nuclear_fd_0.001": "#257de0", "nuclear_fd_0.01": "#5f9ee9", "nuclear_fd_0.1": "#94bdf0"}
SERIES = [  # key, label, color, marker, line style, line width, hollow marker
    ("nuclear_exact", "nuclear norm, exact slopes (A1)", BLUES["nuclear_exact"], "o", "-", 2.0, False),
    ("nuclear_fd_0.001", r"nuclear norm, $\sigma=10^{-3}$", BLUES["nuclear_fd_0.001"], "s", "--", 1.4, True),
    ("nuclear_fd_0.01", r"nuclear norm, $\sigma=10^{-2}$", BLUES["nuclear_fd_0.01"], "D", "-", 1.4, False),
    ("nuclear_fd_0.1", r"nuclear norm, $\sigma=10^{-1}$", BLUES["nuclear_fd_0.1"], "v", "-", 1.4, False),
    ("naive_fd_0.001", r"naive (EGGROLL), $\sigma=10^{-3}$", NAIVE, "^", "-", 1.4, False),
]
def draw(figsize, top, width_ratios, inside=False):
    """Both panels; the legend above them, or inside panel (b) (lower right). Returns the figure."""
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": width_ratios})
    for a in ax:
        a.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(length=2.5, width=0.5, colors=INK)
    # (a) finite-difference error of the slopes
    a = ax[0]; sg = np.array(S["sigma"]); e = np.array(S["rel_err"])
    a.loglog(sg, e[1] * (sg / sg[1]) ** 2, color=MUTED, lw=0.8, ls=":")
    a.loglog(sg, e, color=INK, marker="o", ms=4.5, lw=1.2, mec="white", mew=0.5)
    a.text(1.4e-3, 1.2e-3, r"$\propto\sigma^2$", color=MUTED, fontsize=8.5)
    a.set_xlabel(r"finite-difference step $\sigma$"); a.set_ylabel("relative error of the slopes")
    a.set_title("(a) slopes from finite differences", loc="left", color=INK)
    a.set_ylim(5e-8, 3); a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); a.minorticks_off()
    # (b) ZO-SGD on the non-quadratic loss
    a = ax[1]
    for key, lab, col, mk, ls, lw, hollow in SERIES:
        run = R["runs"][key]; x = np.array(run["evals"]) / 1e3; y = np.maximum(run["F"], 1e-12)
        every = 12 if len(x) > 40 else 1
        a.semilogy(x, y, color=col, ls=ls, lw=lw, marker=mk, ms=4 if not hollow else 4.6, markevery=every,
                   mfc="white" if hollow else col, mec=col if hollow else "white", mew=0.9 if hollow else 0.5, label=lab, zorder=3 if hollow else 2)
    a.set_xlabel(r"function evaluations ($\times10^3$)"); a.set_ylabel(r"$F(W_t)/F(W_0)$")
    a.set_title(r"(b) ZO-SGD, $d=100$, $N=2000$", loc="left", color=INK)
    a.set_ylim(1e-15 if inside else 1e-10, 3); a.set_xlim(-8, 480); a.set_yticks([1e-10, 1e-7, 1e-4, 1e-1])
    for key in ("nuclear_fd_0.01", "nuclear_fd_0.1"):
        run = R["runs"][key]
        a.text(run["evals"][-1] / 1e3 + 8, run["F"][-1], "floor", color=MUTED, fontsize=7.5, va="center")
    h, l = a.get_legend_handles_labels()
    if inside:
        a.legend(h, l, loc="lower right", frameon=False, handlelength=2.2, fontsize=7, labelspacing=0.25, borderaxespad=0.2)
    else:
        fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=1.2)
    return fig


S = R["slope_error"]
os.makedirs("../slides", exist_ok=True)
fig = draw((5.8, 3.05), 0.84, [0.8, 1.25])                # slides
fig.savefig("../slides/fig_noA1.pdf"); fig.savefig("../slides/fig_noA1.png", dpi=300); plt.close(fig)
fig = draw((6.5, 2.05), 1.0, [0.75, 1.3], inside=True)    # report (main text): wider and lower, legend inside
fig.savefig("../report/fig_noA1.pdf"); plt.close(fig)
print("wrote ../slides/fig_noA1.pdf, ../slides/fig_noA1.png, ../report/fig_noA1.pdf")

# numbers quoted in the report
import exp_noA1 as P


def sci(v):
    e = int(np.floor(np.log10(v))); m = int(round(v / 10.0 ** e))
    if m == 10:
        m, e = 1, e + 1
    return r"10^{%d}" % e if m == 1 else r"%d\cdot10^{%d}" % (m, e)


def evals(key, target):
    F = np.array(R["runs"][key]["F"]); return "{:,}".format(int(R["runs"][key]["evals"][int(np.argmax(F <= target))])).replace(",", "{,}")


g0 = float(np.linalg.norm(P.grad(P.M0))); sig = 1e-3; i = S["sigma"].index(sig)
tau = P.L * sig / 2 * P.d * (P.d + 2)                    # sqrt(E tau^2) of Theorem 2
macros = {"numFDslope": sci(S["rel_err"][i]),
          "numFDnucA": evals("nuclear_fd_0.001", 1e-3), "numFDnucB": evals("nuclear_fd_0.001", 1e-6),
          "numFDnaiveA": evals("naive_fd_0.001", 1e-3), "numFDnaiveB": evals("naive_fd_0.001", 1e-6),
          "numFDfloorA": sci(R["runs"]["nuclear_fd_0.01"]["F"][-1]), "numFDfloorB": sci(R["runs"]["nuclear_fd_0.1"]["F"][-1]),
          "numFDtau": sci(tau / (S["rel_err"][i] * g0)),
          "numFDfloorratio": "%.1f" % ((P.L * sig * P.d ** 2) ** 2 / g0 ** 2)}
open("../report/numbers_noA1.tex", "w").write("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in macros.items()))
print(macros)
