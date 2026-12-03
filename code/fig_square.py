"""Figure and tables of the report from results_square.json (exp_square.py) and, for the table "beyond the
assumptions", results_penalties.json (exp_penalties.py). Writes ../report/fig_square.pdf, ../report/tab_sq_*.tex
and ../report/numbers.tex (the numbers quoted in the text)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results_square.json"))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm"})
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
# one fixed colour, marker and line style per estimator, in all panels
STYLE = {"nuclear": dict(color="#257de0", marker="o", ls="-", lw=1.8, label="nuclear norm"),
         "rank": dict(color="#f47230", marker="s", ls="--", lw=1.4, label=r"rank $\leq s$"),
         "naive": dict(color="#00b894", marker="^", ls="-", lw=1.4, label="naive (EGGROLL)"),
         "ridge": dict(color="#f2a600", marker="D", ls="-", lw=1.4, label="ridge"),
         "lasso": dict(color="#ee7fac", marker="v", ls="-", lw=1.4, label="lasso")}
ORDER = ["naive", "ridge", "lasso", "nuclear", "rank"]
FLOOR = 1e-12


def style(name, **kw):
    st = dict(STYLE[name]); st.update(markersize=4.2, markeredgecolor="white", markeredgewidth=0.5); st.update(kw)
    return st


fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1.12, 1, 1]})
for a in ax:
    a.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(length=2.5, width=0.5, colors=INK)

# (a) relative error against the number of probes
a = ax[0]; A = R["a"]; Ns = np.array(A["Ns"])
for name in ORDER:
    a.semilogy(Ns, np.maximum(A[name], FLOOR), **style(name))
for x, txt in ((A["ident"], r"$4s(d-s)$"), (3 * A["dof"], r"$3s(2d-s)$")):
    a.axvline(x, color=MUTED, lw=0.7, ls=":")
    a.text(x - 45, 3e-10, txt, rotation=90, color=MUTED, fontsize=7, va="bottom", ha="right")
a.set_ylim(FLOOR / 3, 3e2); a.set_xlim(0, 4150); a.set_yticks([1e-12, 1e-8, 1e-4, 1])
a.set_xlabel(r"number of probes $N$"); a.set_ylabel(r"relative error $\|\tilde G-G\|_F^2/\|G\|_F^2$")
a.set_title(r"(a) error of the estimate, $d=100$", loc="left", color=INK)

# (b) ZO-SGD on F = 1/2 ||W - W*||^2
a = ax[1]; B = R["b"]; per_step = 2 * B["N"] / 1e3
for name in ORDER:
    c = np.maximum(B[name]["curve"], FLOOR); x = per_step * np.arange(len(c))
    a.semilogy(x, c, **style(name, markevery=(1, 12) if len(c) > 5 else 1, markersize=3.6))
t = np.arange(len(B["naive"]["curve"]))
a.semilogy(per_step * t, (1 - 1 / B["kappa"]) ** t, color=INK, lw=0.7, ls=":")
a.text(per_step * 4.5, 3e-10, "nuclear norm, rank:\none step", color=INK, fontsize=7, ha="left", va="center")
a.set_ylim(FLOOR / 3, 3); a.set_xlim(-6, per_step * (len(t) - 1) * 1.02); a.set_yticks([1e-12, 1e-8, 1e-4, 1])
a.set_xlabel(r"function evaluations ($\times10^3$)"); a.set_ylabel(r"$F(W_t)/F(W_0)$")
a.set_title(r"(b) ZO-SGD, $d=100$, $N=2000$", loc="left", color=INK)

# (c) function evaluations to reduce F by 10^3, against d
a = ax[2]; C = R["c"]; ds = np.array(C["ds"]); s = C["s"]
a.loglog(ds, C["naive_iso_sim"], **style("naive", ls="none"))
a.loglog(ds, C["naive_iso_theory"], color=STYLE["naive"]["color"], lw=1.4)
a.loglog(ds, C["naive_layer_sim"], **style("naive", ls="none", markerfacecolor="white", markeredgecolor=STYLE["naive"]["color"], markeredgewidth=1.0))
a.loglog(ds, C["naive_layer_theory"], color=STYLE["naive"]["color"], lw=1.4, ls=(0, (4, 1.5)))
a.loglog(ds, 2 * np.array(C["nuclear_N"], float), **style("nuclear"))
a.loglog(ds, 2 * np.array(C["rank_N"], float), **style("rank"))
a.loglog(ds, 2 * np.array(C["ident"], float), color=INK, lw=0.7, ls=":")
a.text(38, 4.6e5, "naive, same curvature\nin all directions " + r"($\propto d^2$)", color=INK, fontsize=7, ha="left", va="center")
a.text(215, 3.3e4, "naive, one layer\n" + r"with $s$ examples ($\propto d$)", color=INK, fontsize=7, ha="right", va="center")
a.text(200, 2 * C["ident"][-1] * 0.50, r"$8s(d-s)$", color=INK, fontsize=7, ha="right", va="top")
a.set_xticks([40, 60, 100, 200]); a.set_xticklabels(["40", "60", "100", "200"]); a.minorticks_off()
a.set_xlim(36, 222); a.set_ylim(5e2, 1.2e6)
a.set_xlabel(r"dimension $d$"); a.set_ylabel(r"evaluations for $F\to10^{-3}F$")
a.set_title(r"(c) cost against $d$", loc="left", color=INK)

handles = [plt.Line2D([], [], **style(name)) for name in ORDER]
fig.legend(handles, [STYLE[n]["label"] for n in ORDER], loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.035), handlelength=2.6, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.9)
fig.savefig("../report/fig_square.pdf")
print("wrote ../report/fig_square.pdf")


# ---------------------------------------------------------------- tables of the appendix
def num(v):
    if v < 1e-20:
        return "0"
    if v < 1e-2:
        e = int(np.floor(np.log10(v))); m = int(round(v / 10.0 ** e))
        if m == 10:
            m, e = 1, e + 1
        return r"$10^{%d}$" % e if m == 1 else r"$%d\!\cdot\!10^{%d}$" % (m, e)
    return "%.2f" % v if v < 2 else "%.1f" % v if v < 9.95 else "%.0f" % v


def big(v):
    return "{:,}".format(int(round(v))).replace(",", "{,}")


A = R["a"]; NAMES = {"naive": "naive", "ridge": "ridge", "lasso": "lasso", "nuclear": "nuclear norm", "rank": "rank constraint"}
rows = ["$N$ & " + " & ".join(str(n) for n in A["Ns"]) + r"\\", r"\midrule"]
rows += ["%s & " % NAMES[n] + " & ".join(num(v) for v in A[n]) + r"\\" for n in ORDER]
open("../report/tab_sq_a.tex", "w").write("\n".join(rows) + "\n")

C = R["c"]; rows = []
for i, d in enumerate(C["ds"]):
    rows.append("%d & %d & %d & %d (%.4g) & %d (%.4g) & %s & %s & %s & %s\\\\" % (
        d, C["dof"][i], C["ident"][i], C["nuclear_N"][i], C["nuclear_c"][i], C["rank_N"][i], C["rank_c"][i],
        big(C["naive_iso_sim"][i]), big(C["naive_iso_theory"][i]), big(C["naive_layer_sim"][i]), big(C["naive_layer_theory"][i])))
open("../report/tab_sq_c.tex", "w").write("\n".join(rows) + "\n")

P = json.load(open("results_penalties.json")); Nn = ["1000", "2500", "4000", "10000"]; Nr = ["4096", "16384", "65536"]
rows = ["$N$ & " + " & ".join(Nn + Nr) + r"\\", r"\midrule"]
for key, lab in (("zo", "naive"), ("full", r"nuclear norm, $\lambda\downarrow0$"), ("full_best", r"nuclear norm, best $\lambda$")):
    rows.append(lab + " & " + " & ".join(num(P["A_noisy"]["N"][n][key]) for n in Nn) + " & "
                + " & ".join(("%.3f" % P["B"]["N"][n][key]) if P["B"]["N"][n][key] < 0.1 else num(P["B"]["N"][n][key]) for n in Nr) + r"\\")
open("../report/tab_sq_beyond.tex", "w").write("\n".join(rows) + "\n")
print("wrote ../report/tab_sq_a.tex, tab_sq_c.tex, tab_sq_beyond.tex")


# ---------------------------------------------------------------- numbers quoted in the text
def mth(v):
    return num(v).replace("$", "").replace(r"\!", "")


iN = {n: i for i, n in enumerate(A["Ns"])}
exact_from = min(n for n in A["Ns"] if all(A["rank_max"][iN[m]] < 1e-8 for m in A["Ns"] if m >= n))
B = R["b"]; naive_curve = np.array(B["naive"]["curve"]); lasso_curve = B["lasso"]["curve"]
macros = {
    "numAnaive": mth(A["naive"][iN[2000]]), "numAridge": mth(A["ridge"][iN[2000]]), "numAlasso": mth(A["lasso"][iN[2000]]),
    "numAnucK": mth(A["nuclear"][iN[1000]]), "numAnucT": mth(A["nuclear"][iN[3 * A["dof"]]]), "numArank": str(exact_from),
    "numBnuc": mth(B["nuclear"]["curve"][1]), "numBrank": mth(max(B["rank"]["curve"][1], 1e-30)),
    "numBnaive": big(2 * B["N"] * int(np.argmax(naive_curve <= 1e-3))),
    "numBlasso": "%.2f" % lasso_curve[-1] ** (1.0 / (len(lasso_curve) - 1)),
    "numCnaive": big(C["naive_iso_sim"][-1]), "numCnaivelayer": big(C["naive_layer_sim"][-1]),
    "numCnuc": big(2 * C["nuclear_N"][-1]), "numCrank": big(2 * C["rank_N"][-1]),
    "numCnuclo": "%g" % min(C["nuclear_c"]), "numCnuchi": "%g" % max(C["nuclear_c"]),
    "numCranklo": "%g" % min(C["rank_c"]), "numCrankhi": "%g" % max(C["rank_c"]),
}
if "p" in R:
    Pp = R["p"]
    macros["numPlasso"] = ", ".join("$%.2f$ at $N=%d$" % (min(path), n) for n, path in zip(Pp["Ns"], Pp["lasso"]))
rat = [n / k for n, k in zip(C["nuclear_N"], C["rank_N"])]     # probes: nuclear norm against rank constraint
macros["numRatlo"] = "%.1f" % min(rat); macros["numRathi"] = "%.1f" % max(rat)
if "r" in R:                                                       # probes of rank r = 1, 2, 4
    Rr = R["r"]
    rows = ["$N$ & " + " & ".join(str(n) for n in Rr["Ns"]) + r"\\", r"\midrule"]
    rows += ["$r=%d$ & " % k + " & ".join(num(v) for v in Rr["r%d" % k]) + r"\\" for k in Rr["rs"]]
    open("../report/tab_sq_r.tex", "w").write("\n".join(rows) + "\n")
open("../report/numbers.tex", "w").write("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in macros.items()))
print("wrote ../report/numbers.tex"); print(macros)
