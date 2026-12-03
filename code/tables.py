"""Write the bodies of the appendix tables (report/tab_*.tex) from the results files.
Names: 'one-step shrinkage' = spectral step of Algorithm 1 (optimal shrinker [4] + empirical null);
'James-Stein per matrix' = one James-Stein weight for each weight matrix of the network (step 4 of Algorithm 1
with nothing detected); 'Algorithm 1' = both steps; 'oracle' = projection on the true singular vectors."""
import json, numpy as np


def f(x):
    if not np.isfinite(x):
        return "div."
    for lo, fmt in [(99.5, "%.0f"), (9.95, "%.1f"), (0.0995, "%.2f"), (0.00995, "%.3f"), (0.000995, "%.4f")]:
        if x >= lo:
            return fmt % x
    e = int(np.floor(np.log10(x)))
    return "$%.1f\\cdot10^{%d}$" % (x / 10 ** e, e)


def write(name, rows):
    open("../report/long_version/tab_%s.tex" % name, "w").write("\n".join(" & ".join(r) + r"\\" if r else r"\midrule" for r in rows) + "\n")


def is_stable(c):
    """No loss spike: finite, ends below the initial loss, never rises by more than a factor 2 between two
    recorded steps (every 2 steps). Same rule as figs.py."""
    c = np.array(c)
    return bool(np.isfinite(c).all() and c[-1] < c[0] and (c[1:] / c[:-1]).max() <= 2.0)


# Table: empirical null (theoretical edge vs sign flips), Figure 2 setting
r = json.load(open("results_risk.json")); Ns = r["Ns"]; d = r["m"] * r["n"]
idx = [Ns.index(N) for N in (60, 160, 400, 1000, 2500, 10000)]
write("flip", [["dense probes, theoretical edge"] + [f(r["dense"]["opt"][i]) for i in idx],
               ["dense probes, empirical null"] + [f(r["dense"]["flip"][i]) for i in idx],
               ["rank-4 probes, theoretical edge"] + [f(r["rank4"]["opt"][i]) for i in idx],
               ["rank-4 probes, empirical null"] + [f(r["rank4"]["flip"][i]) for i in idx],
               ["rank-1 probes, theoretical edge"] + [f(r["rank1"]["opt"][i]) for i in idx],
               ["rank-1 probes, empirical null"] + [f(r["rank1"]["flip"][i]) for i in idx], [],
               ["Theorem~\\ref{thm:risk} (dense probes)"] + [f(r["pred"][i]) for i in idx],
               ["ZO estimate, $(d+1)/N$"] + [f((d + 1) / Ns[i]) for i in idx]])
for k in ["rank1", "rank4"]:
    dev = np.abs(np.array(r[k]["null"]) / 1.1 - np.array(r[k]["edge"])) / np.array(r[k]["edge"])
    print("sign-flip estimate (before the factor 1.1) vs true noise edge,", k, ": largest relative deviation %.3f" % dev.max())

# Table: singular-value shrinkage vs recovery of [3]
r = json.load(open("results_recovery.json"))
write("recovery", [["$N$ / degrees of freedom"] + ["%.1f" % (N / r["dof"]) for N in r["Ns"]], [],
                   ["ZO estimate"] + [f(x) for x in r["rank1"]["es"]],
                   ["rank-1 probes: one-step shrinkage"] + [f(x) for x in r["rank1"]["one"]],
                   ["rank-1 probes: recovery [3]"] + [f(x) for x in r["rank1"]["niht"]],
                   ["rank-8 probes: one-step shrinkage"] + [f(x) for x in r["rank8"]["one"]],
                   ["rank-8 probes: recovery [3]"] + [f(x) for x in r["rank8"]["niht"]]])

# Table: the stall of singular-value shrinkage on the quadratic
t = json.load(open("results_descent.json"))["trace"]; sel = [0, 1, 2, 3, 4, 6, 8, 10]
write("stall", [["loss"] + ["%.2f" % t[i]["loss"] for i in sel], ["share of the top direction"] + ["%.2f" % t[i]["top_share"] for i in sel],
                ["directions kept"] + ["%d" % t[i]["kept"] for i in sel], ["relative error of the estimate"] + ["%.2f" % t[i]["error"] for i in sel]])

# Tables: a real gradient (hidden 512x512 matrix of the network), spectrum and regression errors
g = json.load(open("results_real_gradient.json")); NS = g["Ns"]; sel = [NS.index(N) for N in (1024, 4096, 16384, 65536, 262144)]
states = [("init", "initialization"), ("gd10", "after 10 steps"), ("gd100", "after 100 steps")]
rows = []
for k, lab in states:
    M = g[k]["matrices"][1]
    rows.append([lab, "%.3f" % g[k]["loss"]] + ["%.2f" % M["share_top"][str(q)] for q in (1, 5, 10, 20)] +
                ["%d / %d" % (M["rank90"], M["rank99"]), "%.1f" % M["stable_rank"], "%.0f" % g[k]["Nstar"][0]])
write("real_spec", rows)
rows = [["ZO estimate, $(d+1)/N$"] + [f(g["init"]["es_theory"][i]) for i in sel], []]
for k, lab in states:
    x = g[k]
    rows += [["\\multicolumn{6}{l}{\\emph{%s}}" % lab], ["\\quad one-step shrinkage"] + [f(x["svs"][i]) for i in sel],
             ["\\quad Algorithm 1"] + [f(x["alg1"][i]) for i in sel],
             ["\\quad Theorem~\\ref{thm:risk} (dense probes)"] + [f(x["pred"][i]) for i in sel],
             ["\\quad oracle (best $k$)"] + ["%s (%.0f)" % (f(x["oracle"][i]), x["oracle_k"][i]) for i in sel],
             ["\\quad directions kept"] + ["%.1f" % x["kept"][i] for i in sel]]
    if k != "gd100":
        rows.append([])
write("real_err", rows)
dev = max(abs(g[k]["es"][i] / g[k]["es_theory"][i] - 1) for k, _ in states for i in range(len(NS)))
print("real gradient: measured ES error / (d+1)/N, largest deviation from 1 = %.3f" % dev)

# Table: curvature of the network
c = json.load(open("results_nn_curvature.json")); w = json.load(open("results_nn_wide.json"))
write("curv", [[lab, "%.3f" % c[k]["loss"], "%.0f" % c[k]["trH"], "%.2f" % c[k]["lam_max"], "%.3f" % c[k]["lam_g"], "%.0f" % c[k]["T"],
                "%.3f" % ((1 + c[k]["T"]) / 16384), ", ".join("%.0f" % L["Nstar"] for L in w["states"][k]["layers"])]
               for k, lab in [("init", "initialization"), ("gd10", "after 10 steps"), ("gd100", "after 100 steps")]])

# Table: training (all methods, step-size grid, population-size sweep for ES)
t = json.load(open("results_nn_wide_train.json")); te = json.load(open("results_nn_eb_train.json"))
etas = (0.3, 0.6, 1.2, 2.4, 4.8, 9.6, 19.2)


def c2(cur):
    if cur is None:
        return "--"
    cur = np.array(cur); v = cur[25]
    if not np.isfinite(v) or v > cur[0]:
        return "div."
    spike = (cur[1:] / cur[:-1]).max() > 2.0
    return f(v) + ("$^\\dagger$" if spike else "")


rows = [["exact gradient"] + [c2(t.get("gd|eta=%g|w=0|N=16384" % e)) for e in etas], []]
rows += [["ZO estimate, $N=%d$" % N] + [c2(t.get("es|eta=%g|w=0|N=%d" % (e, N))) for e in etas] for N in (16384, 4096, 1024, 256, 64)]
rows += [[], ["one-step shrinkage"] + [c2(t.get("two|eta=%g|w=0|N=16384" % e)) for e in etas],
         ["James--Stein per matrix"] + [c2(te.get("lw|eta=%g" % e, {}).get("curve")) for e in etas],
         ["Algorithm 1"] + [c2(te.get("eb|eta=%g" % e, {}).get("curve")) for e in etas]]
write("train", rows)

# Table: training inside the window (small N, 3 seeds)
r = json.load(open("results_nn_eb_smallN.json")); rows = []
for N in (256, 64):
    for m, name in (("es", "ZO estimate"), ("lw", "James--Stein per matrix")):
        keys = [k for k in r if k.startswith("%s|N=%d|" % (m, N))]
        grid = sorted(float(k.split("=")[2]) for k in keys)
        best = None
        for k in keys:
            if all(is_stable(cv) for cv in r[k]):
                fin = np.array([cv[25] for cv in r[k]])
                if best is None or fin.mean() < best[1].mean():
                    best = (float(k.split("=")[2]), fin)
        rows.append(["%d" % N, name, "%g--%g" % (grid[0], grid[-1]), "%g" % best[0],
                     "%s\\ \\ [%s, %s]" % (f(best[1].mean()), f(best[1].min()), f(best[1].max()))])
write("smallN", rows)

for n in ["flip", "recovery", "stall", "real_spec", "real_err", "curv", "train", "smallN"]:
    print("---", n); print(open("../report/long_version/tab_%s.tex" % n).read())

# Tables: penalties (exp_penalties.py): one proximal step for ridge / lasso / nuclear norm, and the full solve
p = json.load(open("results_penalties.json"))
cols = (250, 640, 1000, 1600, 2500, 4000, 10000)
names = [("ridge", "ridge (data-driven weight)"), ("lasso", "lasso, one step"), ("soft", "nuclear norm, one soft step"),
         ("ours", "nuclear norm, one optimal step (ours)"), ("full", "nuclear norm, full solve ($\\lambda\\to0$)")]
rows = [["$N$ / free parameters"] + ["%.1f" % (N / p["A"]["dof"]) for N in cols], [], ["\\multicolumn{8}{l}{\\emph{exact slopes}}"]]
rows += [["\\quad " + lab] + [f(p["A"]["N"][str(N)][k]) for N in cols] for k, lab in names]
rows += [[], ["\\multicolumn{8}{l}{\\emph{noisy slopes}, $\\varepsilon_j\\sim N(0,\\|G\\|^2)$}"]]
rows += [["\\quad " + lab] + [f(p["A_noisy"]["N"][str(N)][k]) for N in cols] for k, lab in names]
rows += [["\\quad nuclear norm, full solve (best $\\lambda$)"] + [f(p["A_noisy"]["N"][str(N)]["full_best"]) for N in cols]]
write("pen", rows)
if "B" in p:
    B = p["B"]; Nb = [N for N in B["Ns"] if str(N) in B["N"]]
    rows = [[lab] + [f(B["N"][str(N)][k]) for N in Nb] for k, lab in [("zo", "ZO estimate")] + names]
    rows += [["rank of the full solve"] + ["%d" % B["N"][str(N)]["full_rank"] for N in Nb],
             ["time of the full solve (s)"] + ["%.0f" % B["N"][str(N)]["full_time"] for N in Nb]]
    write("pen_real", rows)
    print("--- pen_real"); print(open("../report/long_version/tab_pen_real.tex").read())
print("--- pen"); print(open("../report/long_version/tab_pen.tex").read())

# Table: convergence experiment (exp_convergence.py): efficiency q = a^2/b along the runs
cv = json.load(open("results_convergence.json"))
cols = [0, 5, 10, 20, 40, 80, 119]
rows = []
for key, lab in [("zo", "ZO estimate"), ("one", "one-step shrinkage"), ("alg1", "Algorithm 1"), ("split", "split (Proposition~\\ref{prop:split})")]:
    r = cv[key]; idx = [r["t"].index(t) for t in cols]
    st = ["--" if x is None else "%d" % x for x in r["steps"]]
    rows.append([lab, "%g" % round(r["eta"], 4)] + ["%.3f" % r["q"][i] for i in idx] + [st[0], st[1]])
write("conv", rows)
print("--- conv"); print(open("../report/long_version/tab_conv.tex").read())

# Table: rank-r probes, error of one-step shrinkage (measured threshold) against (s + 2/r)(m+n)/N (Proposition 3')
r = json.load(open("results_risk.json")); Ns = r["Ns"]; s_ = len(r["sv"]); mn = r["m"] + r["n"]
rows = []
for N in (1600, 2500, 4000, 6400, 10000):
    i = Ns.index(N)
    rows.append(["%d" % N] + ["%.3f & %.3f" % (r[k]["flip"][i], (s_ + c) * mn / N) for k, c in (("dense", 0.0), ("rank4", 0.5), ("rank1", 2.0))])
write("rankr", rows)
print("--- rankr"); print(open("../report/long_version/tab_rankr.tex").read())
