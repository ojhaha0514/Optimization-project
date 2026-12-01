"""Write the bodies of the appendix tables (report/tab_*.tex) from the results files.
Names: 'singular-value shrinkage' = spectral step of Algorithm 1 (optimal shrinker [4] + empirical null);
'block James-Stein' = one James-Stein weight per layer (Proposition 3); 'Algorithm 1' = both steps."""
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
    open("../report/tab_%s.tex" % name, "w").write("\n".join(" & ".join(r) + r"\\" if r else r"\midrule" for r in rows) + "\n")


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
               ["plain ES, $(d+1)/N$"] + [f((d + 1) / Ns[i]) for i in idx]])
for k in ["rank1", "rank4"]:
    dev = np.abs(np.array(r[k]["null"]) / 1.1 - np.array(r[k]["edge"])) / np.array(r[k]["edge"])
    print("sign-flip estimate (before the factor 1.1) vs true noise edge,", k, ": largest relative deviation %.3f" % dev.max())

# Table: singular-value shrinkage vs recovery of [3]
r = json.load(open("results_recovery.json"))
write("recovery", [["$N$ / degrees of freedom"] + ["%.1f" % (N / r["dof"]) for N in r["Ns"]], [],
                   ["plain ES"] + [f(x) for x in r["rank1"]["es"]],
                   ["rank-1 probes: singular-value shrinkage"] + [f(x) for x in r["rank1"]["one"]],
                   ["rank-1 probes: recovery [3]"] + [f(x) for x in r["rank1"]["niht"]],
                   ["rank-8 probes: singular-value shrinkage"] + [f(x) for x in r["rank8"]["one"]],
                   ["rank-8 probes: recovery [3]"] + [f(x) for x in r["rank8"]["niht"]]])

# Table: the stall of singular-value shrinkage on the quadratic
t = json.load(open("results_descent.json"))["trace"]; sel = [0, 1, 2, 3, 4, 6, 8, 10]
write("stall", [["loss"] + ["%.2f" % t[i]["loss"] for i in sel], ["share of the top direction"] + ["%.2f" % t[i]["top_share"] for i in sel],
                ["directions kept"] + ["%d" % t[i]["kept"] for i in sel], ["relative error of the estimate"] + ["%.2f" % t[i]["error"] for i in sel]])

# Table: per-layer errors in the network (ES / singular-value shrinkage / Theorem 4)
w = json.load(open("results_nn_wide.json")); s = w["states"]["gd100"]
write("nn", [["%d ($%d\\times%d$)" % (l + 1, *L["shape"]), "%.0f" % L["Nstar"]] +
             ["%s / %.2f / %.2f" % (f(L["es"][k]), L["shrink"][k], L["pred"][k]) for k in range(len(w["Ns"]))] for l, L in enumerate(s["layers"])])

# Table: curvature of the network
c = json.load(open("results_nn_curvature.json"))
write("curv", [[lab, "%.3f" % c[k]["loss"], "%.0f" % c[k]["trH"], "%.2f" % c[k]["lam_max"], "%.3f" % c[k]["lam_g"], "%.0f" % c[k]["T"],
                "%.3f" % ((1 + c[k]["T"]) / 16384), ", ".join("%.0f" % L["Nstar"] for L in w["states"][k]["layers"])]
               for k, lab in [("init", "initialization"), ("gd10", "after 10 steps"), ("gd100", "after 100 steps")]])

# Table: direction (cosine) of each estimate in the network
r = json.load(open("results_nn_eb.json")); s = r["states"]["gd100"]
write("cos", [["ES (and scalar James--Stein)"] + ["%.2f" % v for v in s["cos"]["es"]],
              ["block James--Stein"] + ["%.2f" % v for v in s["cos"]["lw"]],
              ["\\quad prediction (Proposition~\\ref{prop:lw})"] + ["%.2f" % v for v in s["cos_lw_pred"]],
              ["singular-value shrinkage"] + ["%.2f" % v for v in s["cos"]["shrink"]],
              ["Algorithm 1"] + ["%.2f" % v for v in s["cos"]["eb"]], [],
              ["block James--Stein weights $\\hat w_l$"] + [", ".join("%.2f" % L["w_lw"][k] for L in s["layers"]) for k in range(len(r["Ns"]))],
              ["directions kept (spectral step)"] + [", ".join("%d" % L["k_det"][k] for L in s["layers"]) for k in range(len(r["Ns"]))]])
dev = max(abs(L["noise_ratio"][k] - 1) for st in r["states"].values() for L in st["layers"] for k in range(len(r["Ns"])))
print("noise-energy estimate / rank-one formula: largest deviation from 1 = %.3f" % dev)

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
rows += [["ES, $N=%d$" % N] + [c2(t.get("es|eta=%g|w=0|N=%d" % (e, N))) for e in etas] for N in (16384, 4096, 1024, 256, 64)]
rows += [[], ["singular-value shrinkage"] + [c2(t.get("two|eta=%g|w=0|N=16384" % e)) for e in etas],
         ["block James--Stein"] + [c2(te.get("lw|eta=%g" % e, {}).get("curve")) for e in etas],
         ["Algorithm 1"] + [c2(te.get("eb|eta=%g" % e, {}).get("curve")) for e in etas]]
write("train", rows)

# Table: training inside the window (small N, 3 seeds)
r = json.load(open("results_nn_eb_smallN.json")); rows = []
for N in (256, 64):
    for m, name in (("es", "ES"), ("lw", "block James--Stein")):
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

for n in ["flip", "recovery", "stall", "nn", "curv", "cos", "train", "smallN"]:
    print("---", n); print(open("../report/tab_%s.tex" % n).read())
