"""Write the bodies of the appendix tables (report/tab_*.tex) from the results files."""
import json, numpy as np


def f(x):
    if not np.isfinite(x):
        return "diverged"
    for lo, fmt in [(99.5, "%.0f"), (9.95, "%.1f"), (0.0995, "%.2f"), (0.00995, "%.3f"), (0.000995, "%.4f")]:
        if x >= lo:
            return fmt % x
    e = int(np.floor(np.log10(x)))
    return "$%.1f\\cdot10^{%d}$" % (x / 10 ** e, e)


def write(name, rows):
    open("../report/tab_%s.tex" % name, "w").write("\n".join(" & ".join(r) + r"\\" if r else r"\midrule" for r in rows) + "\n")


r = json.load(open("results_risk.json")); Ns = r["Ns"]; d = r["m"] * r["n"]
idx = [Ns.index(N) for N in (60, 160, 400, 1000, 2500, 10000)]
write("flip", [["dense probes, no calibration"] + [f(r["dense"]["opt"][i]) for i in idx],
               ["dense probes, calibrated"] + [f(r["dense"]["flip"][i]) for i in idx],
               ["rank-4 probes, no calibration"] + [f(r["rank4"]["opt"][i]) for i in idx],
               ["rank-4 probes, calibrated"] + [f(r["rank4"]["flip"][i]) for i in idx],
               ["rank-1 probes, no calibration"] + [f(r["rank1"]["opt"][i]) for i in idx],
               ["rank-1 probes, calibrated"] + [f(r["rank1"]["flip"][i]) for i in idx], [],
               ["Theorem 3 (dense probes)"] + [f(r["pred"][i]) for i in idx],
               ["plain ES, $(d+1)/N$"] + [f((d + 1) / Ns[i]) for i in idx]])

r = json.load(open("results_recovery.json"))
write("recovery", [["$N$ / degrees of freedom"] + ["%.1f" % (N / r["dof"]) for N in r["Ns"]], [],
                   ["plain ES"] + [f(x) for x in r["rank1"]["es"]],
                   ["rank-1 probes: Algorithm 1"] + [f(x) for x in r["rank1"]["one"]],
                   ["rank-1 probes: recovery [3]"] + [f(x) for x in r["rank1"]["niht"]],
                   ["rank-8 probes: Algorithm 1"] + [f(x) for x in r["rank8"]["one"]],
                   ["rank-8 probes: recovery [3]"] + [f(x) for x in r["rank8"]["niht"]]])

t = json.load(open("results_descent.json"))["trace"]; sel = [0, 1, 2, 3, 4, 6, 8, 10]
write("stall", [["loss"] + ["%.2f" % t[i]["loss"] for i in sel], ["share of the top direction"] + ["%.2f" % t[i]["top_share"] for i in sel],
                ["directions kept"] + ["%d" % t[i]["kept"] for i in sel], ["relative error of the estimate"] + ["%.2f" % t[i]["error"] for i in sel]])

w = json.load(open("results_nn_wide.json")); s = w["states"]["gd100"]
write("nn", [["%d ($%d\\times%d$)" % (l + 1, *L["shape"]), "%.0f" % L["Nstar"]] +
             ["%s / %.2f / %.2f" % (f(L["es"][k]), L["shrink"][k], L["pred"][k]) for k in range(len(w["Ns"]))] for l, L in enumerate(s["layers"])])

c = json.load(open("results_nn_curvature.json")); w = json.load(open("results_nn_wide.json"))
write("curv", [[lab, "%.3f" % c[k]["loss"], "%.0f" % c[k]["trH"], "%.2f" % c[k]["lam_max"], "%.3f" % c[k]["lam_g"], "%.0f" % c[k]["T"],
                "%.3f" % ((1 + c[k]["T"]) / 16384), ", ".join("%.0f" % L["Nstar"] for L in w["states"][k]["layers"])]
               for k, lab in [("init", "initialization"), ("gd10", "after 10 steps"), ("gd100", "after 100 steps")]])

t = json.load(open("results_nn_wide_train.json"))


def cell(key):
    cur = np.array(t[key]); v = cur[25]
    if not np.isfinite(v) or v > cur[0]:
        return "diverged"
    return f(v) + ("$^\\dagger$" if cur[5:].max() > 0.5 else "")


rows = [["exact gradient"] + [cell("gd|eta=%g|w=0|N=16384" % e) for e in (0.3, 0.6, 1.2)], []]
rows += [["ES, $N=%d$" % N] + [cell("es|eta=%g|w=0|N=%d" % (e, N)) for e in (0.3, 0.6, 1.2)] for N in (16384, 4096, 1024, 256, 64)]
rows += [[], ["two-level shrinkage ($w=1$), $N=16384$"] + [cell("two|eta=%g|w=1|N=16384" % e) for e in (0.3, 0.6, 1.2)],
         ["shrinkage only ($w=0$), $N=16384$"] + [cell("two|eta=%g|w=0|N=16384" % e) for e in (0.3, 0.6, 1.2)]]
write("train", rows)
r = json.load(open("results_risk.json"))
for k in ["rank1", "rank4"]:
    dev = np.abs(np.array(r[k]["null"]) / 1.1 - np.array(r[k]["edge"])) / np.array(r[k]["edge"])
    print("sign-flip estimate (before the factor 1.1) against the true noise edge,", k, ": largest relative deviation %.3f" % dev.max())
for n in ["flip", "recovery", "stall", "nn", "curv", "train"]:
    print("---", n); print(open("../report/tab_%s.tex" % n).read())

# ============================================================== report v2 (empirical Bayes)
import os
if os.path.exists("results_nn_eb.json"):
    r = json.load(open("results_nn_eb.json")); s = r["states"]["gd100"]
    rows = [["ES (and isotropic EB)"] + ["%.2f" % v for v in s["cos"]["es"]],
            ["layer-wise EB"] + ["%.2f" % v for v in s["cos"]["lw"]],
            ["\\quad prediction (Proposition~\\ref{prop:lw})"] + ["%.2f" % v for v in s["cos_lw_pred"]],
            ["spectral EB"] + ["%.2f" % v for v in s["cos"]["shrink"]],
            ["spectral + bulk EB"] + ["%.2f" % v for v in s["cos"]["eb"]], [],
            ["layer-wise weights $\\hat w_1,\\hat w_2,\\hat w_3$"] + [", ".join("%.2f" % L["w_lw"][k] for L in s["layers"]) for k in range(len(r["Ns"]))],
            ["directions kept by spectral EB"] + [", ".join("%d" % L["k_det"][k] for L in s["layers"]) for k in range(len(r["Ns"]))]]
    write("eb_cos", rows)
    dev = max(abs(L["noise_ratio"][k] - 1) for st in r["states"].values() for L in st["layers"] for k in range(len(r["Ns"])))
    print("noise-energy estimate / rank-one formula: largest deviation from 1 = %.3f" % dev)
if os.path.exists("results_nn_eb_train.json"):
    t = json.load(open("results_nn_wide_train.json")); te = json.load(open("results_nn_eb_train.json"))
    etas = (0.6, 1.2, 2.4, 4.8, 9.6, 19.2)

    def c2(cur):
        if cur is None:
            return "--"
        cur = np.array(cur); v = cur[25]
        if not np.isfinite(v) or v > cur[0]:
            return "div."
        spike = np.isfinite(cur).all() and (cur[1:] / cur[:-1]).max() > 2.0
        return f(v) + ("$^\\dagger$" if spike else "")
    rows = [["exact gradient"] + [c2(t.get("gd|eta=%g|w=0|N=16384" % e)) for e in etas],
            ["ES"] + [c2(t.get("es|eta=%g|w=0|N=16384" % e)) for e in etas],
            ["spectral EB"] + [c2(t.get("two|eta=%g|w=0|N=16384" % e)) for e in etas],
            ["layer-wise EB"] + [c2(te.get("lw|eta=%g" % e, {}).get("curve")) for e in etas],
            ["spectral + bulk EB"] + [c2(te.get("eb|eta=%g" % e, {}).get("curve")) for e in etas]]
    write("eb_train", rows)
    print(open("../report/tab_eb_train.tex").read())

# v2 copies of the shared tables, with the v2 names (spectral EB) and label-based theorem numbers
for name, subs in [("flip", [("Theorem 3 (dense probes)", "Theorem~\\ref{thm:risk} (dense probes)")]),
                   ("recovery", [("Algorithm 1", "spectral EB")]), ("stall", []), ("nn", []), ("curv", [])]:
    txt = open("../report/tab_%s.tex" % name).read()
    for a, b in subs:
        assert a in txt, (name, a)
        txt = txt.replace(a, b)
    open("../report/tab_%s_v2.tex" % name, "w").write(txt)

if os.path.exists("results_nn_eb_smallN.json"):
    r = json.load(open("results_nn_eb_smallN.json"))
    src = open("figs.py").read(); ns = {"np": np}
    exec(src[src.index("def is_stable"):src.index("def best_stable")], ns)
    rows = []
    for N in (256, 64):
        for m, name in (("es", "ES"), ("lw", "layer-wise EB")):
            keys = [k for k in r if k.startswith("%s|N=%d|" % (m, N))]
            etas = sorted(float(k.split("=")[2]) for k in keys)
            best = None
            for k in keys:
                if all(ns["is_stable"](c) for c in r[k]):
                    fin = np.array([c[25] for c in r[k]])
                    if best is None or fin.mean() < best[1].mean():
                        best = (float(k.split("=")[2]), fin)
            rows.append(["%d" % N, name, "%g--%g" % (etas[0], etas[-1]), "%g" % best[0],
                         "%s\\ \\ [%s, %s]" % (f(best[1].mean()), f(best[1].min()), f(best[1].max()))])
    write("eb_smallN", rows)
    print(open("../report/tab_eb_smallN.tex").read())
