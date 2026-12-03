"""Evaluate the explicit finite-sample bound of the note for a square d x d matrix at a fixed d and a finite N.
delta_N(d, s) is formula (7) with the edge moment (A.2); D = (d+1)(d+3) is the raw EGGROLL constant.
Writes the tables tab_main.tex, tab_fixed_d.tex and tab_budgets.tex. No simulation: exact evaluation of formulas."""
from math import sqrt, log, pi, floor, log10


def constants(d, N, s):
    b = 2 * sqrt(d); k = min(2 * s, d)
    Ds = (2 * s + 4) * d - s ** 2 + 3
    B = 4 * d + 2 * sqrt(2 * pi * d) + 2
    J = 8 * d + 3 * sqrt(2 * pi * d) + 2
    R = 32 * d ** 2 * (d + 1) / N ** 2
    lam = log(2 * d); t = log(4 * N ** 3 * (d + 2) ** 4)
    M = 2 * (t + 1) * (sqrt(d) + sqrt(2 * t)) ** 2
    A = (12 * (d + 2) * (lam + 1) + 12) / N + 8 * M ** 2 * (lam ** 2 + 2 * lam + 2) / (9 * N ** 2)
    H = 4 * d / N + A
    P = H + (sqrt(B / N) + sqrt(R)) ** 2
    T = J / N + 2 * d * sqrt(R / N) + R
    delta = (sqrt(Ds / N) + sqrt(8 * k * P) + sqrt(T)) ** 2
    return dict(delta=delta, k=k, Ds=Ds, B=B, J=J, lam=lam, H=H, P=P, T=T)


def C_inf(d, s):
    c = constants(d, 1.0, s)
    return (sqrt(c["Ds"]) + sqrt(8 * c["k"] * (4 * d + 12 * (d + 2) * (c["lam"] + 1) + 12 + c["B"])) + sqrt(c["J"])) ** 2


def D_raw(d):
    return (d + 1) * (d + 3)


def smallest(cond, hi=10 ** 16):
    if not cond(hi):
        return None
    lo = 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cond(mid):
            hi = mid
        else:
            lo = mid
    return hi


def nonincreasing(d, s):
    """C_N = N delta_N (and hence delta_N) is nonincreasing on a logarithmic grid of N from 1 to 1e16."""
    Ns = [10 ** (x / 20) for x in range(0, 321)]
    v = [N * constants(d, N, s)["delta"] for N in Ns]
    return all(v[i + 1] <= v[i] * (1 + 1e-12) for i in range(len(v) - 1))


def sci(x):
    if x is None:
        return "never"
    e = int(floor(log10(x))); m = x / 10 ** e
    return "$%.1f\\cdot10^{%d}$" % (m, e) if e >= 3 else "%d" % round(x)


def N_quarter(d, s):
    return smallest(lambda N: constants(d, N, s)["delta"] <= 0.25)


def N_improve(d, s):
    D = D_raw(d)
    if C_inf(d, s) >= D:
        return None
    return smallest(lambda N: constants(d, N, s)["delta"] < D / (N + D))


if __name__ == "__main__":
    # check against the numerical example of the original note (m = n = 262144, N = 32 * 64**5, s = 1)
    c = constants(262144, 34359738368, 1)
    print("check: H %.11f P %.11f T %.11f delta %.11f" % (c["H"], c["P"], c["T"], c["delta"]))
    ds = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536]
    rows = []
    for d in ds:
        for s in (1, 2, 4):
            assert nonincreasing(d, s), (d, s)
            rows.append((d, s, min(2 * s, d), D_raw(d), C_inf(d, s), N_quarter(d, s), N_improve(d, s)))
    with open("tab_fixed_d.tex", "w") as fh:
        for i, (d, s, k, D, ci, nq, ni) in enumerate(rows):
            fh.write("%s & %d & %d & %s & %s & %s & %s\\\\\n" % ("%d" % d if s == 1 else "", s, k, sci(D), sci(ci), sci(nq), sci(ni)))
            if s == 4 and i < len(rows) - 1:
                fh.write("\\midrule\n")
    with open("tab_main.tex", "w") as fh:
        for d in (64, 256, 1024, 4096, 16384):
            fh.write("%d & %s & %s & %s & %s & %s\\\\\n" % (d, sci(D_raw(d)), sci(N_quarter(d, 1)), sci(N_improve(d, 1)), sci(N_quarter(d, 2)), sci(N_improve(d, 2))))
    with open("tab_budgets.tex", "w") as fh:
        for d in (64, 256, 1024, 4096):
            vals = [constants(d, N, 1)["delta"] for N in (1e4, 1e5, 1e6, 1e7, 1e8)]
            fh.write("%d & " % d + " & ".join(("%.3g" % v) if v < 1e3 else sci(v) for v in vals) + "\\\\\n")
    for r in rows:
        print(r[0], r[1], "C_inf %.3g D %.3g N_1/4 %s N_imp %s" % (r[4], r[3], r[5], r[6]))
