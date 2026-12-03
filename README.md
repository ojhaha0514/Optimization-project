# Optimization-project

Final project (Optimization for Data Science, Autumn 2026):
**Zeroth-order gradient estimation as low-rank matrix regression** — the zeroth-order (ZO) estimate of EGGROLL
is the least-squares solution of the regression y_j = <E_j, G>. Ridge only rescales it; lasso does not help; one
nuclear-norm shrinkage step cuts the relative error from d/N to about s(m+n)/N (oracle: (s+1)/N), and the full
nuclear-norm solve does better when the slopes are exact. ZO-SGD converges with the ZO estimate and with Algorithm 1
(linearly under PL); one-step shrinkage can stall; a sample-split variant converges provably. A better estimate speeds
up training only in a narrow window.

- `report/report.pdf` — the final report (main text, references, appendix). Source: `report/report.tex`, `report/appendix.tex`.
  Main text: 5 pages (references not counted); details of the algorithm, proofs and experiments are in the appendix.
- `code/` — all experiments (numpy; scikit-learn for the data; matplotlib for the figures).
- `lectures/` — course lecture notes (also public on the course website, https://mateodd25.github.io/opti-ds/).
- `prior_notes/` — our earlier draft and notes that this project starts from.

## Method

`code/shrink.py` holds Algorithm 1 (one nuclear-norm-type shrinkage step of the ZO estimate): the ZO estimate, the noise level,
the empirical null by sign flips, the spectral step (optimal singular-value shrinkage) and the bulk step
(data-driven ridge / James–Stein weight). Its special cases are one-step shrinkage (no bulk step) and ridge with a
data-driven weight (no spectral step). It also has the error formula of Theorem 3 and the recovery algorithm of
Allen et al. used for comparison. `code/exp_penalties.py` compares one proximal step of ridge, lasso and the nuclear
norm with the full nuclear-norm solve (FISTA).

## Reproduce

Each script writes a `results_*` file; `figs.py` and `tables.py` then build every figure and table.

```
cd code
python3 exp_illustration.py        # Figure 1                                  (~1 min)
python3 exp_risk.py                # Figure 2a, Figure 4, Tables 2-3 (rank-r check, threshold) (~10 min)
python3 exp_penalties.py           # Figure 2b-c, Tables 4 and 8: ridge, lasso, nuclear norm, full solve (~25 min)
python3 exp_recovery.py            # Table 5: one-step shrinkage vs recovery [3] (~5 min)
python3 exp_real_gradient.py       # Figure 3a-b, Tables 6-7: a real gradient  (~3 min)
python3 exp_convergence.py         # Figure 3c-d, Table 10: convergence of ZO-SGD, efficiency q (~8 min)
python3 exp_descent.py             # Figure 5, Table 9: quadratics, stall of one-step shrinkage (~15 min)
python3 exp_eb_descent.py          # Algorithm 1 on the quadratics             (~3 min)
python3 exp_nn_wide.py             # thresholds N* of the network (Table 11)   (~5 min)
python3 exp_nn_curvature.py        # Table 11                                  (~1 min)
python3 exp_nn_wide_train.py       # Table 12: exact gradient, ZO estimate, one-step shrinkage (~1 h)
python3 exp_nn_wide_train_more.py  # Table 12: exact gradient and ZO estimate at large step sizes
python3 exp_nn_eb_train.py         # Table 12: James–Stein per matrix and Algorithm 1 (~10 min)
python3 exp_nn_eb_smallN.py        # Table 13: training inside the window (N = 64, 256), 3 seeds
python3 exp_nn.py                  # smaller network, true finite differences
python3 check_fd.py                # finite differences vs exact slopes
python3 check_descent_formulas.py  # Monte Carlo checks of Appendix A (prints only)
python3 figs.py                    # writes report/fig_*.pdf
python3 tables.py                  # writes report/tab_*.tex
cd ../report && pdflatex report && pdflatex report
```

Not used in the current report (earlier version with one weight per layer): `exp_nn_eb.py`,
`exp_nn_gd_layerwise.py`, `exp_nn_layer_weights.py`.
