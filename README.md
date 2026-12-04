# Optimization-project

Final project (Optimization for Data Science, Autumn 2026):
**Zeroth-order gradient estimation as low-rank matrix regression.**

The zeroth-order (ZO) estimate of EGGROLL is a crude least-squares solution of the regression y_j = <E_j, G>
(slopes y_j, probes E_j of rank r, gradient G of a d x d weight matrix). Setting: rank(G) = s << N r, where N r is the
largest possible rank of the naive estimate, before shrinkage.

- One experiment: ridge and lasso penalties do not help; the nuclear-norm penalty (and the rank constraint) recovers
  a rank-s gradient exactly.
- Proposition 1: the nuclear-norm estimate recovers a rank-s gradient exactly from O(sd) slopes, without knowing s
  (error 0 instead of d^2/N); 4s(d-s) slopes always determine it.
- Theorem 1: ZO-SGD with this estimate is gradient descent at O(sd) function evaluations per step, whatever the
  curvature; the naive method needs up to 2d^2 (sharp for F = 1/2 ||W - W*||^2).
- Theorem 2: with finite differences instead of exact slopes (L-smooth F), the same d^2 -> sd gain holds up to
  an error floor L^2 sigma^2 d^4 shared with the naive method; checked on a pseudo-Huber loss (`code/exp_noA1.py`).
- Limitation: the d^2 is a worst case. If the curvature has low rank too (a layer trained on s examples), the naive
  method is already of order sd.

Files:

- `report/report.pdf` — the final report: main text 5 pages, then references and appendix (proofs, experiment).
  Source: `report/report.tex`, `report/appendix.tex`.
- `report/long_version/` — the earlier, longer version (one-SVD shrinkage for small N and noisy slopes, more
  theorems and experiments). Its sections "Method" and "Reproduce (long version)" are below.
- `slides/` — figures for the presentation: the panels of Figure 1 as separate files (`fig1_recovery`,
  `fig1_training`, `fig1_cost`, `fig1_legend`) and `fig_noA1` (ZO-SGD without A1: finite-difference slopes on a
  non-quadratic loss; not in the report).
- `rank_one_note/` — our note on rank-one probes, rewritten for a square d x d matrix, fixed d and finite N.
- `code/` — all experiments (numpy; scikit-learn for the data; matplotlib for the figures).
- `lectures/` — course lecture notes (also public on the course website, https://mateodd25.github.io/opti-ds/).
- `prior_notes/` — our earlier draft and notes that this project starts from.

## Reproduce (final report)

```
cd code
python3 exp_square.py     # the experiment: five estimators, ZO-SGD, cost against d, probe rank r (~17 min, writes results_square.json)
python3 fig_square.py     # report/fig_square.pdf, report/tab_sq_*.tex, report/numbers.tex
python3 exp_noA1.py       # without A1: finite-difference slopes, non-quadratic loss (~4 min, results_noA1.json)
python3 fig_noA1.py       # slides/fig_noA1.pdf, slides/fig_noA1.png
python3 fig_square_panels.py  # slides/fig1_*.{png,pdf}: the panels of Figure 1 for the slides
cd ../report && pdflatex report && pdflatex report
```

The table "beyond the assumptions" (noisy slopes, a real gradient) uses `results_penalties.json` from
`exp_penalties.py` (below).

## Method (long version)

`code/shrink.py` holds Algorithm 1 (one nuclear-norm-type shrinkage step of the ZO estimate): the ZO estimate, the noise level,
the empirical null by sign flips, the spectral step (optimal singular-value shrinkage) and the bulk step
(data-driven ridge / James–Stein weight). Its special cases are one-step shrinkage (no bulk step) and ridge with a
data-driven weight (no spectral step). It also has the error formula of Theorem 3 and the recovery algorithm of
Allen et al. used for comparison. `code/exp_penalties.py` compares one proximal step of ridge, lasso and the nuclear
norm with the full nuclear-norm solve (FISTA).

## Reproduce (long version)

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
python3 figs.py                    # writes report/long_version/fig_*.pdf
python3 tables.py                  # writes report/long_version/tab_*.tex
cd ../report/long_version && pdflatex report && pdflatex report
```

Not used in the current report (earlier version with one weight per layer): `exp_nn_eb.py`,
`exp_nn_gd_layerwise.py`, `exp_nn_layer_weights.py`.
