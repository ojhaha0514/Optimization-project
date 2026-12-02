# Optimization-project

Final project (Optimization for Data Science, Autumn 2026):
**Low-rank empirical Bayes shrinkage of EGGROLL gradients** — the ES estimate is the least-squares solution of
the regression y_j = <E_j, G>; a low-rank prior learned from the same loss values cuts its relative error from d/N
to about s(m+n)/N (oracle with known singular vectors: (s+1)/N), but speeds up training only in a narrow window.

- `report/report.pdf` — the final report (main text, references, appendix). Source: `report/report.tex`, `report/appendix.tex`.
  Main text: 5 pages (references not counted); details of the algorithm, proofs and experiments are in the appendix.
- `code/` — all experiments (numpy; scikit-learn for the data; matplotlib for the figures).
- `lectures/` — course lecture notes (also public on the course website, https://mateodd25.github.io/opti-ds/).
- `prior_notes/` — our earlier draft and notes that this project starts from.

## Method

`code/shrink.py` holds Algorithm 1 (empirical Bayes shrinkage of the ES estimate): the ES estimate, the noise level,
the empirical null by sign flips, the spectral step (optimal singular-value shrinkage) and the bulk step
(James–Stein weight). Its special cases are singular-value shrinkage (no bulk step) and James–Stein shrinkage of
the whole matrix (no spectral step). It also has the error formula of Theorem 3 and the recovery algorithm of
Allen et al. used for comparison.

## Reproduce

Each script writes a `results_*` file; `figs.py` and `tables.py` then build every figure and table.

```
cd code
python3 exp_illustration.py        # Figure 1                                  (~1 min)
python3 exp_risk.py                # Figure 2, Table 2                         (~10 min)
python3 exp_recovery.py            # Table 3: singular-value shrinkage vs [3]  (~5 min)
python3 exp_real_gradient.py       # Figure 3a-b, Tables 4-5: a real gradient  (~3 min)
python3 exp_descent.py             # Figure 3c, Figure 4, Table 6              (~15 min)
python3 exp_eb_descent.py          # Algorithm 1 on the quadratics             (~3 min)
python3 exp_nn_wide.py             # thresholds N* of the network (Table 7)    (~5 min)
python3 exp_nn_curvature.py        # Table 7                                   (~1 min)
python3 exp_nn_wide_train.py       # Table 8: exact gradient, ES, singular-value shrinkage (~1 h)
python3 exp_nn_wide_train_more.py  # Table 8: exact gradient and ES at large step sizes
python3 exp_nn_eb_train.py         # Table 8: James–Stein per matrix and Algorithm 1 (~10 min)
python3 exp_nn_eb_smallN.py        # Table 9: training inside the window (N = 64, 256), 3 seeds
python3 exp_nn.py                  # smaller network, true finite differences
python3 check_fd.py                # finite differences vs exact slopes
python3 check_descent_formulas.py  # Monte Carlo checks of Appendix A (prints only)
python3 figs.py                    # writes report/fig_*.pdf
python3 tables.py                  # writes report/tab_*.tex
cd ../report && pdflatex report && pdflatex report
```

Not used in the current report (earlier version with one weight per layer): `exp_nn_eb.py`,
`exp_nn_gd_layerwise.py`, `exp_nn_layer_weights.py`.
