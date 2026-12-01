# Optimization-project

Final project (Optimization for Data Science, Autumn 2026):
**Empirical Bayes shrinkage of EGGROLL gradients** — priors learned from the same loss evaluations give far
better gradient estimates, but not faster training.

- `report/report.pdf` — the final report (main text, references, appendix). Source: `report/report.tex`, `report/appendix.tex`.
  Main text: 5 pages (references not counted); details of the algorithm, proofs and experiments are in the appendix.
- `code/` — all experiments (numpy; scikit-learn for the data; matplotlib for the figures).
- `lectures/` — course lecture notes (also public on the course website, https://mateodd25.github.io/opti-ds/).
- `prior_notes/` — our earlier draft and notes that this project starts from.

## Method

`code/shrink.py` holds Algorithm 1 (empirical Bayes shrinkage of the ES estimate): the ES estimate, the noise level,
the empirical null by sign flips, the spectral step (optimal singular-value shrinkage) and the bulk step
(James–Stein weight). Its special cases are singular-value shrinkage (no bulk step) and block James–Stein across
layers (no spectral step). It also has the error formula of Theorem 4 and the recovery algorithm of Allen et al. used
for comparison.

## Reproduce

Each script writes a `results_*` file; `figs.py` and `tables.py` then build every figure and table.

```
cd code
python3 exp_illustration.py        # Figure 1                                  (~1 min)
python3 exp_risk.py                # Figure 2, Table 2                         (~10 min)
python3 exp_recovery.py            # Table 3: singular-value shrinkage vs [3]  (~5 min)
python3 exp_descent.py             # Figure 3a, Figure 4, Table 4              (~15 min)
python3 exp_eb_descent.py          # Algorithm 1 on the quadratics             (~3 min)
python3 exp_nn_wide.py             # Table 6 (per-layer errors)                (~5 min)
python3 exp_nn_eb.py               # Figure 3b, Table 5                        (~5 min)
python3 exp_nn_curvature.py        # Table 7                                   (~1 min)
python3 exp_nn_wide_train.py       # Figure 3c, Table 8: exact gradient, ES, singular-value shrinkage (~1 h)
python3 exp_nn_wide_train_more.py  # Table 8: exact gradient and ES at large step sizes
python3 exp_nn_eb_train.py         # Table 8: block James–Stein and Algorithm 1 (~10 min)
python3 exp_nn_gd_layerwise.py     # control: exact gradient with block James–Stein step sizes
python3 exp_nn_eb_smallN.py        # Table 9: training inside the window (N = 64, 256), 3 seeds
python3 exp_nn.py                  # smaller network, true finite differences
python3 check_fd.py                # finite differences vs exact slopes
python3 figs.py                    # writes report/fig_*.pdf
python3 tables.py                  # writes report/tab_*.tex
cd ../report && pdflatex report && pdflatex report
```
