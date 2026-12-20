# Conditional-smoothing gradients for path-dependent portfolio mandates

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Python code and recorded results for the paper *Sensitivities of Path-Dependent Portfolio Mandates under
Correlated Stochastic Volatility* (Abdou Kaba, 2026).

The code estimates the gradient of breach probabilities of path-dependent mandates (maximum drawdown, floors,
rolling and calendar loss limits, and combinations of them) with respect to the parameters of a portfolio
policy, when returns are correlated with a Heston variance factor. Its main estimator, **conditional smoothing
(CS)**, integrates out one Gaussian direction of the return noise: the breach event becomes a half-line
`{Z < M}`, the endpoint `M` is a fractional maximum computed exactly by a Dinkelbach iteration, and the
gradient sample is `phi(M) * grad M`. The same pass gives the breach probability, its sensitivities to the
mandate limits and the correlation, and the Greeks of the calibrated policy.

## Contents

| Path | Contents |
|---|---|
| `code/` | the library `rmlib.py`, shared settings `config.py`, the learning loop `learn.py`, the experiment scripts and the checks |
| `results/` | recorded outputs of every experiment (JSON files, logs and the policy-by-path matrix `rev_policy_path.npz`) |
| `requirements.txt` | Python dependencies |
| `CITATION.cff`, `.zenodo.json` | citation metadata for GitHub and Zenodo |
| `LICENSE` | MIT license |

## Requirements

Python 3.11 or later with NumPy, SciPy and Matplotlib. No other packages and no market data are needed.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run from the `code/` folder:

```python
import numpy as np
import rmlib as R

mkt = R.Market(kappa=3.0, vbar=0.04, omega=0.4, v0=0.04, rho=-0.7, mu=0.05)   # Heston, Feller ratio 1.5
pol = R.Policy()                                          # four-parameter volatility-timing policy
rng = np.random.default_rng(1)
b = R.Batch.simulate(rng, n=20_000, K=256, mkt=mkt, pol=pol)   # exact CIR nodes, daily grid

theta = np.array([-1.056, -1.0, -0.5, 0.0])               # intercept and shape of the policy
dec = R.decompose(b, theta, R.direction(b, 'e0'))         # Y = U + A Z along the endpoint direction
cs = R.cs_samples(dec, d=0.20, idx=np.arange(b.K + 1))    # log-drawdown limit 0.20, every node monitored

print(cs['P'].mean())                # breach probability, about 0.10
print(cs['CS'].mean(axis=0))         # unbiased gradient in theta, about [0.272, 0.028, 0.008, 0.001]
print(cs['iters'].mean())            # Dinkelbach steps per path, about 2.3
```

Each entry of `cs` is one value per path: `P` (conditional breach probability), `CS` (gradient sample), `MW`
(raw one-direction Malliavin weight, for comparison), `M` (fractional maximum) and the maximizing pair `i`,
`j`. Use `R.decompose(..., drho=True)` to also get the correlation sensitivity `cs['CS_rho']`, and
`cs['CS_d']` for the sensitivity to the drawdown limit.


## The library: `code/rmlib.py`

| Function or class | What it does |
|---|---|
| `Market`, `Policy` | Heston market (`kappa`, `vbar`, `omega`, `v0`, `rho`, `mu`, `T`) and volatility-timing policy with exposure in `[amin, amax]` |
| `Batch.simulate` | paths of the grid model: exact CIR variance nodes, integrated variance, factor increments, return innovations |
| `direction` | integration direction: endpoint `'e0'`, regularized `'eps'`, loading-adapted `'star'` |
| `decompose` | log-wealth as `U + A Z`, with the derivative weights needed for gradients |
| `frac_max`, `frac_max_window` | Dinkelbach fractional maximum for drawdown and rolling-window losses |
| `cs_samples`, `cs_mandate` | CS and MW samples for drawdown, and for floors, rolling limits and combined mandates |
| `lr_score`, `smoothed_indicator`, `fd_central`, `spsa`, `pathwise_dd` | competing estimators: likelihood ratio, smoothed indicator, finite differences, SPSA |
| `terminal_factor`, `terminal_cs` | exact factor-conditional and CS gradients for a terminal shortfall |
| `bridge_lower`, `tube_upper` | lower and upper bounds of continuous-monitoring risk from the grid nodes |
| `DrawdownClock`, `clock_gradient` | exact continuous-monitoring risk and gradient when returns and variance are uncorrelated |
| `drawdown_pde` | Crank–Nicolson solver for the drawdown of a Brownian motion with drift |
| `growth_grad`, `growth_cond` | expected log-growth and its gradient |

`config.py` holds the base market, policy, mandate and seeds shared by all experiments, and a Newton
calibration of the policy intercept to a risk budget (`calibrate_intercept`). `learn.py` contains the
risk-constrained learning loop used in experiment E2.

## Experiments

Every script writes its output to `results/<name>.json` (with a log in `results/*.log`). Seeds are fixed in
the scripts and recorded in the outputs, so every result is deterministic, except the measured costs
(`results/costs.json`), which enter only the cost-normalized comparisons.

| Script | What it computes |
|---|---|
| `costs.py` | cost per path of each estimator (run on an idle machine) |
| `run_calib.py` | calibration of the reference policy to a 10% drawdown budget |
| `run_e1.py` | all gradient estimators on common paths, against an independent reference; variance against the grid size |
| `run_e6.py calib\|cmp\|greeks` | floor, rolling-loss and combined mandates; per-limit Greeks |
| `run_e4.py abcd` | monitoring and discretization errors, against the exact uncorrelated reference |
| `run_e5.py` | continuous-monitoring brackets, against a PDE reference |
| `run_e3.py` | risk-budget Greeks, against recalibration at perturbed budgets, limits and correlations |
| `run_e2.py tune\|train\|eval [workers]` | risk-constrained learning of the policy at matched computing budgets |
| `run_rev.py eval2\|ref\|timing\|boot\|matrix` | re-evaluation of learned policies, reference with tail diagnostics, repeated timing, bootstrap |
| `run_rev2.py e0greeks\|nu\|sweep\|budget\|root\|cert\|cert2` | robustness (exposure floor, correlation, Feller ratio, budgets), root-finding cost, certification pipeline |
| `run_pde.py` | breach-probability and sensitivity surfaces of the reflected drawdown PDE |
| `check_certification.py`, `audit_reevaluation.py` | independent recomputations from the recorded results (see below) |

Run everything with:

```bash
cd code
python -I reproduce.py 4    # cost model, calibration, E1, E3, E4, E5 and E2 with 4 workers (about 7 hours)
```

then the remaining scripts of the table individually. Most take between one and thirty minutes on a laptop;
E2 takes most of the seven hours. At the end, `reproduce.py` also runs `make_tables.py` and `make_figures.py`,
which write the LaTeX tables and figures of the paper to a `paper/` folder next to `code/`.

## Reproducibility and checks

**Consistency checks.** `python -I test_core.py` (a few seconds) checks that:

- the Dinkelbach iteration returns the same fractional maximum as an exhaustive search over all date pairs;
- the monitored breach event coincides with `{Z < M}` on every simulated path;
- all unbiased gradient estimators agree in mean;
- the CS gradient agrees with central finite differences of the estimated breach probability;
- the exact uncorrelated reference (spectral series) agrees with a Crank–Nicolson solution of the drawdown PDE.

**Random numbers.** All randomness comes from NumPy's `default_rng` with seed sequences recorded in `config.py`,
in each script and in each results file. Independent batches are spawned from a seed sequence, so results do not
depend on the number of worker processes used by `reproduce.py`.

**Independent recomputations.** Two scripts recompute published quantities from the recorded results with code
separate from the scripts that produced them:

- `check_certification.py` recomputes the simultaneous Clopper–Pearson bounds of the 541 archived learned
  policies from `results/e2_eval.json`;
- `audit_reevaluation.py` recomputes the re-evaluation of the learned policies (paired differences from CS,
  crossed-design standard errors and Holm-adjusted p-values) from the policy-by-path matrix
  `results/rev_policy_path.npz`, and compares them with `results/rev_eval2.json`.

**Running time.** The complete run takes about seven hours on a four-core laptop; timing enters the results
only through the cost model in `results/costs.json`.

## Recorded results

The `results/` folder contains the outputs used in the paper, so every number can be inspected or reused
without rerunning the simulations. Each JSON file stores the settings, seeds, sample sizes, means, variances
and standard errors of its experiment.

## License

The code and the recorded results are released under the MIT License; see [`LICENSE`](LICENSE).
Copyright (c) 2026 Abdou Kaba.

## Citation

If you use the code or the recorded results, please cite both the software and the paper:

```bibtex
@software{Kaba2026MandatesCode,
  author    = {Kaba, Abdou},
  title     = {Conditional-smoothing gradients for path-dependent portfolio mandates},
  version   = {1.6.1},
  year      = {2026},
  url       = {https://github.com/abdoukaba/Path_Dependent_Mandates}
}

@unpublished{Kaba2026Mandates,
  author = {Kaba, Abdou},
  title  = {Sensitivities of Path-Dependent Portfolio Mandates under Correlated Stochastic Volatility},
  note   = {Working paper},
  year   = {2026}
}
```
GitHub's "Cite this repository" button uses `CITATION.cff`; `.zenodo.json` holds the metadata for the Zenodo archive.