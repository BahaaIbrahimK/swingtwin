# A fair machine-learning benchmark of the SwingTwin surrogate

**Question.** The surrogate study (`docs/surrogate/surrogate_report.md`) deployed a Gaussian process after comparing it with a polynomial, a cubic RBF and one small neural network (scikit-learn MLP, 2 x 32 tanh, only its L2 penalty tuned). That comparison was not fair to the network. Here every family gets the same search budget (60 configurations per task), hyperparameters are chosen on a validation set only, and the held-out test set is scored once.

**Result in brief** (every number below is read from `docs/surrogate/benchmark/`):
- **GP and the tuned neural network are tied on accuracy.** Pooled test RMSE, peak swing: GP 0.324°, NN 0.324°, deployed GP 0.323°. Delivery time: GP 0.234 s, NN 0.244 s, deployed GP 0.231 s. The paired-bootstrap 95 % interval of NN - GP is [-14 %, +14 %] of the GP's RMSE for the peak and [-11 %, +19 %] for the delivery: no detectable difference.
- **Per task, one difference is significant and robust:** ZV peak swing, where the NN is 27 % better (0.239° vs 0.326°, 95 % CI [-41 %, -13 %]), for all 5 NN training seeds. The NN is worse than the GP on plain peak (+18 %), ZVD peak (+8 %) and the shaped deliveries (+11 %, +19 %); none of these is significant for the reported seed (seed 0), but some are for other seeds (Section 8).
- **Tuning the network bought little:** the tuned deep ensemble is 3-5 % better (pooled) than the old 2 x 32 MLP (0.336°, 0.256 s). The extensive GP search reproduced the deployed GP's accuracy within 0.3 % (peak) and 1.2 % (delivery).
- **The NN is faster:** one full decision (5,400 forecasts, one core) takes 0.061 s against 0.381 s for the deployed GP (6.3x); one single prediction 0.15 ms against 1.12 ms.
- **Uncertainty:** the NN ensemble has the best peak-swing CRPS (0.104° vs 0.120° GP, 0.138° deployed), but it is over-conservative (99 % of the test peaks within its ±2σ, 97 % of the deliveries) and inflates delivery quantiles (90 % delivery time off by 0.31 s on the held-out scenarios, against 0.16 s for the deployed GP).
- **Decision level** (13 held-out scenarios against exact simulation): the same GO/NO-GO verdicts as the deployed GP (12/13; all three miss the same borderline scenario), a smaller P(peak > 15°) error (mean 0.008 vs 0.011, max 0.053 vs 0.087) and a smaller per-sample peak error (0.32° vs 0.44°).
- **Recommendation: keep the deployed GP** (Section 14). The network is a credible, 6x faster alternative, not a more accurate one.

## 1. Why a new benchmark

- In the surrogate study the four families were tuned very unequally: the polynomial over its degree, the RBF over 5 smoothing values, the GP over its target transform (with its kernel hyperparameters fitted by maximum likelihood), and the network over 4 L2 penalties at a fixed 2 x 32 tanh architecture. A reviewer would rightly ask whether the GP won because it was the only family that was allowed to adapt.
- There was also no validation set: selection used K-fold CV on the training rows and the comparison used the test set, with no statement of uncertainty about "who wins".
- This benchmark fixes the protocol before fitting anything (Section 2), gives every family the same number of configurations, and reports the comparison as a statistical statement.

## 2. Protocol (fixed before the search)

Code: `twin_core/surrogate/benchmark.py` (splits, spaces, models, metrics, selection, bootstrap, timing), `twin_core/surrogate/nn.py` (the network), `experiments/surrogate_benchmark.py` (runs everything, resumable).

1. **Data.** The 2,100 noise-free design flights of the surrogate study (`data/sim/surrogate/design.parquet`); no new simulations. One model per shaper (plain = `none`, ZV, ZVD) and per output: `peak_swing_deg`, and the delivery time built by `train.delivery_target` (absolute time; a censored run would be imputed at the hold, none occurred). Six tasks.
2. **Splits** (`make_splits`, seed 541, stored in `splits.csv`).
   - TEST = the design-time `split == "test"` rows (100 plain, 160 ZV, 160 ZVD), fixed before any simulation.
   - VALIDATION = a seeded draw of 20 % *of each design* from its design-time train rows: 100 / 160 / 160 rows (25 % of the train rows). Train / validation / test = 300/100/100 (plain) and 480/160/160 (ZV, ZVD) = 60/20/20 %. (The brief said "20 % of them (60/20/20)"; the 60/20/20 reading was taken, so the validation set is as large as the test set.)
   - The split is a pure function of the sorted case ids and the seed (row order does not matter; tested), and serves every family.
3. **Budget: 60 configurations per family and task** (5 families x 6 tasks x 60 = 1,800 fits).
   - Polynomial, RBF and GP: an exhaustive grid of exactly 60.
   - Neural network and boosted trees (large spaces): seeded random search, 40 draws from the prior (the same 40 for every task) + 20 local mutations of the task's five best (1-2 settings changed: log-scale numbers by a factor exp(N(0, 0.7)), ordinal settings one step, categorical settings redrawn).
   - Every configuration and its validation scores are logged (`search_log_<family>.csv`; failed fits are logged and count against the budget).
4. **Fitting.** Every configuration is fitted on TRAIN only and scored on VALIDATION. Input and target scalers live inside the models and are fitted on the rows passed to `fit`. The networks' early stopping uses an inner split of TRAIN (5 folds of the training rows, one per ensemble member), never the validation set.
5. **Selection** (`select_config`), fixed in advance: **validation RMSE**, with the one-standard-error rule. A configuration is "within noise" of the best if its RMSE exceeds the best by at most one paired-bootstrap standard error of the difference (2,000 resamples of the validation rows); among those the simplest wins (complexity: polynomial terms, then larger ridge alpha; larger RBF smoothing, then no shape parameter; number of GP kernel hyperparameters; NN parameters per member; trees x leaves). Validation NLL and CRPS are reported for the probabilistic families (GP, NN).
6. **Test once.** The chosen configuration is refitted on TRAIN + VALIDATION (exactly the rows the deployed GP was trained on) and scored on TEST once (`test_predictions.csv`). Nothing was chosen after that.
7. **Robustness and statistics.**
   - The chosen NN configuration is retrained with seeds 1-4 (seed 0 = the reported model, fixed in advance): on TRAIN, scored on validation, and on TRAIN + VALIDATION, scored on test (`nn_seeds.csv`). A seed changes the initial weights, the data order and the inner folds.
   - Test RMSE differences (NN - GP, NN - deployed GP, GP - deployed GP) get a 95 % percentile interval from 10,000 paired bootstrap resamples of the test rows, stratified by shaper for the pooled numbers, for every NN seed (`bootstrap.csv`).
8. **Deterministic families** (polynomial, RBF, trees) have no predictive std of their own. For the probabilistic test metrics they get a constant sigma = their 5-fold CV RMSE on TRAIN + VALIDATION (as the deployed code does for non-GP models); their Spearman rho is undefined.
9. **Leakage checks** (`tests/test_surrogate_benchmark.py`): the splits are disjoint, reproducible, seed-dependent and keep the design-time test rows; a spy records every array any model sees during search and selection and asserts that no test row is ever fitted or predicted and no validation row is ever fitted. Three injected leaks (test rows into the fit, scoring on test instead of validation, validation rows into the fit) each make that test fail; the file was restored byte-identically (SHA-256 checked).

## 3. Families and search spaces

All inputs are standardised inside each model. "Prior" = the random-search distribution; log = log-uniform.

| Family | Hyperparameter | Search space | Why |
|---|---|---|---|
| Polynomial (ridge) | total degree | 1-6 | covers the earlier CV optimum (3-4) and the under-determined end (degree 6 in 7-D: 1,715 terms for 480 rows) |
| | ridge alpha | 0 (minimum-norm least squares), 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1000 | monomials are standardised too, so one alpha fits every degree; alpha = 0 reproduces the earlier model |
| RBF (scipy `RBFInterpolator`) | kernel | thin-plate spline, cubic, quintic (scale-free) x 10 smoothings; multiquadric, Gaussian x 3 shapes x 5 smoothings | polyharmonic splines and the two common shape-parameter kernels |
| | shape epsilon | 0.2, 0.5, 1 | nearest-neighbour spacing is about 1 in standardised 5-7-D inputs |
| | smoothing | 0, 1e-4 ... 10 (10 values); 0, 1e-3, 1e-2, 0.1, 1 for MQ/Gauss | the outputs have steps and kinks, so exact interpolation can overfit |
| Gaussian process | kernel | Matérn ν = 1/2, 3/2, 5/2, squared exponential, rational quadratic | from rough to infinitely smooth (an ARD rational quadratic kernel was added: scikit-learn's is isotropic only) |
| | length scales | isotropic, ARD | ARD lets irrelevant inputs (ζ_d) drop out |
| | structure | single; + linear trend (DotProduct); + second component of the same kernel (two length-scale sets) | a trend for extrapolation, a short scale for kinks |
| | target | identity, log | both outputs are positive and skewed |
| | fixed | amplitude x kernel + white noise, normalised targets, maximum marginal likelihood with 3 random restarts | as the deployed GP (which used 2 restarts) |
| Neural network (deep ensemble, PyTorch) | hidden layers | 1-4 | small data: shallow to moderately deep |
| | width | 16, 32, 64, 128, 256 | from 194 to about 200,000 parameters per member |
| | activation | ReLU, GELU, SiLU, tanh | smooth activations suit smooth responses; ReLU as the common default |
| | residual connections | no, yes (pre-norm) | ease optimisation of deeper nets |
| | LayerNorm | no, yes | conditioning of hidden activations |
| | head / loss | mean (MSE); mean + variance (Gaussian NLL); mean + variance (β-NLL, β = 0.5) | point vs probabilistic training; β-NLL counters NLL's tendency to fit easy points only |
| | optimiser | Adam (L2 in the gradient), AdamW (decoupled), full-batch L-BFGS (strong Wolfe, float64) | first-order mini-batch vs quasi-Newton (see Section 4) |
| | learning rate | log 3e-4 ... 3e-2, cosine decay to 1 % (Adam/AdamW) | |
| | weight decay | log 1e-7 ... 1e-2 | the main regulariser |
| | batch size | 32, 64, 128, full (Adam/AdamW) | |
| | max. steps | Adam/AdamW 3k, 6k, 12k steps; L-BFGS 1k, 2k, 4k iterations | early stopping on an inner split of TRAIN, patience 25 % of the maximum |
| | refit on all rows | no, yes | after early stopping, retrain every member on all training rows for the median early-stopped length (in epochs) |
| | log target | no, yes | as for the GP |
| | initialisation | PyTorch default U(±1/√fan_in), Glorot U(±√(6/(fan_in+fan_out))) | see Section 4 |
| | fixed | 5 members; input and target standardisation | |
| Gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`) | learning rate | log 0.01 ... 0.3 | optional fifth family: a standard tabular baseline reviewers ask for |
| | trees / leaves / min. leaf | 200, 500, 1000, 2000 / 7, 15, 31, 63 / 2, 5, 10, 20 | |
| | L2, feature fraction, log target | log 1e-4 ... 10; 0.5, 0.75, 1; no, yes | |

**PyTorch.** `torch 2.14.1+cpu` installed into the venv from the PyTorch CPU index; its DLLs load under Windows Application Control (a training loop ran; first import about 25 s, later 1.7 s). It is in `requirements/core.txt` and `core.lock.txt` (the lock equals `pip freeze`), and `tests/test_environment.py` passes. Training uses torch; prediction is pure NumPy (`nn.forward_numpy`, equal to the torch forward pass to 1e-5, tested), so the fitted model pickles and predicts without torch.

**Deep ensemble.** 5 members, each a K-fold committee member: the rows passed to `fit` are dealt into 5 seeded folds; member m trains on four and early-stops on fold m (inner split of TRAIN). With Adam/AdamW the 5 members train simultaneously as one batched network (independent weights, optimiser states, data orders and early stopping). Predictive distribution: for the NLL heads, the moments of the members' Gaussian mixture (Lakshminarayanan et al. 2017); for the MSE head, the spread of the member means plus the members' out-of-fold mean squared error (each training row predicted by the member that did not train on it), a homoscedastic term like the GP's white noise.

## 4. Pilot runs before the protocol (disclosed)

Before the search space was frozen, the network was tried on one task (ZV peak, a 75/25 split of the design-time train rows; no test row was used). The pilots changed the NN search space, which favours the NN if anything:
- Adam-trained ensembles reached 0.48-0.58° against 0.35° for a GP on the same split, while scikit-learn's full-batch L-BFGS MLPs reached 0.33-0.36°. **L-BFGS was therefore added** as an optimiser: for small, noise-free regression data quasi-Newton full-batch training is the classic choice, and excluding it would have handicapped the network.
- An ensemble of L-BFGS MLPs trained on all rows reached 0.277°, the same members trained on 80 % of the rows 0.350°. With few noise-free rows every row matters, so the option **"refit on all rows after early stopping"** was added.
- Glorot initialisation helped L-BFGS-trained tanh nets (0.303° vs 0.340°), so the **initialiser** became a hyperparameter.

In the full search none of these three options dominated (Section 6). The other families had no pilot runs beyond the earlier study.

## 5. Chosen hyperparameters (per task; P = peak swing, D = delivery time; plain / ZV / ZVD)

| Family | Chosen | Why (validation, `chosen_configs.json`) |
|---|---|---|
| Polynomial | P: degree 4 / 2 / 2, alpha 1e-2 / 10 / 10; D: degree 3 / 5 / 3, alpha 10 / 100 / 10 | moderate degrees with strong ridge; the 1-SE rule took a simpler (lower degree or larger alpha) model than the validation-best in 4 of 6 tasks |
| RBF | P: quintic s = 3, cubic s = 3, cubic s = 10; D: quintic s = 10, quintic s = 10, Gaussian ε = 0.2 s = 1e-3 | heavy smoothing in 5 of 6 tasks: these targets are not interpolation-friendly (steps of the delivery time, kinks of the peak) |
| Gaussian process | P: Matérn 5/2, Matérn 3/2, squared exponential; D: Matérn 3/2, Matérn 3/2, Matérn 5/2; all ARD, single component, log target | a two-scale (4 tasks) or linear-trend (1 task) kernel was the validation-best in 5 of 6 tasks, but the single-component kernel was within one standard error with 2-9 fewer hyperparameters (1-SE rule); ARD and the log target were chosen in every task |
| Neural network | see Section 12 (six different ensembles, 194-8,834 parameters per member) | no hyperparameter value dominates; the 1-SE rule chose a smaller network than the validation-best in 5 of 6 tasks |
| Boosted trees | shallow trees (7-31 leaves), 200-1,000 rounds, learning rate 0.02-0.16, log target in 4 of 6 | |

The complete chosen configurations, with the validation-best ones and the standard errors, are in `chosen_configs.json`; the LaTeX version is `report/figures/tab_ml_hyperparameters.tex`.

## 6. Validation scores of the selected configurations

Validation RMSE (100 / 160 / 160 rows; models fitted on TRAIN only):

| Output | Shaper | Polynomial | RBF | Trees | GP | NN |
|---|---|---|---|---|---|---|
| peak (deg) | plain | 1.436 | 1.394 | 1.529 | 0.536 | **0.368** |
| | ZV | 0.826 | 0.694 | 0.727 | 0.301 | **0.290** |
| | ZVD | 0.470 | 0.385 | 0.465 | 0.247 | **0.209** |
| delivery (s) | plain | 0.586 | 0.557 | 0.638 | **0.375** | 0.381 |
| | ZV | 0.318 | 0.344 | 0.332 | **0.287** | 0.292 |
| | ZVD | 0.317 | 0.285 | 0.341 | **0.166** | 0.206 |

Probabilistic families on validation (CRPS / NLL / fraction within ±2σ):

| Output | Shaper | GP | NN |
|---|---|---|---|
| peak | plain | 0.230 / 0.177 / 0.90 | 0.167 / -0.239 / 1.00 |
| | ZV | 0.117 / -0.517 / 0.93 | 0.115 / -0.520 / 1.00 |
| | ZVD | 0.091 / -0.706 / 0.96 | 0.068 / -1.205 / 0.95 |
| delivery | plain | 0.169 / 0.229 / 0.90 | 0.184 / 0.281 / 0.96 |
| | ZV | 0.117 / -0.137 / 0.90 | 0.133 / 0.137 / 0.95 |
| | ZVD | 0.073 / -0.591 / 0.89 | 0.061 / -1.315 / 0.94 |

- On validation the NN led every peak-swing task and the GP every delivery task. The test (Section 7) confirms the delivery ranking, but not the plain-peak one: there the NN is 31 % better on validation and 18 % worse on test (Section 13 discusses why).
- What mattered in the NN search (`fig_ml_nn_search`): Adam had the lowest median relative validation RMSE (1.39 x the task's best network, against 1.63 for L-BFGS and 1.86 for AdamW); 15 % of the Adam configurations came within 10 % of the best, 6 % of the L-BFGS and 2 % of the AdamW ones. The β-NLL head was most often near the best (17 %), the plain NLL head least (3 %). Refit on all rows did not help on average (medians 1.56 with vs 1.54 without). The local mutations found the task-best network in 4 of 6 tasks.
- Compute of the search (sum of fit times, 4 workers, 3.6 h wall): GP 28,534 s, NN 21,682 s, trees 478 s, polynomial 7 s, RBF 3 s. The budget was equal in configurations, not in compute.

![search](../../../../report/figures/fig_ml_search.png)

*Validation RMSE of all 60 configurations of every family per task; large markers: selected.*

## 7. Test results (scored once)

Test RMSE per task and pooled metrics (420 test flights per output). Polynomial, RBF and trees use a constant σ = their 5-fold CV RMSE on TRAIN + VALIDATION, so their Spearman ρ is undefined (–). Full table with every metric per task: `tables.md`, `test_metrics.csv`.

**Peak swing (deg)**

| Model | RMSE plain | RMSE ZV | RMSE ZVD | bias | RMSE | MAE | MaxAE | R² | NRMSE | CRPS | NLL | ±1σ | ±2σ | mean σ | cal. err | ρ(\|e\|,σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean baseline | 7.048 | 4.828 | 3.477 | +0.237 | 5.031 | 3.901 | 18.93 | 0.150 | 0.169 | – | – | – | – | – | – | – |
| polynomial | 1.627 | 0.714 | 0.573 | -0.060 | 0.975 | 0.567 | 9.21 | 0.968 | 0.033 | 0.441 | 1.223 | 0.81 | 0.96 | 0.861 | 0.113 | – |
| RBF | 1.188 | 0.549 | 0.497 | -0.046 | 0.738 | 0.410 | 4.66 | 0.982 | 0.025 | 0.346 | 0.976 | 0.85 | 0.94 | 0.721 | 0.179 | – |
| boosted trees | 1.341 | 0.779 | 0.492 | -0.091 | 0.867 | 0.482 | 6.15 | 0.975 | 0.029 | 0.412 | 1.140 | 0.85 | 0.96 | 0.906 | 0.184 | – |
| GP | 0.396 | 0.326 | 0.266 | -0.033 | 0.324 | 0.156 | 2.38 | 0.9965 | 0.011 | 0.120 | -0.519 | 0.81 | 0.93 | 0.184 | 0.116 | 0.69 |
| NN | 0.466 | 0.239 | 0.288 | -0.003 | 0.324 | 0.140 | 3.28 | 0.9965 | 0.011 | 0.104 | -0.910 | 0.84 | 0.99 | 0.252 | 0.109 | 0.61 |
| deployed GP | 0.399 | 0.322 | 0.266 | -0.010 | 0.323 | 0.164 | 2.25 | 0.9965 | 0.011 | 0.138 | -0.055 | 0.83 | 0.92 | 0.239 | 0.149 | 0.42 |

**Delivery time (s)**

| Model | RMSE plain | RMSE ZV | RMSE ZVD | bias | RMSE | MAE | MaxAE | R² | NRMSE | CRPS | NLL | ±1σ | ±2σ | mean σ | cal. err | ρ(\|e\|,σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean baseline | 1.392 | 0.906 | 0.640 | -0.046 | 0.964 | 0.610 | 6.39 | 0.029 | 0.122 | – | – | – | – | – | – | – |
| polynomial | 0.620 | 0.332 | 0.319 | -0.027 | 0.415 | 0.252 | 3.29 | 0.820 | 0.052 | 0.195 | 0.459 | 0.81 | 0.95 | 0.370 | 0.107 | – |
| RBF | 0.566 | 0.282 | 0.288 | -0.028 | 0.372 | 0.203 | 3.22 | 0.856 | 0.047 | 0.169 | 0.338 | 0.86 | 0.95 | 0.352 | 0.164 | – |
| boosted trees | 0.673 | 0.315 | 0.261 | -0.036 | 0.414 | 0.198 | 4.22 | 0.821 | 0.052 | 0.176 | 0.407 | 0.90 | 0.96 | 0.392 | 0.219 | – |
| GP | 0.349 | 0.193 | 0.175 | -0.015 | 0.234 | 0.116 | 2.43 | 0.943 | 0.030 | 0.095 | -0.370 | 0.80 | 0.93 | 0.168 | 0.142 | 0.34 |
| NN | 0.327 | 0.215 | 0.207 | -0.019 | 0.244 | 0.122 | 1.96 | 0.938 | 0.031 | 0.099 | -0.580 | 0.90 | 0.97 | 0.220 | 0.165 | 0.62 |
| deployed GP | 0.355 | 0.185 | 0.167 | -0.013 | 0.231 | 0.118 | 2.49 | 0.944 | 0.029 | 0.097 | -0.305 | 0.82 | 0.93 | 0.183 | 0.159 | 0.33 |

Bias = mean of (prediction - truth). Nominal coverage: 68.3 % (±1σ), 95.4 % (±2σ). cal. err = mean |observed - nominal| over the calibration curve (99 levels). Pooled R² and NRMSE use the variance and range of all 420 flights of an output.

**Reading the tables.**
- GP and NN are an order of magnitude better than the mean baseline (peak) and better than polynomial, RBF and trees by 2.3-3.0x (peak) and 1.5-1.8x (delivery). Polynomial and RBF stay about at the level of the earlier study even with ridge, smoothing and kernel choice tuned; trees are not competitive on smooth, low-dimensional responses with a few hundred rows.
- Between GP and NN no pooled metric of accuracy separates them clearly: identical pooled peak RMSE and R², the NN with the lower MAE (0.140° vs 0.156°) but the larger worst case (MaxAE 3.28° vs 2.38°, on a plain move).
- The new GP is within 0.3 % (peak) and 1.2 % (delivery) of the deployed GP's pooled RMSE; its log target makes its σ grow with the prediction, which improves the peak CRPS (0.120° vs 0.138°) and the error ranking (ρ 0.69 vs 0.42).

![test](../../../../report/figures/fig_ml_test.png)

*Test RMSE with 95 % bootstrap intervals (4,000 resamples of the test rows); black dots: the selected NN configuration with 5 training seeds.*

## 8. Statistical comparison

**Paired bootstrap of the test RMSE difference** (10,000 resamples of the test rows, both models on the same resample; pooled: stratified by shaper). Negative = the first model is better. Seed 0 is the reported NN.

| Output | Shaper | NN - GP (95 % CI), % of GP RMSE | NN - deployed GP | GP - deployed GP |
|---|---|---|---|---|
| peak | plain | +0.070° [-0.051, +0.166], +18 % | +0.068° [-0.044, +0.166] | -0.002° [-0.051, +0.043] |
| | ZV | **-0.087° [-0.134, -0.042], -27 %** | **-0.083° [-0.130, -0.039]** | +0.004° [-0.012, +0.020] |
| | ZVD | +0.022° [-0.004, +0.055], +8 % | +0.022° [-0.040, +0.084] | +0.001° [-0.057, +0.043] |
| | pooled | +0.0005° [-0.046, +0.047], +0.1 % | +0.001° [-0.048, +0.049] | +0.001° [-0.021, +0.021] |
| delivery | plain | -0.022 s [-0.097, +0.072], -6 % | -0.027 s [-0.112, +0.082] | -0.006 s [-0.018, +0.011] |
| | ZV | +0.022 s [-0.024, +0.064], +11 % | +0.030 s [-0.015, +0.074] | +0.008 s [-0.008, +0.024] |
| | ZVD | +0.033 s [-0.007, +0.062], +19 % | +0.041 s [-0.014, +0.085] | +0.008 s [-0.012, +0.028] |
| | pooled | +0.010 s [-0.025, +0.046], +4 % | +0.013 s [-0.028, +0.055] | +0.003 s [-0.007, +0.014] |

**NN training seeds** (the selected configuration retrained with seeds 0-4; a seed changes the initial weights, the data order and the inner folds). RMSE mean ± std (min-max):

| Output | Shaper | validation (fit on TRAIN) | test (fit on TRAIN + VALIDATION) | GP test |
|---|---|---|---|---|
| peak (deg) | plain | 0.370 ± 0.033 (0.336-0.410) | 0.448 ± 0.040 (0.394-0.488) | 0.396 |
| | ZV | 0.320 ± 0.028 (0.290-0.352) | 0.247 ± 0.011 (0.237-0.266) | 0.326 |
| | ZVD | 0.222 ± 0.017 (0.203-0.245) | 0.287 ± 0.047 (0.240-0.344) | 0.266 |
| delivery (s) | plain | 0.374 ± 0.015 (0.350-0.389) | 0.328 ± 0.015 (0.305-0.346) | 0.349 |
| | ZV | 0.299 ± 0.009 (0.292-0.316) | 0.216 ± 0.005 (0.209-0.221) | 0.193 |
| | ZVD | 0.221 ± 0.008 (0.206-0.226) | 0.214 ± 0.005 (0.207-0.220) | 0.175 |

NN - GP relative difference of the test RMSE for each seed (bold: the 95 % CI excludes 0):

| Output | Shaper | seed 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| peak | plain | +17.7 % | +23.0 % | +19.7 % | +5.8 % | -0.6 % |
| | ZV | **-26.7 %** | **-24.4 %** | **-18.4 %** | **-27.1 %** | **-24.9 %** |
| | ZVD | +8.2 % | **+29.1 %** | **+21.3 %** | -10.0 % | -8.7 % |
| | pooled | +0.1 % | +9.1 % | +7.1 % | -9.8 % | **-11.4 %** |
| delivery | plain | -6.2 % | -5.7 % | -0.9 % | -12.6 % | -4.9 % |
| | ZV | +11.5 % | +9.8 % | +8.1 % | +14.1 % | +14.4 % |
| | ZVD | +18.8 % | +25.8 % | +21.3 % | **+22.6 %** | +24.6 % |
| | pooled | +4.2 % | +5.7 % | +6.5 % | +3.0 % | +7.1 % |

**Conclusion of the comparison.**
- The only robust difference is ZV peak swing (NN better by 18-27 % for every seed).
- The pooled peak comparison flips sign with the seed (-11 % to +9 %): the NN's seed-to-seed spread (up to 16 % of the RMSE on ZVD peak, std 0.047°) is as large as its difference from the GP.
- The shaped delivery times favour the GP for every seed (8-26 %), significant in one of ten cases.
- "Who wins" therefore has no single answer at this data size: the families are statistically tied overall.

![bootstrap](../../../../report/figures/fig_ml_bootstrap.png)

## 9. Uncertainty quality

- **Calibration curves** (`fig_ml_calibration`, pooled): all three probabilistic models lie above the diagonal at central levels (too many small errors for their σ), i.e. the errors are heavier-tailed than Gaussian. At ±2σ (nominal 95.4 %) the GPs under-cover slightly (new GP 93 % / 93 %, deployed 92 % / 93 %, peak / delivery) and the NN over-covers (99 % / 97 %).
- **CRPS** (accuracy and uncertainty together): peak NN 0.104° < GP 0.120° < deployed GP 0.138°; delivery GP 0.095 s, deployed 0.097 s, NN 0.099 s.
- **Error ranking**, Spearman ρ(|e|, σ) per task (plain / ZV / ZVD): peak GP 0.73 / 0.75 / 0.62, NN 0.74 / 0.56 / 0.61, deployed GP 0.24 / 0.72 / 0.19; delivery GP 0.34 / 0.25 / 0.28, NN 0.34 / 0.38 / 0.75, deployed GP 0.41 / 0.21 / 0.22. The log target makes the new GP's σ a much better pointer to large peak errors than the deployed GP's (plain, ZVD); the NN's β-NLL head does the same for the ZVD delivery time. (Pooled ρ values in Section 7 also reflect σ differences between shapers.)
- The NN's MSE-head σ (spread + out-of-fold residual) is conservative by construction: the out-of-fold residual comes from members trained on 80 % of the rows, and it double counts part of the spread. It shows in the decision check (Section 11).

![calibration](../../../../report/figures/fig_ml_calibration.png)

## 10. Speed

One full decision = 27 routes (9 durations from 1.2 to 3.4 s x 3 shapers, 1 m) x 200 belief samples = 5,400 forecasts through `SurrogateForecaster.forecast_many`, with model draws and the deployed noise term; single-threaded, median of 7 repeats, shared laptop (`timing.csv`).

| Model | one decision (s) | per forecast (µs) | single call (ms) | refit on TRAIN + VALIDATION, 6 models (s) |
|---|---|---|---|---|
| polynomial | 0.055 | 10.2 | 1.10 | 0.2 |
| RBF | 0.097 | 18.0 | 0.38 | 0.4 |
| boosted trees | 0.202 | 37.5 | 5.54 | 25.8 |
| GP (new, scikit-learn predict) | 0.459 | 85.0 | 1.50 | 210.5 |
| NN (NumPy inference) | 0.061 | 11.2 | 0.15 | 130.8 |
| deployed GP (fast predictor) | 0.381 | 70.6 | 1.12 | – |
| exact simulation (surrogate study) | 22,615 (one core) | 4.19 s | 4,190 | – |

- The NN decides 6.3x faster than the deployed GP; its cost does not grow with the number of training rows (the GP's prediction is O(N) per query for the mean, O(N²) for the variance).
- The new GP is slower than the deployed one most likely because it uses scikit-learn's general predictor instead of the deployed fast path (not measured separately).
- Fit times were measured in a worker process with three other fits running; treat them as ±30 %.

## 11. Decision-level check (13 held-out scenarios, exact simulation)

The 13 (route, belief) scenarios of `surrogate_validate.py`, with the same 40 belief samples per scenario as the exact runs, the same noise term and the same random stream as the deployed GP's validation (seed 7; the deployed GP reproduces `docs/surrogate/results/validation.csv` exactly, max |difference| 0.0). Every forecaster uses the deployed `QuantileNoise` term. `decision_check.csv`, `decision_check_summary.csv`.

| Forecaster | GO/NO-GO agreement | P(peak > 15°) abs. error mean / max | 95 % peak abs. error mean / max (deg) | per-sample peak RMSE, noise-free (deg) | 90 % delivery abs. error mean (s) |
|---|---|---|---|---|---|
| deployed GP | 12 / 13 | 0.011 / 0.087 | 0.35 / 0.73 | 0.44 | 0.16 |
| GP (new) | 12 / 13 | 0.012 / 0.095 | 0.38 / 0.81 | 0.52 | 0.16 |
| NN | 12 / 13 | 0.008 / 0.053 | 0.33 / 1.19 | 0.32 | 0.31 |
| polynomial | 12 / 13 | 0.014 / 0.074 | 0.88 / 2.34 | 0.70 | 0.67 |
| RBF | 12 / 13 | 0.014 / 0.119 | 0.84 / 1.87 | 0.73 | 0.56 |
| boosted trees | 13 / 13 | 0.012 / 0.065 | 0.80 / 2.28 | 0.71 | 0.48 |

- All three GP/NN forecasters miss the same verdict: `nominal_zvd_noisy` (exact P = 0.150, forecasts 0.096 / 0.094 / 0.096: GO at the 0.10 threshold). The NN narrows the largest unsafe-side gap, `uncertain_zv_noisy` (exact 0.275; NN 0.229, deployed GP 0.188, new GP 0.180).
- The trees' 13 / 13 is luck at the threshold, not quality: their 95 % peak errors are 2.3x the deployed GP's.
- The NN's 90 % delivery times are 0.31 s off on average (the deployed GP 0.16 s): they are too late (for example 3.58 s vs exact 2.96 s for `nominal_zv`), the conservative MSE-head σ of Section 9. This is the safe direction for a release time, but it would delay deliveries.

## 12. The final neural network (for the TikZ diagram)

One architecture template, six instances (one per shaper and output), each an ensemble of 5 members:

```
input x (5 plain / 7 shaped: m_p, L, b, D, T_m [, r, zeta_d])
  -> standardise (mean/std of the fit rows)
  -> hidden layer 1:      h = act(LN?(W1 x + b1))                     width w
  -> hidden layers 2..d:  h = act(LN?(Wl h + bl))   or, if residual:   h = h + act(Wl LN?(h) + bl)
  -> linear head:         mu            (MSE head)
                          mu, s -> var = softplus(s) + 1e-6   (NLL / beta-NLL head)
  -> de-standardise (and exp() if log target)
x 5 members -> mean of mu; var = mixture variance (NLL heads) or spread^2 + out-of-fold MSE (MSE head)
```

| Task | Inputs | Hidden layers x width | Activation | LayerNorm | Residual | Head / loss | Log target | Optimiser (lr, batch) | Weight decay | Training | Params / member (x5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| peak, plain | 5 | 3 x 64 | SiLU | no | yes | Gaussian NLL | yes | Adam (5.9e-3, 32) | 1.4e-7 (L2) | ≤ 6,000 steps, cosine; early stopping per member (best 2,120-3,670 steps), no refit | 8,834 |
| peak, ZV | 7 | 4 x 16 | GELU | no | no | Gaussian NLL | yes | Adam (2.6e-2, 64) | 1.6e-6 (L2) | ≤ 3,000 steps; early-stopped at 1,630-2,260, then refit on all 640 rows for 2,188 steps | 978 |
| peak, ZVD | 7 | 1 x 16 | GELU | yes | – | β-NLL (β = 0.5) | yes | Adam (1.6e-2, 128) | 1.2e-3 (L2) | ≤ 3,000 steps; best 1,950-2,650, no refit | 194 |
| delivery, plain | 5 | 2 x 32 | tanh | no | no | MSE | no | L-BFGS (full batch) | 6.0e-4 (L2 penalty) | ≤ 1,000 iterations; best 79-888, no refit | 1,281 |
| delivery, ZV | 7 | 1 x 32 | SiLU | no | – | MSE | no | L-BFGS (full batch) | 1.2e-4 (L2 penalty) | ≤ 4,000 iterations; best 79-1,216, refit on all rows for 410 iterations | 289 |
| delivery, ZVD | 7 | 1 x 16 | tanh | yes | – | β-NLL (β = 0.5) | yes | Adam (1.2e-2, 128) | 9.4e-4 (L2) | ≤ 3,000 steps; best 950-2,700, no refit | 194 |

Common to all: 5 members = 5 inner folds of the training rows (each member trains on 4/5 and early-stops on its own fold, evaluated every max(1 epoch, 10 steps) for Adam and every 10 iterations for L-BFGS, patience 25 % of the maximum); initial weights PyTorch default U(±1/√fan_in) except ZVD delivery (Glorot); cosine learning-rate decay to 1 % (Adam); float32 for Adam, float64 for L-BFGS; NumPy inference. The ZV peak ensemble is the one that beats the GP robustly; it is a good single example to draw: 7 inputs -> 4 x 16 GELU -> (μ, softplus σ²), x 5.

## 13. Limitations (honest)

1. **One train/validation split, small sets.** With 100-160 validation rows, family differences of 10-30 % are within noise. Plain peak swing shows it: the NN is 31 % better than the GP on validation and 18 % worse on test (the test difference is not significant, 95 % CI [-13 %, +42 %]). Repeated or nested cross-validation (for example 5 x 2-fold or 10 random splits of the 2,100 rows) would turn single numbers into distributions; it costs about 10x this run (3.6 h on 4 workers).
2. **Test power.** The 95 % intervals of the NN - GP differences are 22-55 % of the GP's RMSE wide per task (28 % pooled for the peak, 30 % for the delivery): with 100-160 test flights per task a difference must exceed roughly 11-27 % per task, or 14-15 % pooled, to be detected.
3. **Equal configurations, unequal compute.** 60 configurations per family is fair in count, not in time (GP 7.9 CPU-h, NN 6.0, trees 0.13, polynomial and RBF seconds), and 60 random/mutated configurations cover the 14-dimensional NN space only sparsely. No more configurations were run after seeing the results.
4. **The one-standard-error rule** chose a simpler configuration than the validation-best in 5 of 6 tasks for GP and NN (2-4 for the others). Whether that cost accuracy cannot be judged without new data: the test set was not used to check it.
5. **Pilot runs** on a split of the training rows shaped the NN space (Section 4).
6. **Seed sensitivity of the NN.** The selected networks are small (194-8,834 parameters per member) and their test RMSE varies by up to 16 % between seeds; the GP is deterministic up to its optimiser restarts.
7. **Uncertainty.** Errors are heavier-tailed than Gaussian for every model; the NN's σ is over-conservative, its delivery quantiles too late.
8. **Timing** single-threaded on a shared laptop (±30 %); the new GP's timing uses scikit-learn's predictor.
9. **Scope.** The same as the surrogate study: noise-free simulated data, no flight data, level single-segment moves, 13 decision scenarios with 40 samples each (Monte Carlo standard error of P ≈ 0.06 near 0.15-0.3).

## 14. Recommendation

**Keep the deployed GP as the decision layer's surrogate.**
- It is as accurate as the best tuned network (the NN's pooled RMSE is 0.4 % higher for the peak and 5.4 % higher for the delivery; neither difference is significant) and as accurate as the re-tuned GP.
- It is deterministic, already validated at the decision level and integrated, and its delivery-time uncertainty is the better calibrated one (90 % delivery error 0.16 s vs 0.31 s).
- A switch would trade a robust 18-26 % gain on ZV peak swing (every seed) for 13-32 % losses on the shaped delivery times (every seed, individually not significant) and a seed-dependent plain and ZVD peak.

**When the network is the better choice.** If decisions must be much faster (6.3x per decision, 7x per single call, independent of the training-set size), for example many decisions per second, reinforcement-learning training or a design grown to thousands of rows, the deep ensemble is accurate enough and gives a usable, conservative σ. A per-output hybrid chosen on validation would have taken the NN for the peak and the GP for the delivery; on test its peak RMSE equals the GP's (0.324° vs 0.324°), so it buys speed, not accuracy.

**For the journal paper:** report the families as tied at this data size, with the ZV-peak exception, and replace the single split by repeated splits before claiming any ranking.

## 15. Reproduce

```bash
.venv/Scripts/python experiments/surrogate_benchmark.py                 # all stages, resumable (3.6 h search on 4 workers)
.venv/Scripts/python experiments/surrogate_benchmark.py --stage refit metrics seeds bootstrap timing decision summary
.venv/Scripts/python experiments/report_figures_ml.py                   # figures + LaTeX tables
.venv/Scripts/python -m pytest tests/test_surrogate_benchmark.py        # 18 fast tests
```

**Files**
- Code: `twin_core/surrogate/benchmark.py`, `twin_core/surrogate/nn.py`, `experiments/surrogate_benchmark.py`, `experiments/report_figures_ml.py`; tests `tests/test_surrogate_benchmark.py`.
- Results (`docs/surrogate/benchmark/`): `splits.csv`; `search_log_{poly,rbf,gp,nn,hgb}.csv` (all 1,800 configurations with their validation scores); `chosen_configs.json`, `validation_selected.csv`; `test_predictions.csv`, `test_metrics.csv`/`.json`, `calibration_curves.csv`; `nn_seeds.csv`; `bootstrap.csv`; `timing.csv`; `decision_check.csv`, `decision_check_summary.csv`; `summary.json`; `tables.md` (generated tables).
- Data (git-ignored, `data/sim/surrogate/benchmark/`): raw search results with validation predictions (`search_raw/*.jsonl`), fitted models (`models/`), the NN forecaster (`forecaster_nn.pkl`), seed fits, logs. The deployed `forecaster.pkl` was only read.
- Report material (`report/figures/`): `fig_ml_search`, `fig_ml_nn_search`, `fig_ml_test`, `fig_ml_bootstrap`, `fig_ml_calibration` (.pdf/.png), `tab_ml_hyperparameters.tex`, `tab_ml_benchmark.tex`.
