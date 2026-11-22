# SwingTwin swing-forecast surrogate (M3 / Assignment 2)

**Course requirement (M3):** *a surrogate or reduced-order version fast enough for online use, with the speed–accuracy trade-off documented.*

**Why it is needed.** The decision layer forecasts the swing of every candidate route under the twin's payload belief, for example 9 move durations × 3 shapers × 200 belief samples = 5400 forecasts per decision, and it must answer within about 1–2 s. The ground truth, `decision.simulate.simulate_outcome` (the closed-loop `FlightSimulator` at 1 kHz with the firmware replica), costs **4.19 s per run per core** (measured over the 2100 design runs on the shared laptop). One decision by exact simulation would therefore take **22,600 core-seconds (6.3 core-hours, 1.6 h on 4 cores)**.

**Result in one line.** A Gaussian-process surrogate per shaper answers a full decision in **0.33 s** (60 µs per forecast), about 70,000× faster than exact simulation on one core. On held-out data its errors are:
- peak swing: test RMSE **0.27–0.40°** (R² ≥ 0.994);
- delivery time: test RMSE **0.17–0.36 s** (R² 0.93–0.96).

On 13 held-out (route, belief) scenarios it reproduces the exact forecasts' P(peak > 15°) within 0.09 (mean 0.01) and their 95 % peak swing within 0.73° (mean 0.35°), and the GO/NO-GO verdict agrees in 12 of 13.

Every number below is produced by the scripts of §10 (seed 7) and read from `docs/surrogate/results/`.

---

## 1. Input and output space

One surrogate per shaper (`none`, `zv`, `zvd`) and per output. With separate models, a categorical input is not needed, and the plain model does not carry two inputs that mean nothing for it.

| Input | Range | Why this range | Plain | ZV / ZVD |
|---|---|---|---|---|
| payload mass m_p | 5–15 g | planned bead 12 g; thrust-to-weight ≈ 1.38 at 12 g caps it; 5 g is the lightest useful bead | ✓ | ✓ |
| effective cable length L | 0.15–0.40 m | planned 0.25 m; the twin identifies L_eff (hook offset absorbed) | ✓ | ✓ |
| damping rate b | 0–0.5 /s | identified b ≈ 0.13 ± 0.035 /s; generous margin, b = 0 is the worst case | ✓ | ✓ |
| move distance D | 0.3–1.5 m | inside the Loco flight volume | ✓ | ✓ |
| move time T_m | 1.0–3.5 s | from aggressive (1.5 m in 1 s commands ≈ 11 m/s² peak) to gentle | ✓ | ✓ |
| frequency ratio r = ω_d/ω_true | 0.8–1.2 | design error of the shaper: ω_d from the twin, ω_true = √(g(1+μ)/L) of the sample | – | ✓ |
| design damping ζ_d | 0–0.06 | `RouteSpec.zeta` changes the ZV/ZVD amplitudes; a twin-designed shaper uses ζ = b/(2ω) ≤ 0.05 here | – | ✓ |

**Choices and their justification:**
- **ω_true = √(g(1+μ)/L), μ = m_p/m_q (m_q = 0.047 kg).** This is the free-support swing frequency under a hovering drone; the thrust also carries the payload, hence 1+μ. It explains the "≈ 12 % faster than the ruler formula" finding of Step 2 (√1.255 = 1.12). It is what a perfect twin would design the shaper for, so r = 1 means "no design error".
- **Direction is not an input.** The data are flown along +x, and a level move of distance D in any heading maps to the same input. The validation flies moves along +y and along the diagonal with the exact simulator: they agree with the +x forecasts as well as +x ones do (§8).
- **Level moves only.** A height change above 1 cm is out of domain. The start position does not matter (no ground effect in the airborne simulator).
- **Outputs (noise-free):**
  - `peak_swing_deg`: the largest cable angle from the route start to the end of the hold;
  - `delivery_time_s`: the time after which the payload stays within 10 cm and 2° of vertical (`decision.metrics`).
- **Delivery horizon.** The data hold the drone for 8 s after the route (`DATA_SETTLE_S`), because a light, undamped payload needs up to ≈ 12 s to settle.
  - The forecaster's horizon is 6 s, `simulate_outcome`'s default: a delivery later than route duration + 6 s is `inf`, the simulator's semantics. A horizon above 8 s is refused, because the data are censored there.
  - In the 2100 design runs **no delivery was censored at 8 s**, and 11 (0.5 %) deliver after the 6 s horizon.
  - The code imputes censored runs at the hold (a lower bound); none occurred.

## 2. How sensor noise enters the forecast (coordination rule)

Position-estimate noise (Loco/EKF, preset `assumed_inflight`) makes the controller chase a noisy estimate, which keeps the bead swinging ±5° even in hover (Step 3).

**Coordination rule (written in `decision/metrics.py`, agreed with the Decision agent):**
- the **peak swing includes** the noise;
- the **delivery time is noise-free**.

The forecaster implements it: the delivery samples carry only the belief sampling and the model's own uncertainty, never the noise term, and a test pins this. The rule is forced by the data: **81 % of the noisy calibration runs never "deliver"** (their swing never stays below 2°).

**Measuring the noise.** Each calibration point is flown once noise-free and with 4 noise seeds. The difference of the paired swing histories is the noise-driven swing:
- its rms is **2.9° per axis**;
- its maximum over the window is **8.3°** (median).

**Calibration data:**
- an LHS of 72 points (24 per shaper) → 288 paired runs;
- a **targeted** extension (adaptive DoE) of 48 points → 192 paired runs. Their surrogate-predicted noise-free peak lies in the decision-relevant band 8–15°: the first LHS put only 36 runs there (§9).
- Every third point is held out: 312 calibration runs and 168 held-out runs.

**Candidates**, compared by CRPS on the held-out runs:

| Noise term | Held-out CRPS (deg) | 90 % interval coverage | P(p > 15°) model / data |
|---|---|---|---|
| **conditional quantiles of p given p0** (`QuantileNoise`, chosen) | **1.06** | 0.94 | 0.25 / 0.24 |
| same + shaper shift | 1.07 | 0.89 | 0.24 / 0.24 |
| max(\|p0+δ\|, M), δ effective (`NoiseTerm`) | 1.14 | 0.87 | 0.24 / 0.24 |
| max(\|p0+δ\|, M), δ at the peak time | 1.37 | 0.88 | 0.15 / 0.24 |
| additive p0 + N(μ, σ²) (`AdditiveNoise`) | 1.56 | 0.87 | 0.31 / 0.24 |

**The chosen term.** p0 is the surrogate's noise-free peak. The 19 conditional quantiles (5 %…95 %) of the noisy peak are piecewise-linear functions of p0 (hinges at 6, 10 and 14°), fitted by linear quantile regression. Sampling draws u ~ U(0,1) and interpolates them.

**What the comparison taught (Fig. 9):**
- The structural model max(|p0+δ|, M) with δ sampled at the deterministic peak's instant under-predicts large swings. The noise also shifts the peak in time, worth +1.05° on average, so δ must be the *effective* perturbation.
- Even then, the structural model is 1–1.5° low wherever the noise and the deterministic swing are comparable (p0 < 10°).
- The data-driven quantile model has no such structural bias.
- A per-shaper version overfits (worse held-out CRPS).

![noise term](figures/fig09_noise_term.png)

*Fig. 9. Noisy vs noise-free peak swing on the paired runs (grey: calibration, red: held out), with each model's median and 5–95 % band.*

## 3. Design of experiments and data generation

- **Design:** maximin Latin hypercubes (the best of 50 LHS draws by the minimum pairwise distance φ_min in the unit cube), as in Assignment 1: **500 plain (5-D), 800 ZV (7-D) and 800 ZVD (7-D) points**.
- **Split:** 20 % of each design set aside as the test set *at design time*, before any simulation.
- **Data:** `simulate_outcome` run in a 4-worker process pool with resumable Parquet checkpoints (`data/sim/surrogate/design.parquet`, git-ignored).

**Cost:**
- 2100 runs, mean **4.19 s per run per core** (11.3 simulated s each; 0.37 s of CPU per simulated second on the shared laptop);
- **2.44 core-hours, 37 min wall on 4 workers**.
- No run hit the thrust cap, and the cable stayed taut (minimum tension ≥ 0.047 N).

| Design (unit cube) | φ_min of the design used | LHS median (5th pct) over 300 draws | random median (5th pct) |
|---|---|---|---|
| plain, N = 500, 5 inputs | **0.092** | 0.064 (0.038) | 0.067 (0.038) |
| ZV, N = 800, 7 inputs | **0.177** | 0.131 (0.089) | 0.129 (0.092) |

**An honest difference from Assignment 1.** There, with 60 points in 2-D, a plain LHS almost doubled φ_min over random sampling. Here, with 500–800 points in 5–7 dimensions, a plain LHS is **no better than random by φ_min** (Fig. 1).

What the design gains:
- from the **maximin screening**, +36–43 % φ_min;
- from the LHS's guaranteed **one-dimensional stratification** of every input, the property that matters most for the main effects (D, T_m, L) these models learn.

![design](figures/fig01_doe.png)

*Fig. 1. φ_min of 300 random and 300 LHS designs of the same size (dashed: the maximin LHS used), and one 2-D projection of the ZV design with its held-out test points.*

## 4. Models and the leakage-free protocol

All models standardise their inputs with a scaler fitted inside `fit`, so every CV fold learns its own scaling. A test checks that no fold's fit ever sees its held-out rows (mutation-checked).

Hyperparameters are chosen by **training-only** K-fold CV. Test errors are computed after every choice is locked and are never fed back.

| Model | Form | Choice by training CV |
|---|---|---|
| Polynomial | total degree p, least squares (min-norm if under-determined) | p by 5-fold CV, Assignment 1's parsimony rule (smallest p within 5 % of the best, or at round-off) |
| Cubic RBF | Σ w_i‖z−z_i‖³ + linear tail (scipy `RBFInterpolator`) | smoothing ∈ {0, 1e-3, 1e-2, 0.1, 1} by 5-fold CV |
| GP | constant × Matern-5/2 with ARD length scales + white noise, normalised targets, max. marginal likelihood (2 restarts) | identity or log target by 3-fold CV |
| MLP | 2 × 32 tanh, L-BFGS, standardised targets | L2 penalty α ∈ {1e-4, 1e-2, 0.1, 1} by 5-fold CV |

**The GP's white-noise term is not sensor noise** (the data are noise-free). It absorbs what a smooth kernel cannot represent:
- the half-period steps of the delivery time, which jumps by π/ω ≈ 0.35–0.6 s when the last 2° crossing moves to the next swing;
- kinks of the peak swing where its timing jumps between the in-move peak and a residual peak.

The forecaster's predictive std therefore includes it: the std of a new simulation result, not of a latent smooth function.

**Predictive draws.** The forecaster draws each belief sample's outcome independently from the model's predictive distribution. For P(peak > 15°) and quantiles of the predictive mixture, only the per-sample marginals matter, so independent draws are exact for these quantities (joint draws would be needed only for the uncertainty *of* a quantile).

## 5. Results: accuracy on the held-out test set

**Peak swing (deg)**, test set (100 plain, 160 ZV, 160 ZVD runs). The best per shaper is in bold.

| Shaper | Model | Setting (training CV) | RMSE | MAE | R² | MaxAE | NRMSE |
|---|---|---|---|---|---|---|---|
| plain | mean baseline | | 7.048 | 6.121 | −0.009 | 18.93 | 0.244 |
| plain | polynomial | degree 4 | 1.628 | 0.950 | 0.946 | 9.22 | 0.056 |
| plain | cubic RBF | smoothing 0 | 0.957 | 0.639 | 0.981 | 3.26 | 0.033 |
| plain | **GP** | identity target | **0.399** | 0.213 | 0.997 | 2.25 | 0.014 |
| plain | MLP | α 0.01 | 0.485 | 0.271 | 0.995 | 2.36 | 0.017 |
| ZV | mean baseline | | 4.828 | 3.817 | −0.002 | 16.07 | 0.214 |
| ZV | polynomial | degree 3 | 0.663 | 0.466 | 0.981 | 2.68 | 0.029 |
| ZV | cubic RBF | smoothing 0.1 | 0.543 | 0.354 | 0.987 | 2.10 | 0.024 |
| ZV | **GP** | log target | **0.322** | 0.171 | 0.996 | 1.25 | 0.014 |
| ZV | MLP | α 0.1 | 0.339 | 0.199 | 0.995 | 1.53 | 0.015 |
| ZVD | mean baseline | | 3.477 | 2.598 | 0.000 | 15.11 | 0.176 |
| ZVD | polynomial | degree 3 | 0.520 | 0.302 | 0.978 | 3.30 | 0.026 |
| ZVD | cubic RBF | smoothing 1 | 0.510 | 0.247 | 0.978 | 3.43 | 0.026 |
| ZVD | GP | identity target | 0.266 | 0.127 | 0.994 | 2.19 | 0.013 |
| ZVD | **MLP** | α 0.1 | **0.184** | 0.095 | 0.997 | 1.25 | 0.009 |

**Delivery time (s)**, same test set:

| Shaper | Model | Setting (training CV) | RMSE | MAE | R² | MaxAE | NRMSE |
|---|---|---|---|---|---|---|---|
| plain | mean baseline | | 1.392 | 0.891 | −0.018 | 6.39 | 0.181 |
| plain | polynomial | degree 3 | 0.624 | 0.403 | 0.795 | 3.26 | 0.081 |
| plain | cubic RBF | smoothing 1 | 0.542 | 0.285 | 0.846 | 3.22 | 0.070 |
| plain | **GP** | log target | **0.355** | 0.171 | 0.934 | 2.49 | 0.046 |
| plain | MLP | α 1 | 0.375 | 0.212 | 0.926 | 2.19 | 0.049 |
| ZV | mean baseline | | 0.906 | 0.572 | 0.000 | 5.52 | 0.133 |
| ZV | polynomial | degree 3 | 0.349 | 0.250 | 0.851 | 1.42 | 0.051 |
| ZV | cubic RBF | smoothing 1 | 0.294 | 0.186 | 0.894 | 1.42 | 0.043 |
| ZV | **GP** | identity target | **0.185** | 0.118 | 0.958 | 0.77 | 0.027 |
| ZV | MLP | α 1 | 0.207 | 0.130 | 0.947 | 1.30 | 0.030 |
| ZVD | mean baseline | | 0.640 | 0.472 | −0.001 | 3.23 | 0.154 |
| ZVD | polynomial | degree 3 | 0.316 | 0.188 | 0.757 | 2.10 | 0.076 |
| ZVD | cubic RBF | smoothing 1 | 0.297 | 0.148 | 0.785 | 2.12 | 0.071 |
| ZVD | **GP** | identity target | **0.167** | 0.084 | 0.932 | 1.11 | 0.040 |
| ZVD | MLP | α 1 | 0.201 | 0.090 | 0.902 | 1.42 | 0.048 |

**Reading the tables:**
- Every model beats the mean baseline by a wide margin.
- The GP is the most accurate on 5 of 6 outputs, and the MLP on ZVD peak swing.
- The **delivery time is the harder output** (R² 0.93–0.96 against ≥ 0.994 for the swing): it is a staircase in the inputs (§4).
- The RBF and the polynomial cannot take that staircase without smoothing. The RBF's CV picked the strongest smoothing offered for five of the six outputs.

![parity peak](figures/fig03_parity_peak.png)

*Fig. 3a. Parity plots, peak swing, test set.*

![parity delivery](figures/fig03_parity_delivery.png)

*Fig. 3b. Parity plots, delivery time, test set. The largest misses are slow plain deliveries (> 6 s), where the last 2° crossing is hardest to place.*

**Polynomial degree (Fig. 2).** The CV error has a shallow minimum at degree 3–4. Training error keeps falling and reaches round-off once a CV fold has fewer rows than coefficients (7-D degree 5: 792 terms vs 512 rows; 5-D degree 6). CV error and the diagnostic test error then rise steeply: classic variance and under-determination, as in Assignment 1. Unlike Assignment 1's exact polynomials, nothing here collapses to round-off: the response is not polynomial.

![degree sweep](figures/fig02_degree_sweep.png)

*Fig. 2. Train, 5-fold CV (selects) and test (diagnostic only) RMSE against degree; shaded: under-determined in the CV folds.*

**What the GP learned (ARD length scales, standardised inputs; small = influential):**

| Output | m_p | L | b | D | T_m | r | ζ_d |
|---|---|---|---|---|---|---|---|
| plain peak | 12.9 | 5.6 | 19.8 | **1.5** | **2.4** | – | – |
| ZV peak | 29.5 | 6.8 | 102 | **3.2** | **2.9** | 6.9 | 85 |
| ZVD peak | 46.7 | 2.7 | 42 | **1.2** | **3.2** | 6.2 | 543 |
| plain delivery | 5.5 | 3.0 | 8.5 | **1.1** | **1.2** | – | – |
| ZV delivery | 6.6 | 4.9 | 10.6 | **1.5** | **1.9** | 7.7 | 134 |
| ZVD delivery | 6.3 | 2.6 | 9.2 | **0.8** | **1.5** | 4.5 | 43 |

- The move (D, T_m) dominates, the cable length comes next, and the shaper's design error r matters moderately.
- **ζ_d is irrelevant** (length scales 43–543), so a 6-input shaped model would do.
- Damping and mass matter more for the delivery time (the decay) than for the peak, as the physics says.

**GP uncertainty against the true error (Fig. 5).**
- σ̂ is **calibrated on average**: 89–97 % of test errors lie within 2σ̂ (95 % nominal).
- It **ranks the errors poorly** (Spearman 0.19–0.41, except 0.72 for ZV peak). Within the box, σ̂ is dominated by the near-constant white-noise floor, so it says "how wrong on average", not "where".
- Outside the box it grows, as it should, but there the forecaster flags the sample anyway.

![gp sigma](figures/fig05_gp_sigma_vs_error.png)

*Fig. 5. GP predictive std (including the white noise) against the absolute test error.*

**Learning curves (Fig. 6, log-log).**
- GP and MLP errors keep falling up to the largest N, so **more data would still help**. A power law fitted to the GP's median test RMSE over all sizes gives N^(−0.36…−0.69) (polynomial: N^(−0.21…−0.38); `experiments/report_figures_surrogate.py`).
- The polynomial plateaus by N ≈ 200: it is bias-limited, and the degree is reduced at small N to keep ≥ 2 rows per coefficient (degree 1–2 at N = 50–100, 2–3 at 200).
- The RBF lies in between.
- With 3 random subsets per size, the bands show that single-draw errors can vary by a factor ≈ 2 at N = 50.

![learning curves](figures/fig06_learning_curves.png)

*Fig. 6. Test RMSE against the number of training samples (median and range of 3 random subsets; dotted: mean baseline).*

**Extrapolation (Fig. 7).** The models were retrained inside a reduced box (T_m ≥ 1.75 s and L ≤ 0.325 m, 47 % of the training rows) and scored on all unseen points, inside and outside that box:

| Shaper | Output | Model | RMSE inside | RMSE outside | ratio | MaxAE outside |
|---|---|---|---|---|---|---|
| plain | peak | GP | 0.63 | 1.97 | 3.1× | 7.62 |
| plain | peak | poly | 0.89 | 4.20 | 4.7× | 16.12 |
| ZV | peak | GP | 0.28 | 1.91 | 6.9× | 10.71 |
| ZV | peak | poly | 0.67 | 1.09 | 1.6× | 5.05 |
| ZVD | peak | GP | 0.17 | 0.76 | 4.4× | 3.87 |
| ZVD | peak | poly | 0.27 | 0.78 | 2.9× | 4.48 |
| plain | delivery | GP | 0.50 | 1.08 | 2.2× | 4.72 |
| ZV | delivery | GP | 0.20 | 0.65 | 3.2× | 3.02 |
| ZVD | delivery | GP | 0.13 | 0.32 | 2.6× | 1.75 |

- Errors grow **2–7× outside the box**. The worst cases are the fast moves (T_m < 1.75 s) with long cables, up to 10.7° for the ZV peak.
- The GP extrapolates *worse* than a cubic polynomial for ZV peak swing: a stationary GP reverts to its mean, while the polynomial keeps the trend.
- This is why the forecaster flags out-of-domain samples instead of extrapolating silently.

![extrapolation](figures/fig07_extrapolation.png)

*Fig. 7. ZV peak swing: a GP trained inside the red box, its absolute error on all unseen points.*

## 6. Speed–accuracy trade-off (the M3 requirement)

Each model family is retrained on N_train ∈ {50, 100, 200, 400, 640} rows per shaper (plain: at most 400). Each configuration is scored by the pooled test RMSE over the three shapers and timed on a **full decision**: 27 routes (9 durations from 1.2 to 3.4 s × 3 shapers, 1 m, shapers designed from the nominal belief) × 200 belief samples = 5400 forecasts, through `SurrogateForecaster.forecast_many`, with the model draws and the noise term included.

Timings are single-threaded medians on the shared development laptop (Windows, Python 3.12).

| Model | N_train | test RMSE peak (deg) | test RMSE delivery (s) | one decision (s) | per forecast, batched (µs) | single call (ms) |
|---|---|---|---|---|---|---|
| polynomial | 50 | 2.32 | 0.73 | 0.013 | 2.4 | 0.87 |
| polynomial | 200 | 0.94 | 0.54 | 0.016 | 3.0 | 1.20 |
| polynomial | 640 | 0.95 | 0.42 | 0.025 | 4.6 | 1.30 |
| cubic RBF | 50 | 1.63 | 0.64 | 0.020 | 3.8 | 0.44 |
| cubic RBF | 200 | 0.82 | 0.46 | 0.046 | 8.5 | 0.44 |
| cubic RBF | 640 | 0.66 | 0.37 | 0.124 | 22.9 | 0.75 |
| GP | 50 | 1.16 | 0.59 | 0.029 | 5.4 | 0.66 |
| GP | 100 | 0.76 | 0.55 | 0.095 | 17.7 | 0.83 |
| GP | 200 | 0.58 | 0.38 | 0.142 | 26.3 | 0.83 |
| GP | 400 | 0.34 | 0.25 | 0.291 | 53.8 | 1.05 |
| **GP** | **640** | **0.32** | **0.23** | **0.438** | 81.1 | 0.87 |
| MLP | 50 | 1.33 | 0.59 | 0.022 | 4.1 | 0.60 |
| MLP | 200 | 0.67 | 0.36 | 0.017 | 3.2 | 0.66 |
| MLP | 640 | 0.34 | 0.26 | 0.022 | 4.2 | 0.95 |
| exact simulation | – | 0 | 0 | 22,615 (1 core); 5,654 (4 cores) | 4.19 s | 4.19 s |

The full table (all N) is in `results/speed_accuracy.csv`.

![pareto](figures/fig08_pareto.png)

*Fig. 8. Accuracy against the time of one decision (log scale). Grey step: Pareto front; band: the 1–2 s budget; star: exact simulation (1.6 h on 4 cores).*

**Operating point (rule fixed in advance):** the lowest pooled peak-swing RMSE with a full decision ≤ 1.0 s, half the budget, to leave room for the rest of the decision. **Chosen: GP, N = 640** (all training rows), 0.32° and 0.23 s RMSE, 0.44 s per decision in the sweep.

The deployed forecaster (the main fits, 2 optimizer restarts) takes **0.33 s per decision, 60 µs per forecast**, and 0.7 ms for a single call.

**The trade-off, read from the front:**
1. **The polynomial** is the fastest, but it is bias-limited near 1°: more data do not help.
2. **The GP** is the most accurate. Its cost grows with N because prediction is O(N) per point for the mean and O(N²) for the variance, so it is the only model whose speed depends on N: about 0.3 ms per 1000 forecasts per 100 training rows.
3. **The MLP** is within 5 % of the GP's accuracy at N = 640 and **20× faster (0.022 s per decision)**, flat in N. It has no calibrated uncertainty (a constant CV std).

   If the budget shrinks, for example RL training with millions of forecasts, or a GP trained on ≫ 1000 rows, the MLP is the better choice. For a once-per-decision forecast, the GP's 0.33 s fits comfortably, and its predictive std feeds the decision honestly.
4. **Batching** the 27 routes into one call per shaper did not speed up the GP (its cost is set by N × queries), but it does for the cheap models (2–3×).
5. **Exact simulation** costs **69,000× more** than the deployed forecaster per core, and is still 17,000× slower on 4 cores.

## 7. `SurrogateForecaster` (for the decision layer)

```python
from twin_core.surrogate.forecaster import SurrogateForecaster
fc = SurrogateForecaster.load("data/sim/surrogate/forecaster.pkl")           # GP, N=640, with noise term
fc_clean = SurrogateForecaster.load("data/sim/surrogate/forecaster.pkl", noise=None)
forecasts = fc.forecast_many(routes, belief, 200, rng)    # one call for the whole candidate set
f = fc.forecast(route, belief, 200, rng)                  # the Forecaster protocol
f.p_exceed(15.0), f.swing_quantile(0.95), f.delivery_quantile(0.9), f.out_of_domain
```

**What it does:**
- It implements the decision layer's `Forecaster` protocol (`isinstance` check passes) and returns a `SurrogateSwingForecast`, a `SwingForecast` subclass with extra fields: `out_of_domain` (per sample), `peak_model_std_deg` and `n_simulated`.
- **Mapping:** for each belief sample (m, L, b), r = route.omega_n / √(g(1+m/m_q)/L) and ζ_d = route.zeta. D is the horizontal distance and T_m = route.duration.
- **Output semantics:**
  - peak swing = model draw + noise term;
  - delivery = model draw (noise-free, §2), `inf` beyond route duration + 6 s;
  - `peak_accel_mps2` is computed with a vectorised copy of `RouteSpec.peak_acceleration` (equal to 1e-12, tested), because the original costs 0.1–0.2 s per route.
- **Out of domain.** Samples outside the box (or routes with a height change) are **flagged, never silently extrapolated**. The policy is set by `on_out_of_domain`:
  - `"flag"` (default): forecast, set the mask and issue an `OutOfDomainWarning`;
  - `"raise"`: refuse;
  - `"simulate"`: answer those samples by exact `simulate_outcome` (slow, needs the config).
- `forecast_many` uses one set of belief samples for all routes (common random numbers), so routes are compared fairly.
- **Persistence:** pickle (same scikit-learn version, 1.9.1). The file is git-ignored and is rebuilt by the scripts.

## 8. Validation against exact simulation

**Set-up:**
- **13 held-out (route, belief) scenarios**: none of them is in the training design (`twin_core/surrogate/validation_cases.py`).
- Each is flown by the exact simulator for the same **40 belief samples**: 520 exact runs, 119 s per scenario.
- Shapers are designed the way a decision layer would, from the belief mean (ω = √(g(1+μ)/L), ζ = b/(2ω)), so the per-sample design error r comes from the belief.
- Two scenarios fly along +y and along the diagonal; three are flown with sensor noise.
- The surrogate forecast is its full predictive mixture (100 draws per belief sample).

| Scenario | Shaper, D, T_m | OOD | P(>15°) exact / surr. | p50 swing exact / surr. (deg) | p95 swing exact / surr. (deg) | delivery p50 exact / surr. (s) | delivery p90 exact / surr. (s) | GO exact / surr. |
|---|---|---|---|---|---|---|---|---|
| nominal_plain | none, 1.0 m, 1.5 s | 0 % | 1.00 / 1.00 | 19.5 / 19.8 | 20.3 / 20.6 | 2.76 / 2.79 | 3.24 / 3.01 | NO / NO |
| nominal_zv | zv, 1.0 m, 1.5 s | 0 % | 0.00 / 0.00 | 13.9 / 13.3 | 14.3 / 13.9 | 2.95 / 2.89 | 2.96 / 3.07 | GO / GO |
| nominal_zvd | zvd, 1.0 m, 1.5 s | 0 % | 0.00 / 0.00 | 9.7 / 9.7 | 9.9 / 10.0 | 2.73 / 2.92 | 2.73 / 3.04 | GO / GO |
| uncertain_zv | zv, 1.2 m, 2.0 s | 0 % | 0.00 / 0.00 | 11.5 / 10.7 | 13.0 / 12.4 | 3.22 / 2.99 | 3.34 / 3.35 | GO / GO |
| uncertain_plain | none, 0.6 m, 2.6 s | 0 % | 0.00 / 0.00 | 4.7 / 4.7 | 5.2 / 5.4 | 2.85 / 2.82 | 2.86 / 3.04 | GO / GO |
| light_fast_plain | none, 0.8 m, 1.2 s | 0 % | 1.00 / 1.00 | 26.7 / 27.2 | 28.2 / 29.0 | 6.82 / 5.78 | inf / 6.61 | NO / NO |
| heavy_long_zvd | zvd, 1.4 m, 3.0 s | 2 % | 0.00 / 0.00 | 5.4 / 5.5 | 5.4 / 5.9 | 3.89 / 3.93 | 3.89 / 4.17 | GO / GO |
| edge_zv | zv, 0.9 m, 1.8 s | 38 % | 0.00 / 0.00 | 10.4 / 10.5 | 10.8 / 11.1 | 3.03 / 2.85 | 3.08 / 3.08 | GO / GO |
| nominal_plain_y | none, 1.0 m, 1.5 s, +y | 0 % | 1.00 / 1.00 | 19.4 / 19.8 | 20.2 / 20.6 | 2.77 / 2.80 | 3.26 / 3.04 | NO / NO |
| nominal_zv_diag | zv, 1.0 m, 1.5 s, 45° | 0 % | 0.00 / 0.00 | 13.8 / 13.2 | 14.2 / 13.8 | 2.95 / 2.88 | 2.96 / 3.06 | GO / GO |
| nominal_plain_noisy | none, 1.0 m, 1.5 s, noise | 0 % | 1.00 / 1.00 | 21.2 / 20.3 | 23.7 / 24.1 | inf\* / 2.79 | inf\* / 3.01 | NO / NO |
| nominal_zvd_noisy | zvd, 1.0 m, 1.5 s, noise | 0 % | 0.15 / 0.10 | 12.0 / 11.9 | 16.8 / 16.5 | inf\* / 2.92 | inf\* / 3.04 | **NO / GO** |
| uncertain_zv_noisy | zv, 1.2 m, 2.0 s, noise | 0 % | 0.28 / 0.19 | 14.0 / 12.9 | 17.5 / 17.5 | inf\* / 3.04 | inf\* / 3.42 | NO / NO |

\* The noisy exact delivery is `inf` by the coordination rule of §2; the surrogate's noise-free delivery is the intended quantity.

GO means P(peak > 15°) ≤ 10 %, an illustrative rule. The Monte Carlo standard error of a 40-sample exact P(>15°) is about 0.06–0.07 near 0.15–0.3.

**Summary (`results/validation_summary.json`):**
- P(>15°): mean absolute error **0.011**, max 0.087.
- 95 % peak swing: mean error **0.35°**, max 0.73°.
- Per-sample noise-free peak RMSE: **0.44°**.
- Delivery p90: mean error 0.16 s.
- GO/NO-GO agreement: **12 / 13**.
- Cost: 119 s of exact simulation against 2.5 ms of surrogate per scenario.
- Moves along +y and the diagonal agree with the +x forecasts as well as +x itself does: the "direction is not an input" choice holds.

![validation ecdf](figures/fig10_validation_ecdf.png)

*Fig. 10. Distribution of the peak swing under the belief, exact (black, 40 samples) against the surrogate's predictive mixture (green), for every held-out scenario.*

![validation summary](figures/fig11_validation_summary.png)

*Fig. 11. Decision-level agreement: P(peak > 15°), the 95 % peak swing and the 90 % delivery time, exact against surrogate (bars: ±2 Monte Carlo standard errors of the exact estimate).*

## 9. Where the surrogate fails (honest discussion)

1. **Noisy shaped routes near the limit (the decision-relevant failure).** Shaped routes whose noise-free peak sits a few degrees below 15° fly with noise. There the surrogate's P(>15°) is lower than the exact value: 0.10 vs 0.15 and 0.19 vs 0.28.
   - Both gaps are within 1–1.2 Monte Carlo standard errors of the 40-sample exact estimate, but both lie on the unsafe side.
   - One verdict flips (ZVD: GO at 0.096 vs exact 0.15 ± 0.06, right at the 0.10 threshold).
   - **History:** the first LHS calibration of the noise term put only 36 runs in the 8–14° band, and the structural noise model then predicted 0.00 and 0.12. The targeted calibration and the quantile model reduced the gap to the present values.
   - **The physics behind the residual:** the noise effect depends on how long the deterministic swing stays near its peak (a shaped move spreads it over several lobes), which a function of p0 alone cannot know.
   - **Use:** treat forecasts with P(>15°) within ≈ ±0.1 of the GO threshold as "confirm by exact simulation" (the decision layer re-checks those routes with `simulate_outcome`), or add a margin.
2. **Slow deliveries of light, undamped, aggressive plain moves.** The surrogate is optimistic. In `light_fast_plain` the exact median is 6.8 s and 30 % exceed the 6 s horizon (`inf`), against 5.8 s and 1.5 % for the surrogate. The delivery time has half-period steps and a long tail that a stationary GP smooths over (Fig. 3b, the largest misses). Such moves are NO-GO by swing anyway, so the decision is unaffected here.
3. **A small bias near perfectly designed ZV moves.** At r ≈ 1 the ZV peak is about 0.6° low (nominal ZV: p95 13.9° vs 14.3°), and the surrogate's spread there is wider than the exact one. A 0.4° unsafe error at p95 would matter only within ≈ 0.5° of the limit.
4. **Delivery quantiles are slightly inflated for tight beliefs.** Each draw includes the GP's white noise (≈ 0.1–0.2 s, the staircase), while the exact delivery of a tight belief is almost constant. The p90 is high by 0.2–0.3 s, a conservative error.
5. **Extrapolation.** Errors grow 2–7× outside the box (§5), up to 10.7° for fast moves with long cables. The forecaster flags such samples (38 % of the `edge_zv` belief samples were flagged, and their forecasts happened to be good). A belief or route outside the box needs new data, not trust.
6. **GP σ is calibrated on average but not as a ranking.** It is fine for the predictive mixture, but it is not a reliable pointer to *where* the surrogate is wrong inside the box.
7. **DoE.** At these sizes a plain LHS is no better than random by φ_min; the gain is the maximin screening and the 1-D stratification. ζ_d turned out to be irrelevant and could be dropped.
8. **Scope.** The surrogate is only as good as the simulator it replaces:
   - no real flight data;
   - the assumed in-flight noise preset (to be replaced by P0 measurements, which also requires re-running the noise calibration);
   - thrust_scale = 1;
   - level, single-segment moves only.

   The noise term ignores the weak dependence of the noise maximum on window length (calibrated windows 7–10 s, decision windows 7–11.5 s). Timings are single-threaded on a shared laptop (±30 %), and fit times in `speed_accuracy.csv` are wall times under that load (unreliable).

**Which model to trust, for what:**
- **GP (deployed):** decisions inside the box, with predictive uncertainty.
- **MLP:** when speed matters more than calibrated uncertainty; nearly as accurate, 20× faster.
- **Polynomial / RBF:** quick trends only (≈ 1° and 0.4 s errors).
- **Nothing outside the box.**

## 10. Reproduce

```bash
.venv/Scripts/python experiments/surrogate_generate_data.py design          # 2100 runs, 37 min on 4 workers
.venv/Scripts/python experiments/surrogate_generate_data.py noise           # 288 paired runs, ~5 min
.venv/Scripts/python experiments/surrogate_study.py                          # models, figures, forecaster.pkl (~50 min on a shared CPU)
.venv/Scripts/python experiments/surrogate_generate_data.py noise_targeted  # 192 paired runs, needs forecaster.pkl
.venv/Scripts/python experiments/surrogate_study.py --noise-only            # refit the noise term with both noise sets
.venv/Scripts/python experiments/surrogate_generate_data.py validation      # 520 exact runs, ~7 min
.venv/Scripts/python experiments/surrogate_validate.py                       # §9
.venv/Scripts/python experiments/surrogate_study.py --figures-only          # redraw fig01, 06, 07, 08 from saved results
```

- **Re-running the study.** A full re-run of `surrogate_study.py` once all data exist gives the same models and the final noise term in one pass; `--noise-only` is the shortcut used here.
- **Data:** `data/sim/surrogate/` (git-ignored): `design`, `noise`, `noise_targeted` and `validation` `.parquet`, their `*_summary.json` and logs, and `forecaster.pkl`.
- **Results:** `docs/surrogate/results/` (`summary.json`, `model_comparison.csv`, `learning_curves.csv`, `extrapolation.csv`, `speed_accuracy.csv`, `validation.csv`, `validation_summary.json`).
- **Figures:** `docs/surrogate/figures/`.

**Code:**
- `twin_core/surrogate/`:
  - `domain.py`: input space and route mapping;
  - `doe.py`: maximin LHS;
  - `dataset.py`: pooled, resumable data generation;
  - `models.py`: polynomial, RBF, GP (with a fast predictor equal to scikit-learn's), MLP, log target, CV selection;
  - `noise.py`: noise worker, quantile, max and additive terms, CRPS;
  - `forecaster.py`: `SurrogateForecaster`;
  - `train.py`, `scores.py`, `validation_cases.py`.
- **Tests:**
  - `tests/test_surrogate.py`: fast, no data needed;
  - `tests/test_surrogate_trained.py`: the trained forecaster against fresh exact simulations; skipped if `forecaster.pkl` is absent.
- **Dependency:** `scikit-learn==1.9.1`, import-tested under Windows Application Control, including `sklearn.gaussian_process` and `sklearn.neural_network` (allowed).
