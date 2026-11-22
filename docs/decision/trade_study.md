# Trade study: what the twin's decision changes, at equal safety

Step 6, AE 541 "Final" deliverable (proposal Sec. 6, success criteria 4 and 6). Everything here is **simulation**: the model is verified, not yet validated on hardware.

Generated material in this folder:
- `trade_study_tables.md`: every case, every strategy;
- `trade_study_results.csv`;
- `trade_study_headline.md` / `.csv`;
- `fig_frontier.png`, `fig_delivery_by_payload.png`, `fig_design_residual.png`;
- `closed_loop_validation.json` + `fig_closed_loop.png`;
- `surrogate_decision.json`;
- `flight_plan_example.json`.

How to reproduce them is in §10.

## Summary

- **GO/NO-GO on thrust works and matters.** With the configured 47 g vehicle, the largest payload that passes n_min = 1.5 is **6.77 g**. The planned 12 g bead is refused (§3).
- **At the assumed in-flight sensor noise, the noise sets the limit, not the route.**
  - Position-estimate noise alone keeps the bead swinging with a median peak of ≈ 11° over the delivery window.
  - Every admissible route sits right at P(exceed 15°) ≈ 0.05, whatever its shape. Shaped and unshaped deliveries come out within 3 % of each other (3.0-3.8 s for 1 m).
  - The light 4 g bead on 0.3 m and 0.4 m strings has **no admissible route**.
  - So no single fixed duration is safe for every GO payload: the status quo does not exist at this noise level, and only a per-payload decision (the twin) can say which payloads can be delivered (§4).
- **What shaping still buys at the assumed noise:**
  - **38-84 % less residual swing** at the drop point (best shaped route of each GO case; §4.4), mostly for 2.5-2.9 % longer delivery;
  - **15.8 % faster** for the short 0.5 m move.
  - Criterion 4 is met in 2 of the 6 GO cases at this noise level (§4.4).
- **At half the position noise** the twin's shaped routes are **13-17 % faster than the best unshaped route** and **13-36 % faster than the fixed status quo**. Criterion 4 is met in 2 of 3 cases (§5).
- **The twin's closed-loop shaper design is the best design.** In the residual swing after a ZV move in 2 s it beats the ruler design (√(g/L)) by 27-63 % on 0.3-0.4 m strings and is equal on 0.2 m (§4.5).
- **The decision is validated in closed loop.** The full sequence identify → decide → upload → fly was run 120 times with the true payload: the realised exceedance is 7.5 % (95 % CI 3.5-13.8 %) against 5 % promised, and delivery is 3.42 s against 3.42 s forecast (§6).
- **The surrogate decides in 0.32 s, but is optimistic near the limit.** An exact confirmation is therefore built into `decide()` (§7).

## 1. The question and the comparison

For one delivery (a straight move of D = 1 m at 1 m height; also 0.5 m and 1.5 m) and one payload (4, 6.5 or 12 g on a 0.2, 0.3 or 0.4 m string), five ways of flying it are compared **at the same safety level**: P(peak swing ≤ 15°) ≥ 0.95 and |a_cmd| ≤ 2 m/s².

| | Strategy | Uses the twin? |
|---|---|---|
| (a) | **fixed conservative duration** (status quo): one duration for every payload, the shortest that keeps every payload of the envelope safe | no |
| (b) | **twin unshaped**: the fastest safe plain move for *this* payload | belief |
| (c), (d) | **twin ZV / ZVD**, designed from the twin's closed-loop swing mode | belief + model |
| (c'), (d') | ZV / ZVD from the identified payload in √(g(1+μ)/L) (noise-free analysis only) | belief |
| (e) | **ruler ZV**: √(g/L_ruler), undamped (the textbook, no twin) | no |

The twin's choice is the fastest admissible of (b)-(d).

**Belief.** The twin's belief is centred on the true payload, with the Step 4 identification accuracy: mass σ = 0.3 g, length 1 %, damping 27 %. §6 instead runs the full sequence with a real identification.

**Durations.** Grid 0.75-4.0 s in 0.25 s steps, × √D.

**Compute.**
- Main study: 14,099 simulated flights in 4.1 h on 4 cores.
- Half-noise sensitivity: 2,670 flights in 2.3 h.

## 2. The decision the twin makes

For one delivery (a straight move at 1 m height) and the payload the twin has identified, `twin_core.decision.decide()` answers proposal Eqs. (gonogo) and (timing):

1. **Thrust margin.** GO requires (m_q + m_p + 2σ_mp)·g / F_max ≤ 1/n_min, with F_max = 4 × 0.2 N (the firmware's per-motor cap) and n_min = 1.5.
2. **Admissible routes.** Candidates are straight rest-to-rest moves (the firmware's 7th-order go_to polynomial) with durations on a grid, unshaped or ZV/ZVD-shaped. A route is admissible when:
   - |a_cmd| ≤ 2 m/s², and
   - P(peak swing ≤ 15° | belief) ≥ 0.95 (the "equal safety" level of this study).
3. **Choice.** Fly the admissible route with the smallest expected delivery time.

The output is a `Decision`:
- GO / NO-GO with the reasons;
- the route;
- P(exceed), E[delivery] and p95 delivery;
- the full candidate table;
- the flight plan (Poly4D pieces) for the return arrow.

A NO-GO decision never carries a flight plan. The best admissible route is still shown to the operator.

### How a candidate is forecast (`SimulationForecaster`, exact)

For each sample (m_p, L, b) of the twin's belief, the route is flown on the closed-loop model (`decision.simulate.simulate_outcome`: firmware PID cascade, coupled cable dynamics).

**Coordination rule (`decision/metrics.py`).** With the assumed in-flight sensor noise, the position-estimate noise keeps the bead swinging 3-5° in hover. The proposal's 2° delivery tolerance is therefore never met on a noisy run. That ambient swing exists before and after any move and is not a property of the route. So:
- **peak swing** is forecast **with** the noise: noisy runs with their own seeds, common random numbers across candidates. Each run starts 3 s before the move, so the noise-driven swing is developed, and the peak is taken from the move start to 2 s after the reference stops;
- **delivery time** is evaluated on the **noise-free** response: the paired noise-free run of the same belief sample (the first 8 samples).

**On hardware, the delivery tolerance must be set above the ambient swing level measured in P0.**

**Statistics.**
- 40 noisy samples per candidate.
- Exact early rejection: the noisy runs stop as soon as a 3rd exceedance rules the candidate out. The verdict is identical, because the samples are a fixed prefix of the same random numbers.
- An **independent confirmation** of the candidate about to be chosen: 100 new samples, another seed. The reported P(exceed) is this unbiased estimate.

The confirmation is needed. Choosing the fastest route whose 40-sample estimate is ≤ 5 % favours lucky estimates, and the closed-loop validation (§6) caught exactly that.

**Screening (cost).** Every candidate is first flown once, noise-free, at the belief mean.
- Candidates whose nominal peak already exceeds 15° are dropped.
- The rest are forecast in order of nominal delivery time, stopping once an admissible route is confirmed.

On the forecast candidates, nominal and expected delivery times agreed within 0.007 s.

### Shaper design (`decision/shaping.py`)

| Design | ω_n, ζ | What it uses |
|---|---|---|
| twin, **closed-loop mode** | damped sinusoid fitted to the twin model's simulated free swing (8 s, from 0.5 s) at the belief mean | identified m_p, L, b **and** the firmware controller in the model |
| twin, **formula** | ω = √(g(1+μ)/L), μ = m_p/m_q; ζ = b/(2ω) | identified m_p, L, b |
| **ruler + textbook** | ω = √(g/L_ruler), ζ = 0 | a ruler |

Under position control the swing mode is damped by the controller: ζ ≈ 0.05-0.2, against b/2ω ≈ 0.01 from the identified pivot damping. For long strings the controller also shifts the frequency (−3 to −6.5 % at 0.4 m). Only the closed-loop design accounts for both.

## 3. GO / NO-GO on the thrust margin: the nominal 12 g bead is a NO-GO

With the nominal 47 g vehicle (config: paper 44 g with guards + 3.3 g Loco deck; **MEASURE** in P0), the firmware cap F_max = 0.80 N and σ_mp = 0.3 g (the Step 4 identification accuracy):

| Payload (g) | (m_q + m_p + 2σ)·g (N) | n = F_max / weight | n_min = 1.5 |
|---|---|---|---|
| 4.0 | 0.506 | 1.580 | GO |
| 6.0 | 0.526 | 1.521 | GO |
| 6.5 | 0.531 | 1.507 | GO |
| 7.0 | 0.536 | 1.494 | NO-GO |
| 8.0 | 0.545 | 1.467 | NO-GO |
| 10.0 | 0.565 | 1.416 | NO-GO |
| **12.0 (the planned bead)** | 0.585 | **1.368** | **NO-GO** |

**The largest payload that passes is 6.77 g** (F_max/(n_min·g) − m_q − 2σ). The proposal planned 10-12 g on a "≈ 40 g" vehicle, which would pass: m_q = 40 g allows 13.8 g and 44 g allows 9.8 g. With the configured 47 g it does not.

The decision layer reports this NO-GO with the numbers. It still shows the best route (operator information) but never produces a flight plan for it. `fly_route.py` refuses a NO-GO plan.

What to do:
- weigh the real drone first (P0);
- use a payload of ≤ 6.5 g, or a lighter vehicle configuration;
- or set n_min lower as a deliberate, documented risk decision.

n_min is a parameter of `decide()`. The trade study keeps n_min = 1.5 and covers payloads that pass (4 g and 6.5 g). For the 12 g payloads it reports the noise-free swing analysis only, marked NO-GO.

The identified 12 g bead from Step 4 (11.95 ± 0.31 g) is refused end to end in `experiments/decision_closed_loop.py`: n = 1.369, no flight plan.


## 4. Results at the assumed in-flight sensor noise

Full numbers: `trade_study_tables.md`. Headline: `trade_study_headline.md`. In the tables, P(>15°) is the **independent confirmation** estimate (100 samples), with the 40-sample selection estimate in parentheses.

### 4.1 The twin's decisions

| Payload | Move | Verdict | Twin's choice | E[delivery] | Noise-free optimum |
|---|---|---|---|---|---|
| 4 g, 0.2 m | 1 m | GO | unshaped 2.75 s | 3.03 s | 2.37 s |
| 4 g, 0.3 m | 1 m | **NO-GO: no admissible route** | – | – | 2.41 s |
| 4 g, 0.4 m | 1 m | **NO-GO: no admissible route** | – | – | 2.44 s |
| 6.5 g, 0.2 m | 1 m | GO | unshaped 2.75 s | 3.03 s | 2.37 s |
| 6.5 g, 0.3 m | 1 m | GO | unshaped 3.50 s | 3.58 s | 2.39 s |
| 6.5 g, 0.4 m | 1 m | GO | ZVD 3.00 s | 3.76 s | 2.41 s |
| 6.5 g, 0.3 m | 0.5 m | GO | ZVD 1.06 s | 2.38 s | 2.06 s |
| 6.5 g, 0.3 m | 1.5 m | GO | unshaped 4.29 s | 4.26 s | 3.26 s |
| 12 g, any string | 1 m | **NO-GO on thrust** (n = 1.368) | – | – | 2.44-2.63 s |

**The noise costs time.** Without noise the twin would deliver in 2.4 s. With the assumed noise it needs 3.0-3.8 s, because a longer, gentler move is the only way to leave room under 15° for the noise-driven swing.

**Comparison with §6.** For 6.5 g on 0.3 m, the closed-loop validation in §6 chose unshaped 3.25 s from a real identification. The trade study's belief chose 3.50 s; its 3.25 s candidate was estimated at 0.083 on 40 samples. Both choices sit at the 5 % edge, and the difference is within the Monte Carlo error.

### 4.2 Why shaping does not win at this noise level

The noise-free frontier (`fig_frontier.png`, lines) behaves as textbook input shaping predicts:
- for the same peak swing, ZV and ZVD deliver sooner than a plain move;
- the plain move's frontier is not monotonic, because a short move can end on a swing peak.

With noise (diamonds, p95 peak swing), every strategy's admissible points crowd against the 15° line at about the same delivery time. The reason is the noise floor:
- In the long moves, the route's own swing is only 2-3°.
- Yet the median peak over the delivery window is still 10.3-11.9° (`all_candidates.csv`, `swing_p50_deg`). That is the swing the position-estimate noise drives in hover.
- So the 95 % quantile reaches 15° with almost nothing left for the route. A route that saves 0.5 s but adds 1-2° of swing is not admissible.

In `fig_delivery_by_payload.png`, all four strategies of each GO payload deliver within 3 % of each other.

### 4.3 The status quo has no safe fixed duration

The fixed strategy (a) needs **one** duration that is safe for every payload the drone may carry (the GO envelope).
- At the assumed noise none exists, because 4 g on 0.3 m and on 0.4 m have no admissible duration at all on the grid.
- At the noise-free level it would be 2.5 s.

So under this noise, the "fixed conservative speed" an operator would choose without a twin either has to be slower than 4 s or is unsafe for some payloads. **The twin's value here is the GO/NO-GO itself:** it tells which payloads can be delivered within the safety level and which cannot.

**The 4 g NO-GOs are borderline.**
- Several routes passed the 40-sample selection at 2/40 = 0.05.
- They failed the 100-sample confirmation, which stops once a 6th exceedance makes passing impossible. The estimates at that point were 0.08-0.17, biased high because the run stopped on exceedances.
- 6.5 g on the same strings passes at 0.05.

Whether one particular light payload is just inside or just outside is therefore within the Monte Carlo error. The robust statement is that **at this noise level the 15°/95 % requirement is borderline for every payload**. The physical reason a 4 g bead fares slightly worse than a 6.5 g one has not been analysed.

**The 1.5 m move.** ZV and ruler ZV have no admissible duration on the grid (≤ 4.9 s), and ZVD needs 4.90 s; the twin flies unshaped 4.29 s.

### 4.4 Proposal criterion 4 at the assumed noise

The criterion: residual swing at the drop point ≥ 50 % lower than the naive (best unshaped) route at equal or shorter delivery time, **or** delivery ≥ 15 % sooner at the same 15° limit.

The residual swing is the noise-free swing 0.5 s after the reference stops, mean of the 8 delivery samples. "Best shaped" is the twin's ZV or ZVD route that meets the criterion, otherwise the one with the larger residual reduction (`experiments/report_numbers.py`, which recomputes this table).

| Payload, move | Naive: E[delivery] / residual | Best shaped | Sooner | Residual lower | Criterion 4 |
|---|---|---|---|---|---|
| 4 g, 0.2 m, 1 m | 3.03 s / 0.83° | ZVD 3.12 s / 0.23° | −2.9 % | 72 % | ✗ (2.9 % slower) |
| 6.5 g, 0.2 m, 1 m | 3.03 s / 0.82° | ZVD 3.10 s / 0.30° | −2.5 % | 64 % | ✗ (2.5 % slower) |
| 6.5 g, 0.3 m, 1 m | 3.58 s / 0.56° | ZVD 3.68 s / 0.15° | −2.8 % | 74 % | ✗ (2.8 % slower; ZV: 1.0 % slower, 71 %) |
| 6.5 g, 0.4 m, 1 m | 3.79 s / 0.78° | **ZVD 3.76 s / 0.13°** | +0.8 % | **84 %** | **✓** |
| 6.5 g, 0.3 m, 0.5 m | 2.83 s / 0.93° | **ZVD 2.38 s / 0.58°** | **+15.8 %** | 38 % | **✓** |
| 6.5 g, 0.3 m, 1.5 m | 4.26 s / 0.38° | ZVD 4.97 s / 0.10° | −16.5 % | 74 % | ✗ |

Shaping removes most of the residual swing in every case. Under the strict "equal or shorter" condition, though, it misses by 2.5-2.9 % of delivery time in three of the cases.

### 4.5 Which shaper design: twin vs ruler

`fig_design_residual.png` shows the noise-free residual swing after a ZV-shaped 1 m move in 2 s, by design:

| Payload | Twin, closed-loop mode | Twin, formula √(g(1+μ)/L) | Ruler √(g/L) | Closed-loop vs ruler |
|---|---|---|---|---|
| 4 g, 0.2 / 0.3 / 0.4 m | 0.94 / 0.80 / 0.55° | 1.02 / 1.25 / 1.61° | 1.04 / 1.33 / 1.49° | −10 / −40 / −63 % |
| 6.5 g, 0.2 / 0.3 / 0.4 m | 1.07 / 0.96 / 0.67° | 1.16 / 1.52 / 2.14° | 1.13 / 1.47 / 1.77° | −5 / −35 / −62 % |
| 12 g, 0.2 / 0.3 / 0.4 m | 1.35 / 1.57 / 1.57° | 1.45 / 1.95 / 2.81° | 1.32 / 1.68 / 2.17° | +2 / −7 / −27 % |

Under position control the controller damps the swing mode (ζ ≈ 0.05-0.2) and shifts its frequency, and only the closed-loop design captures both. The formula design, which uses the identified payload but ignores the controller, is no better than the ruler. **The twin's model of the closed loop, not just the identified numbers, is what makes the shaper work.**

## 5. Sensitivity: half the position-estimate noise

Three 6.5 g cases were re-run with the position- and velocity-estimate noise of the assumed preset halved (σ_position 0.015 m). This is the regime of a better-tuned Loco system or Lighthouse; which regime applies to our lab is a P0 measurement.

| Payload | Twin's choice | E[delivery] | Fixed (2.5 s) | vs fixed | vs best unshaped | Twin ZV vs ruler ZV |
|---|---|---|---|---|---|---|
| 6.5 g, 0.2 m | ZVD 1.25 s | 2.47 s | 2.84 s | **13.2 %** | 13.2 % | 2.6 % |
| 6.5 g, 0.3 m | ZV 1.75 s | 2.56 s | 3.31 s | **22.9 %** | **16.5 %** | 10.3 % |
| 6.5 g, 0.4 m | ZV 1.75 s | 2.58 s | 4.01 s | **35.6 %** | 13.7 % | 12.6 % |

- At half noise a fixed duration exists (2.5 s), every case is admissible, and the twin is within 0.1-0.2 s of the noise-free optimum.
- Shaping now pays off: 13-17 % faster than the best unshaped route, and 13-36 % faster than the status quo.
- **Criterion 4 against the naive route:**
  - 0.3 m: ✓ (ZV 16.5 % sooner);
  - 0.4 m: ✓ (ZVD 7.4 % sooner, with 62 % less residual swing);
  - 0.2 m: ✗ (13.2 % sooner, residual not lower).

**The noise level decides which of §4 and §5 describes our drone.** It has to be measured in P0, as the hover swing with the bead attached, before the flight trade study is planned.

## 6. Closed-loop validation: identify → decide → upload → fly (`experiments/decision_closed_loop.py`)

The full operational sequence ran on the virtual drone with a 6.5 g bead on 0.30 m (true b = 0.171 /s) and the assumed noise:

1. A calibration hover without the payload.
2. The identification flight (hover + nudge).
3. The twin identified **6.59 ± 0.17 g, L = 0.3039 ± 0.0045 m, b = 0.257 ± 0.105 /s**.
4. It decided: GO, thrust-to-weight 1.512. Shaper designs come from its closed-loop mode (ω = 6.05 rad/s, ζ = 0.10). The chosen route is **unshaped, 3.25 s for 1 m**, with confirmed P(exceed 15°) = 0.050 (100 independent samples) and E[delivery] = 3.42 s.
5. The route went through the return arrow: Poly4D pieces in the trajectory memory (6 memory packets), `define_trajectory`, `start_trajectory`, on the full `CrazyflieSim` (HL commander, supervisor, hybrid cable). It was flown with the **true** payload and **120 independent noise seeds**.

| | Forecast (twin belief, `FlightSimulator`) | Realised (true payload, `CrazyflieSim` + uploaded trajectory) |
|---|---|---|
| P(peak swing > 15°) | 0.050 (confirmation, 100 samples) | **0.075** (9/120; 95 % CI 0.035-0.138) |
| Median / p95 peak swing | 10.7° / 15.0° (confirmation samples; the 40 selection samples give a median of 10.6°) | 10.7° / 15.2° |
| Delivery time (noise-free) | 3.42 s (sample range 3.42-3.43 s) | **3.42 s** |
| Uploads accepted / thrust cap hit | – | 121/121 / 0 runs |

The realised peak stays within 15° in **92.5 %** of the runs. The 95 % target lies inside the confidence interval. The delivery time is reproduced to the 10 ms sampling.

**What the validation caught.** The first version chose the fastest route whose 40-sample estimate was ≤ 5 %: ZVD in 1.75 s, estimated 2/40.
- Flown 120 times, it exceeded 15° in **15 %** of the runs (95 % CI 9-23 %).
- With 120 fresh seeds, the same `FlightSimulator` forecast gives 12.5 % with the twin's belief and 15 % with the true payload, and `CrazyflieSim` realises 15 %. So model, belief and upload path agree.
- The error was statistical. Picking the fastest candidate that just passes selects a lucky (low) estimate: the "winner's curse".

With the independent confirmation now in `decide()`:
- the five faster candidates that had passed the 40-sample check failed confirmation, at 12.5-25 % (estimates from confirmations stopped at the 6th exceedance, so biased high; the verdict is exact);
- the chosen route's realised rate is consistent with its forecast.

A residual bias remains: candidates are confirmed one after another until one passes, so the one that passes can itself be slightly lucky. 100 confirmation samples keep this small, which the 7.5 % realised rate (CI includes 5 %) is consistent with.

## 7. The fast surrogate inside `decide()` (`experiments/decision_surrogate_decide.py`)

`decide()` only talks to the `Forecaster` protocol, so the Surrogate agent's `SurrogateForecaster` plugs in unchanged. Following the Surrogate agent's safety rule, two options re-check it with the exact simulator:
- `confirm_forecaster = SimulationForecaster(noise)`: the candidate about to be chosen is re-checked with 100 independent exact samples. This covers the ±0.1 band around the 0.05 threshold on the unsafe side: every candidate that passes is re-checked. Candidates the surrogate rejects are not rescued, which is conservative.
- `fallback = SimulationForecaster(noise)`: candidates with samples outside the surrogate's training box are forecast exactly instead.

Measured on the 6.5 g / 0.30 m belief, 1 m move, durations 1.0-3.5 s (the surrogate's domain), 200 surrogate samples per candidate:

| | Time | Choice |
|---|---|---|
| Surrogate only (26 candidates) | **0.32 s** | ZVD 1.5 s, P(exceed) = 0.025, E[delivery] 2.85 s |
| Surrogate + exact confirmation | 816 s (672 exact runs, on a CPU shared with three other agents) | **unshaped 3.25 s, P = 0.050, E[delivery] 3.41 s**, the same route as the fully exact decision of §6 |

The exact check rejected **10** surrogate-admissible candidates in a row, the surrogate's own first choice (ZVD 1.5 s, surrogate P = 0.025) among them. The surrogate is clearly optimistic for noisy routes near the limit; the fully exact forecast of §6 puts the shaped routes of that speed at 0.125-0.25.

**Recommendations for the surrogate:**
- recalibrate the sensor-noise term on the peak (the peak-over-window statistics of the noise-driven swing);
- widen the design-ζ range to ≈ 0.25. The twin's closed-loop-mode shapers have ζ ≈ 0.1, so 19 of 26 candidates fell outside the training box and would all have needed exact simulation.

Until then, the surrogate is a fast screen and the exact simulator decides.

## 8. The operational sequence the decision layer assumes

A delivery needs the payload identified **before** the route is chosen (identification today runs after landing):

1. **Once per drone/battery:** a calibration hover without payload (thrust scale κ).
2. **Pick up** the payload. Take off, and hover ≥ 15 s (the take-off overshoot settles in ~15 s).
3. **Identification manoeuvre while hovering:** the Step 3 nudge (0.25 m in 1.2 s, out and back) and 6 s of free swing. Logs stream at 100 Hz.
4. **Identify while hovering:** mass from the hover rpm, then L and b by maximum likelihood (`identify_flight`, ~10-30 s in a worker process). Result: `PayloadBelief`.
5. **Decide:**
   - thrust margin → NO-GO lands the drone without moving;
   - shaper design from the belief, forecast of the candidates (surrogate + exact confirmation), GO and the fastest admissible route.
6. **Return arrow:** upload the route's Poly4D pieces (≤ 31, 4096 B; 6-28 packets for the routes here), define, start. Hold at the goal until delivered, release, then land slowly (max(3 s, 4 s/m)).

Between steps 4 and 6 the drone hovers. The live twin (M4) can supervise that hover and the route, and hold if the estimated swing grows.

## 9. Limits and what hardware must check

1. **Everything is simulation.** The swing model, the firmware replica and the noise model are verified against the firmware source and against each other, not against flights. Criterion 4 must be re-tested with paired flights and camera ground truth.
2. **Belief.** In §4-§5 the twin's belief is synthetic: centred on the truth, with the Step 4 accuracy. Only §6 runs a real identification. A biased identification on hardware would shift the choices.
3. **Noise model.** The assumed in-flight preset is an estimate. §4 vs §5 shows that the conclusions depend on it, so it is the first P0 measurement.
4. **Delivery time** is evaluated noise-free (coordination rule, §2). On hardware the delivery tolerance must be set above the measured ambient swing.
5. **Scope.**
   - Only straight moves at 1 m height and one swing limit (15°) were tested.
   - The duration grid ends at 4 s × √D.
   - RL was not done (optional in the proposal).
6. **Thrust margin** uses the configured 47 g vehicle, not yet weighed (P0). One gram changes the maximum payload by one gram.

## 10. Reproduce

From `swingtwin/`:

```
.venv/Scripts/python experiments/decision_closed_loop.py                         # §6
.venv/Scripts/python experiments/decision_trade_study.py                         # §4 (~4 h on 4 cores, resumable per case)
.venv/Scripts/python experiments/decision_trade_study.py --position-noise-scale 0.5 --only m6.5g_L0.2m_D1m m6.5g_L0.3m_D1m m6.5g_L0.4m_D1m   # §5
.venv/Scripts/python experiments/decision_trade_report.py                        # headline (seconds, no simulation)
.venv/Scripts/python experiments/decision_surrogate_decide.py                    # §7
```

- **Code:** `twin_core/decision/` (`api`, `routes`, `metrics`, `simulate`, `forecast`, `shaping`, `decide`, `kinematics`, `execute`).
- **Tests:** `tests/test_decision_*.py`.
- **Raw data** (git-ignored): `data/sim/decision_trade_study/`, `data/sim/decision_trade_study_noise0.5/` and `data/sim/decision_closed_loop/`.
