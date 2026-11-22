# The live twin (M4): the swing estimate during flight, and the swing guard

The course milestone M4 asks for "a synchronised twin with a working state estimator" that keeps the model synchronised with the live asset during flight. Before this step, the twin identified the payload (mass, cable length, damping) **after** landing, from a recorded log. Now the same swing filter runs **while the drone flies**. Every 100 Hz log row is used as it arrives, and the twin publishes the hidden swing angle with its uncertainty. When that angle threatens a limit during a move, the twin acts on the drone: it **slows the move down** (the first design commanded a hold, §3.1). This is the twin → asset "return arrow" of the proposal.

![SwingSim with the live twin: the swing chart shows the truth (dashed) and the twin's estimate with its ±2σ band, the dotted lines are the guard limit; the Live twin panel shows the estimate, NIS, latency, model and the swing guard](swingsim_live_twin.png)

*SwingSim at 1× after two aggressive moves (0.72 m diagonal in 1.2 s, then back in 1.0 s). The 15° guard (its first design) fired during each move (4 holds in total). Bottom left: truth dashed, twin solid with its ±2σ band, guard limits dotted.*

---

## 1. In plain words

- The accelerometer of the Crazyflie feels the pull of the string. When the bead swings toward +x, the string pulls the drone toward +x, and `acc.x` shows it (scaled by the mass ratio μ = m_p/m_q).
- The drone's own tilt also moves the bead: tilting accelerates the hook, and the bead lags behind. The tilt is known from the attitude estimate.
- So the twin runs a small pendulum model, **driven by the measured tilt**, and corrects it every 10 ms with the **measured acceleration**: a Kalman filter. The model's length, damping, mass ratio and sensor biases come from the last identification.
- The result is the swing angle in x and y, with a standard deviation σ that says how sure the twin is. A consistency test (NIS) checks that the measurements surprise the filter about as much as the filter expects. If they surprise it more, the model no longer fits: for example, the payload changed.
- If |θ̂| + 2σ goes above the limit (15° by default) while flying, the twin sends `hold`. The drone stops where it is instead of continuing a move that keeps pumping the swing.

## 2. How it works

### 2.1 Data path

```
simulated firmware (1 kHz tick)                                           browser
  │ log blocks imu/att/kin, 100 Hz, Crazyflie clock t_cf_ms                 ▲  twin_live, 50 Hz
  ▼                                                                         │
LogTap.sinks ──(batches ending with an imu row)──► queue ──► live-twin worker thread
                                                                  │ BlockAligner (online merge_blocks)
                                                                  │ AxisFilter x2 (Kalman), NIS, latency
                                                                  │ swing guard ──► session.handle(go_to | hold, source="twin")
                                                                  ▼
                                                     snapshot ──► telemetry `twin_live`, history, live_twin.parquet
```

- `twin_core/estimation/live_swing.py` holds the estimator. It is independent of SwingSim, so it can be fed by the radio bridge of a real flight (`feed(block, row)` with the radio bridge's rows).
- `swingsim/live.py` runs it inside the ground station:
  - a worker thread, so the 1 kHz runner thread only pays for a queue put;
  - the swing guard;
  - the telemetry block;
  - the recording of the estimates.
- The estimator reads **log rows only**, never the simulation truth. The truth is used only to grade it.

### 2.2 Model (per horizontal axis; `models/pendulum.SwingModel`, unchanged from Step 4)

State x = (θ, θ̇). Inputs u = (tilt τ, velocity v), held constant over each 10 ms step (zero-order hold). Output y = `acc.x` (or `acc.y`) in m/s².

$$\ddot\theta = -\omega_f^2(\theta + \tau) - b\,\dot\theta + \frac{D}{m_q L}\,v,\qquad \omega_f^2 = \frac{g(1+\mu)}{L}$$

$$y = \mu g\,(\theta + \tau) - \frac{D}{m_q}\,v + \beta$$

- **Discretisation:** zero-order hold through the augmented matrix exponential, giving x_{k+1} = Φ x_k + Γ u_k.
- **Process noise:** white angular acceleration of intensity q, giving Q = q [[Δt³/3, Δt²/2], [Δt²/2, Δt]].
- **Measurement noise:** r = σ_acc².

Kalman filter, one 10 ms grid row k:

| Step | Equations |
|---|---|
| predict (input of the previous row, ZOH) | x⁻ = Φ x + Γ u_{k−1}, P⁻ = Φ P Φᵀ + Q |
| innovation | ν = y_k − (C x⁻ + D u_k + β), S = C P⁻ Cᵀ + r |
| update | K = P⁻ Cᵀ / S, x = x⁻ + K ν, P = (I − K C) P⁻ |
| NIS | ε = ν² / S |

The live filter performs **exactly the operations of `identification.swing.kalman_filter`, in the same order**. A recorded flight replayed row by row therefore gives the offline filtered estimates bit for bit (tested, §4).

### 2.3 Aligning the log blocks online

Each block comes as its own packet, stamped with the Crazyflie clock. Offline, `merge_blocks` puts them on a 100 Hz grid:
- it uses `np.arange` in seconds, starting at the latest first sample;
- it takes, per block, the nearest sample within 6 ms (`pandas.merge_asof`, backward wins ties).

The firmware samples the blocks at phases 1/5/7 ms in each 10 ms period. So the grid row at a kin time T takes att from T − 2 ms and **imu from T + 4 ms**: a grid row is complete only when the next imu packet has arrived.

`BlockAligner` reproduces this online, **with the same float64 operations**:
- grid values as `np.arange` fills them: start, start + step, then start + i·((start + step) − start);
- backward/forward candidates;
- the tolerance test and the tie rule.

It emits a row as soon as no future packet can change it: blocks are periodic, so a packet comes at least 5 ms after the previous one of its block.

- Packets that arrive after their row was emitted are counted as **late** and dropped.
- A block that stays silent is declared missing after 40 ms of progress on the other blocks.

The float emulation matters. With the firmware phases, the imu sample exactly 6 ms before a grid row is **never** accepted offline: 0.006000000000000005 > 0.006. So a lost imu packet always leaves its grid row without a measurement. An integer-millisecond aligner would have accepted it and diverged from the offline filter (checked: 677 of 677 such cases are rejected offline).

### 2.4 Gaps (missing or late rows)

The semantics are those of the offline filter (`kalman_filter`, fixed by the coordinator on 2026-10-17):
- **a missing measurement** (no imu, or no tilt/velocity at that row): the update is skipped, so the step is predict only and the covariance grows;
- **a missing input**: the last valid value is held (zero-order hold), tilt and velocity separately;
- **the first row** is used whatever is missing (θ₀ = 0 if it cannot be computed).

The only difference is before the first valid input of a span. There the offline filter uses the first valid value of the whole span (a look-ahead), and the live filter uses the current row's value. The two differ only if the first two rows of a span both lack the same input.

A long outage is simply predicted through: σ grows, and the first measurements pull it back.

Grid rows during an outage are produced when data resumes, so the estimate is late but no step is skipped. The telemetry shows `stalled` when no estimate has come for 0.25 s while the simulation runs.

### 2.5 When the filter runs (gating)

The model needs a taut string. The filter starts when `stateEstimate.z` > L + 0.10 m, and stops below L + 0.05 m (hysteresis, against the ±3 cm position noise). Like `kalman_filter`, it starts from the first measurement:
- θ₀ = (y − β − D_v v)/(μg) − τ, θ̇₀ = 0;
- P₀ = diag(0.1², 1²).

### 2.6 Parameters: from the last identification, fixed during a flight

- "Identify last flight" (`swingsim/twin.py`) now also returns `live_params`, the full set the filter needs: L, b, μ, drag/m_q, the biases β_x and β_y, q, σ_acc, the innovation lag-1 correlation and the variance inflation.
- They are handed to the live twin and stored in `<data_dir>/live_params.json`, so they survive a restart.
- If an identification finishes during a flight, the new parameters are used **from the next take-off** (`pending_params` in the telemetry).

**Choice: no identification means no estimate.** Without identified parameters the twin reports `no_identification`, gives no angle, and the guard stays unarmed.

The 2-state filter cannot represent parameter uncertainty. A prior L "with large uncertainty" (e.g. a ruler value) would still give a narrow σ around a wrong angle, because the error would be in the dynamics, not in the state. The guard would then act on a confident wrong number. Representing the prior honestly needs a joint state-parameter filter (future work, §6).

### 2.7 Uncertainty and consistency

- **σ = √P_θθ**, the filter's own covariance. On the noisy test flight, 96.6 % (y) and 98.9 % (x) of the true angles lie within ±2σ.
- Step 4's AR(1) variance inflation ((1+ρ)/(1−ρ) ≈ 1.9) is needed for the *smoothed* swing. Applied to the *filtered* swing it gives ~100 % coverage, i.e. over-conservative, so it is off (`inflate_sigma`).
- **NIS monitor.** Over the last 2 s (n ≈ 400 scalar terms, both axes), the mean NIS of a consistent filter is χ²(ν)/ν. The innovations are correlated: the firmware's 30 Hz accelerometer filter gives ρ ≈ 0.3. For an AR(1) process, the sum of ε has variance 2n(1+ρ²)/(1−ρ²). So ν = n(1−ρ²)/(1+ρ²), with ρ from the identification. `consistent` means the window mean lies inside the two-sided 95 % bounds. The flag is `null` while the window is less than half full.
- The proposal re-identifies "whenever the NIS test fails". The flag exists; the automatic re-identification is not wired (§6).

## 3. The swing guard (in-flight action)

The guard was redesigned after a flight in SwingSim looked "frozen" (§3.1). It now acts only while a move is in progress, it measures the ambient swing of the hover and stays inactive below it, and its default action slows the move down instead of stopping the drone (§3.2 compares the two).

| Rule | Value |
|---|---|
| Trigger | max over x, y of \|θ̂\| + 2σ > limit (UI input, default **15°**, range 1–60°) |
| Only while | phase FLYING **and a move in progress** (a `go_to`/`hold` plan is running). Never on the ground, during the take-off (plan + 5 s), in the 5 s after a move, in hover, or during landing |
| Ambient swing | 95th percentile of \|θ̂\| + 2σ over the last 10 s of steady hover (at least 5 s of data). Steady hover starts 5 s after a take-off or a move: a move's residual swing is back at the hover level within ~2 s (6 seeds), and counting it would push the ambient above the limit |
| Limit not above the ambient | refused by `set_guard` ("choose a limit above N°"); if the ambient rises past a limit already set, the guard reports `inactive` and does nothing |
| Action `slow` (default) | re-plan the move in progress to **the same target** with duration max(2 × remaining time, 1.5 s): the drone keeps going but stops pumping the swing |
| Action `hold` (option) | HL go_to to the current position estimate with the current yaw, 1 s, **never `stop`** (the first design) |
| Per move | at most 2 actions per operator move (the twin's own re-plans continue the same move) |
| Rate limit | at most one action per 3 s of Crazyflie time (`cooldown_s`, 0.5–30 s) |
| Settling, freshness | only after the filter has tracked for 1 s (it starts from one noisy sample: σ ≈ 4°, \|θ̂\| + 2σ up to 23° at lift-off); not on an estimate older than 0.25 s |
| Flight context | from the command log (take-off, moves, landing and their durations), i.e. from what the ground station sent, so the same logic works with the real drone |
| Atomicity | the phase is re-checked under the simulator lock, together with the command, so the guard can never override a `land` sent a few ms earlier |
| Logging | the command is in the command log with `source: "twin"` and the reason (`action`, `metric_deg`, `limit_deg`, `axis`, `theta_deg`, `sigma_deg`, `e2e_ms`, and `slow_duration_s` for a slow-down), so it is in `meta.json` of a recorded flight; also a notice and a "SLOW-DOWN (T s)" or "HOLD" alert in the Live twin panel for 3 s |

Commands now carry their sender everywhere: `user` (the ground station), `autopilot` (the calibration hover), `twin` (the guard).

In the noisy hover of the test flight, |θ̂| + 2σ stays at **5.3° median, 10.7° at the 99th percentile, 11.4° max** (position-estimate noise keeps the bead swinging), so 15° does not trigger in hover. The 0.5 m diagonal move in 1.2 s reaches 22.5°, and 1.3 % of the airborne samples are above 15°.

### 3.1 Why it was redesigned: the "frozen rope"

With the first design (hold whenever \|θ̂\| + 2σ > limit while FLYING) and a 5° limit, the drone looked frozen in SwingSim. A reproduction (6.5 g bead on 0.30 m, assumed in-flight noise, limit 5°) showed:

- **13 holds in 42 s**, the first during the take-off; a 1 m move was cancelled 0.7 s after it started;
- each hold re-planned to the current position estimate, so the hover point wandered with the position noise (z 1.0 → about 1.18 m, y → −0.16 m);
- the abrupt stop of the move swung the bead to 36°.

The physics did not freeze: the bead moved in all 988 airborne samples (the string went slack in 35 of them and re-tensioned). The drone was being held. In hover the bead already swings 7–12° (\|θ̂\| + 2σ, 95th percentile) from the position-estimate noise, so a 5° limit fired at every cooldown, and a hold in hover cannot reduce a hover swing. With the redesigned guard the same scenario gives **0 actions** (the guard reports `inactive`: 5° is below the measured ambient of 8.1°) and both moves complete (x = 0.969 m, then 0.004 m).

### 3.2 Which action: hold or slow down (`experiments/guard_policy_study.py`)

![Swing guard policies: (a) true swing and (b) position for one seed, 1.5 s move; (c) peak swing minus no guard, per seed](guard_policy.png)

The same flight for every policy: the twin's identification of the stored identification flight (6.64 g, 0.304 m; truth 6.5 g, 0.30 m), assumed in-flight noise, take-off to 1 m, 15 s of hover, then a 1 m move in 1.5 s or 2.0 s; limit 15°; 20 noise seeds; true swing from the simulator's hidden state. A seed gives the same flight under every policy until the guard's first action, so each policy is compared with no guard seed by seed (paired).

| Move | Policy | Peak swing (median) | Δ peak vs no guard, median [95 % CI] | Seeds lower / higher | Arrived (±0.10 m) | Arrival (median) |
|---|---|---|---|---|---|---|
| 1.5 s | no guard | 26.2° | | | 20/20 | 1.76 s |
| 1.5 s | hold | 41.7° | +16.2° [+14.8, +16.7] | 0 / 20 | 0/20 | never |
| 1.5 s | **slow down** | **24.5°** | **−2.4° [−2.7, −0.9]**, p = 1·10⁻⁴ | 17 / 3 | 20/20 | 1.76 s |
| 2.0 s | no guard | 18.6° | | | 20/20 | 2.06 s |
| 2.0 s | hold | 36.2° | +16.6° [0.0, +19.7] | 0 / 11 | 4/20 | never |
| 2.0 s | slow down | 17.6° | 0.0° [−1.2, 0.0] (−0.5° where it acted), p = 0.008 | 8 / 0 | 20/20 | 2.06 s |

*p: Wilcoxon signed-rank test on the non-zero paired differences; CI: bootstrap of the median (10 000 resamples). On the 2.0 s move the guard acted in 16 of 20 seeds.*

- The guard acts 0.9–1.2 s into the move (median), when the drone brakes and the swing builds up.
- **Hold is harmful.** It reverses a drone that is still moving fast: in seed 1000 the setpoint carried it 0.62 m past the hold point and back, which pumped the swing to 44° and left the drone short of its target.
- **Slow-down helps a little.** −2.4° (9 %) on the 1.5 s move, with no cost in arrival time.
- After the move the ambient stays ≤ 13.1°, below the 15° limit, so the guard stays active for the next move.
- A reactive guard can only trim a swing the route has already created. Prevention (the move duration and the input shaping of the decision layer) is the main tool; the guard is a safety net.

## 4. Results

### 4.1 Live = offline, sample for sample (`tests/test_live_estimator.py`)

Noisy simulated flight, identified parameters, the 12.6 s analysis span (1259 grid rows):

| Case | max \|Δθ\| live − offline | Covariance | Skipped updates |
|---|---|---|---|
| all rows | **0.0** (bit for bit) | < 1e-12 | none |
| 2 % of each block's packets lost at random | < 1e-9 | < 1e-12 | the same rows as offline |
| with the height gate | < 1e-9 (vs offline started at the activation time) | | |

**Mutation checks** of the equivalence tests:
- predicting with the *current* row's input instead of the previous one: caught (0.0065 rad = 0.37°, an error the 3° tracking budget would never see);
- dropping the Q cross term: caught (also by the prediction-step unit test);
- a missing input becoming zero instead of being held: caught by the dropped-packet test only, as it should be.

### 4.2 Tracking the hidden swing on a new flight (`tests/test_live_estimator.py`)

The parameters were identified on one noisy flight: L = 0.2505 ± 0.0085 m for a true 0.25 m; m_p = 12.2 g for a true 12.0 g. The live filter then ran on a **different** noisy flight with larger moves: 0.5 m along x in 1.5 s, 0.5 m along y in 1.2 s, and 0.71 m diagonally back in 2 s. It was graded against the simulation's hidden truth over the 44 s airborne span, after the 1 s start-up.

| | θx | θy | Budget (proposal) |
|---|---|---|---|
| RMS error | **0.76°** | **0.87°** | ≤ 3° |
| max error | 2.7° | 3.4° | |
| inside ±2σ | 98.9 % | 96.6 % | ≈ 95 % |
| peak true swing | 12.6° | 21.0° | |

- NIS: mean **0.975**. Of the 22 non-overlapping 2 s windows, 20 (91 %) are inside the 95 % bounds; evaluated at every step (as the telemetry flag is), 96 % of the time.
- Median σ: 0.98°.
- With packet loss: see §4.4.

### 4.3 Real time in SwingSim (`tests/test_live_swingsim.py`, measurements at 1×, CPU shared with three other agents)

| Quantity | Measured |
|---|---|
| Pacing with the live twin on | **1.0000×** over 20 s (0.9997× without it, same conditions); test: ≥ 0.98× over a real WebSocket |
| Latency, sample → estimate available | mean **6.9 ms**, median 6.4, p95 **11.9**, p99 16.8, max 33 ms (2000 rows) |
| Latency, sample → guard's hold applied in the firmware | mean **9.1 ms**, median 8.5, p95 **15.1**, max 18.1 ms (40 holds of the first design; a slow-down takes the same path) |
| Compute cost, isolated | ~20 µs per log row (filter, alignment, guard) + ~33 µs per telemetry view (≤ 100 Hz): **≈ 1 % of one core** |
| Worker thread CPU in situ | 2–4 % of one core (includes 100 wake-ups per second; Windows charges thread time in 15.6 ms ticks) |

- About 4 ms of the latency is structural: the grid row at T needs the imu packet sampled at T + 4 ms.
- The rest is the thread hand-off. The worker waits for the GIL while the runner thread steps the simulator.

### 4.4 Robustness to packet loss (same flight, random loss on every block)

| Loss | RMS θx / θy | inside ±2σ (x / y) | NIS mean |
|---|---|---|---|
| 0 % | 0.76° / 0.87° | 98.9 % / 96.6 % | 0.975 |
| 2 % | 0.76° / 0.89° | 98.8 % / 97.2 % | 0.980 |
| 10 % | 0.78° / 0.90° | 99.0 % / 97.7 % | 0.967 |

Rows that miss a block are predicted only (272 of 4490 at 2 % loss, 1169 at 10 %). The estimate barely changes, because the 30 Hz-filtered accelerometer carries little new information between neighbouring 10 ms rows.

## 5. Latency budget against the proposal (≤ 100 ms in-flight monitoring and hold, p95)

The proposal's budget is ≤ 1/10 of the ≈ 1 s swing period. Success criterion 5 reads: "in-flight hold decision ≤ 100 ms end to end (95th percentile); time stamps from log to command".

| Stage | SwingSim (measured) | Real drone (projected; UNVERIFIED) |
|---|---|---|
| sample → packet at the PC | 0 (the row is produced in-process at its tick) | log task + radio + cflib: ~5–15 ms (measure: `t_cf_ms` vs arrival time after clock sync) |
| alignment wait (imu packet T + 4 ms) | 4 ms | 4 ms + radio jitter |
| hand-off + filter + guard | ~2–5 ms | same (same code) |
| hold command → firmware | < 1 ms (in-process, under the simulator lock) | radio uplink ~2–5 ms + HL commander tick ≤ 10 ms |
| **sample → hold, p95** | **15.1 ms** | **≈ 25–45 ms** |
| worst case with a silent block | + 40 ms (`max_wait_ms`) | + 40 ms |
| operator display | + ≤ 20 ms (50 Hz telemetry) + one browser frame | same |

Both stay inside the 100 ms budget with margin. The real-drone column is an estimate until the radio is measured in the lab (P0).

## 6. Limitations (honest list)

1. **Simulation only.** The real radio's latency, jitter and packet loss are not modelled in SwingSim, because the rows reach the twin in-process. The real-drone latency is projected (§5).
2. **Attitude input.** The simulator logs the true attitude quaternion. The real on-board EKF attitude has noise and bias, which enter the filter as an input error. The identification shares this limitation.
3. **Small-angle linear model.** The proposal planned a UKF. The linear Kalman filter is exact for the small-angle `SwingModel`, but at large swings the model departs from the nonlinear pendulum. On the test flight the largest error (3.4°) occurred at the 21° peak. A UKF (or EKF) on `PivotPendulum` is the next step for aggressive flights.
4. **Parameters are fixed during a flight** (from the previous identification).
   - A changed payload is seen only as NIS inconsistency.
   - The proposal's "re-identify whenever the NIS test fails" is not automated (the flag is there).
   - There is no online parameter estimation, and no prior when nothing is identified (by choice, §2.6).
5. **The guard trims, it does not damp.** A slow-down lowers the peak of an aggressive move by about 2° (§3.2) and a hold makes it worse. A shaped stop (ZV/ZVD) or a swing-damping controller belongs to the decision layer. The guard can send any command through `session.handle(..., source="twin")`.
6. **Phase and hold position come from the GCS side of the simulator.**
   - `hold` plans to the firmware's position estimate at command time, as SwingSim's `hold` always did.
   - A real GCS would send `go_to` with the last logged estimate (≤ 20 ms old, a few mm away).
   - The FLYING check uses the simulator's phase. A real GCS knows the commands it sent and the logged supervisor state.
7. **Gating by height.** Hovering below L + 0.10 m gives no estimate.
8. **Coverage and NIS figures** come from one deterministic flight per scenario (plus the development runs), not from a Monte Carlo over seeds.
9. **Load figure.** Windows' tick-based thread accounting makes the in-situ load figure coarse. The isolated cost (§4.3) is the reliable number.

## 7. Using it

- **Ground station.**
  - Fly a calibration hover and a recorded payload flight, then press "Identify last flight". The Live twin panel shows TRACKING from the next take-off.
  - The swing chart shows the truth dashed, the twin solid with its ±2σ band, and the guard limits dotted.
  - The guard has a toggle and a limit input. An action shows a toast and an alert in the panel (SLOW-DOWN or HOLD); the panel also shows the ambient swing and the action count.
- **Telemetry:** the `twin_live` block and the `twin_*` history columns (`docs/telemetry_schema.md`). Command: `set_guard`.
- **Recordings:** `live_twin.parquet` + `live_twin.json` next to each recorded flight. The guard's commands are in `meta.json` with `source: "twin"`.
- **Library** (e.g. a radio bridge or a replay):

```python
from twin_core.estimation import LiveParams, LiveSwingEstimator, replay, estimates_frame
params = LiveParams.from_dict(json.load(open("data/sim/swingsim/live_params.json")))
est = LiveSwingEstimator(params)
for block, row in radio_rows:          # row = [t_cf_ms, values...] as raw_columns(block)
    for e in est.feed(block, row, stamp=time.perf_counter()):
        print(e.t, e.theta, e.sigma, est.nis.state()["consistent"])
```

## 8. Files and tests

| File | Content |
|---|---|
| `twin_core/estimation/live_swing.py` | `LiveParams`, `AxisFilter`, `BlockAligner`, `NisMonitor`, `LiveSwingEstimator`, `replay`, `estimates_frame` |
| `swingsim/live.py` | `LiveTwin` (feed, worker, telemetry, recording), `SwingGuard`, `attach_live` |
| `swingsim/session.py` | command `source` tags, log-row sinks, services, save hooks, atomic notices, history columns |
| `swingsim/twin.py` | `live_params` from the identification, hand-over to the live twin, autopilot tags |
| `swingsim/static/` | Live twin panel, swing chart with ±2σ bands and limit lines |
| `tests/test_live_estimator.py` | filter algebra, gaps, late/out-of-order rows, reboots, gating, alignment vs `merge_blocks`, NIS bounds, live = offline (clean, gated, 2 % loss), tracking vs truth |
| `tests/test_live_swingsim.py` | source tags, no-identification status, tracking and recording, guard rules (only during a move: never on the ground, in take-off, hover, after a move or in landing; ambient swing measured, limits below it refused; slow-down keeps the target; ≤ 2 per move; cooldown; hold option), compute cost, reboot, real WebSocket at 1× (twin_live sane, pacing ≥ 0.98×, hold sample → command < 100 ms) |
| `tests/test_twin_hookup.py` | (extended) identification → live parameters → live twin, persisted; autopilot tags |
