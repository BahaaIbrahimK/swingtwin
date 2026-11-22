# SwingTwin / SwingSim — Developer Handbook

This handbook is for anyone, including us later, who picks this code up again. It covers what was built, where each part lives, how to run it, how to extend it, and what is still an assumption.

- **Project:** AE 541 *Digital Twin in Modern Engineering* (KFUPM), capstone, team of two.
- **Asset:** a Bitcraze Crazyflie 2.1 Brushless carrying a bead on a string (cable-suspended payload), flown with Loco positioning.
- **History:** day-by-day entries, test results and every bug found are in `../WORKLOG.md` (one folder above this repository).
- **Status (2026-10-18):** Steps 1–6 and the trade study built; 383 tests in 37 files (plus the report scripts' tests). Step 6 added the decision layer, the surrogate, the live twin and the SysML content. Everything here is verified in simulation only; no real-drone data has been used yet (see §9).

---

## 1. What exists, in one picture

```
                         configs/cf21bl_swingtwin.yaml  (every parameter, with its source)
                                         │
   ┌─────────────────────────────────────┼──────────────────────────────────────────────┐
   │ VIRTUAL DRONE  (twin_core/models, twin_core/firmware, twin_core/sim)                 │
   │                                                                                      │
   │  physics (Newton, 1 kHz)                firmware replica (crazyflie-firmware 2026.08)│
   │  - rigid body + quaternion              - HL commander + planner (takeoff/go_to/land)│
   │  - bead on a cable: taut / slack        - supervisor (arming, LOCKED, CRASHED, ...)  │
   │  - floor contact (legs, bead)           - PID cascade, mixer, battery compensation   │
   │  - motors (paper thrust curve, lag)     - IMU filters, DShot, RPM telemetry          │
   └──────────────┬───────────────────────────────────────────────────┬──────────────────┘
                  │ log blocks, 100 Hz, real Crazyflie names/units     │ hidden truth
                  │ (identical to what the radio bridge records)       │ (sim only)
                  ▼                                                    ▼
      twin_core/io_flight.py  ── flight folder on disk ──►  used only to grade the twin
                  │
                  ▼
   ┌──────────────────────────────── THE TWIN (twin_core/identification) ─────────────────┐
   │ windows.py  find a steady hover + analysis span                                      │
   │ mass.py     payload mass from hover RPM vs a no-payload calibration hover            │
   │ swing.py    cable length + damping (Kalman filter + maximum likelihood),            │
   │             hidden swing angle (RTS smoother), all with uncertainty                  │
   └──────────────────────────────────────────────────────────────────────────────────────┘
                  ▲
   swingsim/  real-time ground-station app (browser) that flies the virtual drone,
              records flights and runs the twin ("Calibration hover", "Identify last flight").
```

Step 6 closes the loop around this picture:
- **Live twin** (`twin_core/estimation/`, `swingsim/live.py`): the same filter runs on every 100 Hz row during the flight, with a swing guard that slows a move down when the swing estimate passes the limit.
- **Decision layer** (`twin_core/decision/`): forecasts each candidate route's swing under the twin's belief, decides GO/NO-GO and the fastest safe route, and uploads it to the drone as a trajectory (the return arrow).
- **Surrogate** (`twin_core/surrogate/`): makes those forecasts fast enough for online use.

Two simulators share the same physics and firmware code:

| | `twin_core/sim/simulator.py` (`FlightSimulator`, Step 2) | `twin_core/sim/crazyflie.py` (`CrazyflieSim`, Step 5) |
|---|---|---|
| Starts | in steady hover | on the floor: arm → take off → land |
| Commands | a position reference function (`protocol.py`) | the firmware HL commander (`takeoff`, `go_to`, `land`, `stop`, `hold`) |
| Payload | always taut (`models/dynamics.py`) | taut or slack, bead rests on the floor (`models/hybrid.py`) |
| Supervisor | none | full replica (arming, LOCKED, CRASHED, landed, watchdog) |
| Used by | experiments of Steps 3–4, Monte Carlo, showcase | SwingSim app, cflib facade, flight scripts |

Airborne with a taut cable, the two agree to 1e-9 (tested).

---

## 2. Quick start (Windows, Git Bash, from the repository root)

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements/core.lock.txt
.venv/Scripts/python -m pip install -e .
.venv/Scripts/python -m pytest -q                        # 383+ tests, ~5 min serial (-m "not slow" skips Monte Carlo)

.venv/Scripts/python -m swingsim                          # ground-station app → http://localhost:8765
.venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri sim://cf21bl
.venv/Scripts/python experiments/virtual_nudge_experiment.py          # Step 3: design + rehearse the lab flight
.venv/Scripts/python experiments/identify_flight.py --monte-carlo 20  # Step 4: identify + uncertainty statement
.venv/Scripts/python experiments/export_showcase.py                   # rebuild the results page
```

**Environment notes (learned the hard way):**
- Python **3.12** is required, because numpy 2.5 / scipy 1.18 need it.
- **Windows Application Control** blocks unknown DLLs. **Pillow 13.0.0** was blocked, so `pillow==12.3.0` is pinned. Import-test every new compiled dependency (`websockets==15.0.1` was checked and is allowed).
- **Docker is not installed** on the development laptop. It is needed for M5 (containerised deployment) and for the InfluxDB/Grafana pipeline.
- `requirements/core.txt` lists the direct dependencies; `requirements/core.lock.txt` freezes the exact versions the tests were run with. `tests/test_environment.py` fails if the two drift.
- The radio side is in the same environment: `cflib==0.1.34` accepts numpy 2.5 / scipy 1.18 (an early plan kept it separate because older cflib pinned old ones) and pins `packaging~=25.0`. Its libusb DLL was import-tested (Application Control allows it). `tests/test_cflib_real_api.py` checks the sim facade against this cflib (signatures, log types, trajectory bytes).

---

## 3. Repository map

| Path | What it is |
|---|---|
| `twin_core/__init__.py` | Frame and unit conventions (read first) |
| `twin_core/models/params.py` | `VehicleParams`, `PayloadParams`, `GroundParams`, `RotorLayout`, `load_config`; thrust/torque cubic in rotor speed with the low-speed quadratic branch |
| `twin_core/models/dynamics.py` | `CoupledDynamics`: 3-D drone + taut-cable point mass. Tension solved exactly from the constraint; hook offset, pivot friction, payload drag, body drag, motor lag, spin-up yaw torque; `rk4_step`, fast scalar path |
| `twin_core/models/hybrid.py` | `HybridDynamics`: taut ↔ slack cable, bead as a free particle, inelastic re-tension, floor contact |
| `twin_core/models/contact.py` | `GroundContact`: four legs + bead, spring-damper + regularised Coulomb friction |
| `twin_core/models/pendulum.py` | Discipline 2 on its own: `PivotPendulum` (nonlinear, for co-simulation) and `SwingModel` (small-angle, tilt → swing → specific force, used by the twin) |
| `twin_core/models/actuators.py` | `EscMotorModel`: DShot throttle → motor voltage → thrust (firmware cubic) → rotor speed |
| `twin_core/models/trajectory.py` | `RestToRest` 7th-order go_to reference, `Hold` |
| `twin_core/models/rotation.py` | Quaternion helpers (scalar-last, like the Crazyflie logs) |
| `twin_core/firmware/constants.py` | Every firmware constant with file:line (gains, limits, thrust mapping, idle) |
| `twin_core/firmware/filters.py`, `pid.py` | `lpf2p` and `pidUpdate` replicas |
| `twin_core/firmware/controller_pid.py` | PID cascade: position 100 Hz → velocity → attitude 500 Hz → rate; legacy pitch sign; setpoint modes; mode-change reset |
| `twin_core/firmware/power_distribution.py` | Legacy mixer, battery compensation (cubic inversion), equal-reduction cap, idle floor, DShot |
| `twin_core/firmware/planner.py`, `hl_commander.py` | Planner state machine, `poly7_nojerk`, piecewise trajectories; HL takeoff/land/go_to/stop at 100 Hz |
| `twin_core/firmware/supervisor.py` | Supervisor state machine (arming with RPM check, flying hysteresis, landed, LOCKED, CRASHED, watchdog) |
| `twin_core/firmware/stabilizer.py` | `Stabilizer`: the order of operations inside one 1 kHz tick |
| `twin_core/sensors/log_schema.py` | The log blocks (`imu`, `mot`, `att`, `kin`) with firmware names, raw units, ≤ 26 bytes; `to_si`, `merge_blocks` |
| `twin_core/sensors/models.py` | IMU (through the firmware filters), DShot RPM quantisation, estimator noise; `SensorNoise.from_logged`, `NOISE_PRESETS` |
| `twin_core/sim/simulator.py` | `FlightSimulator` (Step 2 closed loop, starts in hover) |
| `twin_core/sim/crazyflie.py` | `CrazyflieSim`: the full virtual drone from the floor (HL commander + supervisor + hybrid physics) |
| `twin_core/sim/cflib_facade.py` | `SyncCrazyflie`, `LogConfig`, `SyncLogger`, `open_sim_link`: cflib 0.1.34 signatures, so a flight script runs on `sim://` or `radio://` |
| `twin_core/sim/recorder.py` | `FlightRecorder`: saves a session (logs + truth + commands) in the flight format |
| `twin_core/io_flight.py` | `save_flight` / `load_flight`: one flight folder (Parquet per block + `meta.json` + `truth.parquet` in sim) |
| `twin_core/protocol.py` | `FlightProtocol`, `GoTo`, `HoldFor`, `nudge_protocol`, `calibration_protocol`, `cflib_commands()` |
| `twin_core/virtual_lab.py` | Fly protocols, robust Monte Carlo design of the manoeuvre, expected-result figure |
| `twin_core/identification/windows.py` | `detect_windows`: steady hover (≥ 4 s, ≥ 6 s after take-off) and analysis span |
| `twin_core/identification/mass.py` | `calibrate_thrust`, `estimate_payload_mass` (calibrated ratio method, block bootstrap) |
| `twin_core/identification/swing.py` | `prepare_swing_data`, `kalman_filter`, `rts_smoother`, `SwingIdentifier` (maximum likelihood, Hessian + AR(1) inflation) |
| `twin_core/identification/pipeline.py` | `identify_flight`: mass, then length/damping/swing with propagated uncertainty |
| `twin_core/identification/validation.py` | `run_case`, `monte_carlo`: the full chain against hidden truth, optional model error |
| `twin_core/showcase.py` | Builds the results page data from stored outputs |
| `twin_core/decision/routes.py`, `metrics.py`, `api.py`, `simulate.py` | Shared contract: `RouteSpec` + ZV/ZVD shaping + Poly4D pieces; peak swing and delivery time; `PayloadBelief`, `SwingForecast`, `Forecaster`; `simulate_outcome` (one route, one payload hypothesis) |
| `twin_core/decision/forecast.py` | `SimulationForecaster`: exact forecasts (process pool, common random numbers, early rejection) |
| `twin_core/decision/decide.py` | `decide()`: thrust margin, a_max, chance constraint P(swing ≤ 15°) ≥ 0.95, fastest route, independent confirmation, surrogate path with exact re-check |
| `twin_core/decision/shaping.py`, `kinematics.py`, `execute.py` | Shaper designs (formula, closed-loop mode, ruler); fast peak acceleration; flying a route through the trajectory memory |
| `twin_core/surrogate/` | `domain.py`, `doe.py`, `dataset.py`, `models.py`, `noise.py`, `train.py`, `scores.py`, `forecaster.py` (`SurrogateForecaster`), `validation_cases.py` |
| `twin_core/estimation/live_swing.py` | `LiveSwingEstimator`: online block aligner, per-axis filter identical to the offline one, NIS monitor, latency |
| `swingsim/live.py` | Live-twin worker in the app, swing guard, `twin_live` telemetry |
| `swingsim/__main__.py` | App entry point (`--port`, `--speed`, `--noise`, `--volume`, `--data-dir`, `--open`) |
| `swingsim/session.py` | `SimSession`: runner thread paced to the wall clock, command validation, telemetry, recording |
| `swingsim/server.py` | `SwingSimServer`: HTTP static files + WebSocket `/ws` on one port |
| `swingsim/twin.py` | Calibration hover and "Identify last flight" (separate process) |
| `swingsim/static/` | Front end: `index.html`, `app.css`, `js/app.mjs`, `js/scene.mjs` (three.js scene), `js/charts.mjs`; three.js 0.170.0 vendored with its SHA-256 |
| `experiments/flight_scripts/fly_hover_goto_land.py` | One flight script for the simulator and the real drone (arm, take off, hover, go_to, land, log, save) |
| `experiments/virtual_nudge_experiment.py` | Step 3 experiment |
| `experiments/identify_flight.py` | Step 4: identify any stored flight (sim or real); optional Monte Carlo |
| `experiments/export_showcase.py` | Rebuild `docs/showcase/swingtwin_showcase.html` |
| `experiments/flight_scripts/fly_route.py` | Fly a decided route (upload trajectory, start, hold, land) on `sim://` or `radio://`; refuses NO-GO plans |
| `experiments/flight_scripts/fly_protocol.py` | The lab script: the twin's calibration, identification and hover protocols, or a static recording, on `sim://` or `radio://`; stores the weighed and measured values and the protocol windows; slow landing |
| `experiments/lab_noise_analysis.py` | Lab step P0.3: static + hover recordings to the `SensorNoise.from_logged(...)` values, next to the assumed ones |
| `experiments/guard_policy_study.py` | Swing guard: no guard vs hold vs slow-down, 20 paired seeds x 2 move times |
| `experiments/decision_closed_loop.py`, `decision_trade_study.py`, `decision_trade_report.py`, `decision_surrogate_decide.py` | Identify → decide → upload → fly; the trade study (resumable); its headline numbers; the decision with the surrogate + exact checks |
| `experiments/surrogate_generate_data.py`, `surrogate_study.py`, `surrogate_validate.py` | Surrogate data (LHS, resumable), model study + speed–accuracy, validation against exact simulation |
| `docs/decision/`, `docs/surrogate/`, `docs/live/`, `docs/sysml/` | Step 6 write-ups: trade study, surrogate report, live twin, SysML model content + `requirements.csv` + Cameo guide |
| `configs/cf21bl_swingtwin.yaml` | The drone and payload: every value cites its source; `MEASURE` = replace in the lab |
| `docs/firmware_facts.md` | Firmware constants and equations with permalinks (commit 54f31e2) and the Brushless paper values |
| `docs/hl_commander_facts.md` | HL commander, planner, supervisor and stabilizer behaviour with file:line; UNVERIFIED list |
| `docs/telemetry_schema.md` | SwingSim WebSocket protocol (`swingsim.telemetry/1`): telemetry fields and commands |
| `docs/showcase/` | Results page template and the generated page |
| `docs/swingsim/swingsim_midflight.png` | Screenshot of the app |
| `tests/` | 37 test files at the end of Step 6, plus the report scripts' tests (§7) |

Outputs (git-ignored) go to `data/sim/` (simulated) and `data/raw/` (real flights).

---

## 4. Conventions (the source of most bugs if ignored)

- **World frame:** x forward, y left, z up (metres); gravity −z, g = 9.81 (the firmware value).
- **Body frame:** x forward, y left, z up through the rotor plane.
- **Attitude:** quaternion `(qx, qy, qz, qw)`, body → world. Never use Euler angles from the logs: `stateEstimate.pitch` has an **inverted sign** (legacy). Positive right-handed pitch tilts thrust toward +x.
- **Motors:** M1 front-right (CCW), M2 rear-right (CW), M3 rear-left (CCW), M4 front-left (CW).
- **Swing angles** `(θx, θy)`: cable from the downward vertical, positive toward +x / +y.
- **Units:** SI inside the code. Log units (g, deg/s, rpm, 65535 = invalid rpm) are converted only in `sensors/log_schema.py`.
- **Time:** the Crazyflie clock in ms (`t_cf_ms`), one value per log block. Align blocks on it, never on PC arrival time. Protocol windows map to it with `protocol_t0_cf_s`.

---

## 5. How each layer works (short version)

**Physics.** The drone is a rigid body. The bead is a point mass on a massless cable of length L hanging from a hook at `attach_offset`.
- **Taut cable:** every acceleration is affine in the tension T, so the length constraint gives T in closed form (`dynamics.py` docstring).
- **Slack cable:** the bead flies freely. When it separates to L, an inelastic impulse along the cable conserves momentum (`hybrid.py`).
- **Thrust:** comes from the measured cubic F(Ω) of arXiv 2603.05944. Below ~12,000 rpm a C¹ quadratic branch is used, so the idle speed lands in the firmware's arming window (UNVERIFIED, measure idle rpm).

**Firmware replica.** Python translations of crazyflie-firmware 2026.08 (GPL-3.0), file by file, with integer truncation and saturation reproduced. Facts and line numbers are in `docs/firmware_facts.md` and `docs/hl_commander_facts.md`.
- **Uploaded trajectories:** replicated in Step 6 (4096-byte memory, `define_trajectory`, `start_trajectory` with time scale, relative and reversed; `docs/hl_commander_facts.md` S7).
- **Not replicated:** the on-board Kalman estimator (the controller gets truth + noise), Loco ranging, the radio link (latency, drops), group masks, compressed trajectories, the emergency-stop watchdog.

**Log format.** `sensors/log_schema.py` defines four blocks that fit the firmware's 26-byte limit:
- `imu`: acc.x/y/z, gyro.x/y/z;
- `mot`: motor.m1..m4_rpm, pm.vbat;
- `att`: stateEstimate.qx..qw;
- `kin`: stateEstimate.x/y/z, vx/vy/vz.

The simulators write exactly these. The twin reads only these.

**Twin (identification), after the flight:**
1. `windows.py` finds a steady hover.
2. `mass.py`: m_p = m_q·(F_payload / F_calibration − 1), using thrust from the logged rpm. The calibration hover without payload cancels thrust-curve errors (tested with a 5 % error).
3. `swing.py`: the small-angle model `SwingModel` (tilt drives the swing; the accelerometer sees μg(θ + tilt)) runs inside a 2-state Kalman filter. The negative log-likelihood of its innovations is minimised over (L, damping, biases, noise). The uncertainty comes from the inverse Hessian, inflated by (1+ρ)/(1−ρ) because the 30 Hz accelerometer filter correlates the samples. An RTS smoother reconstructs θ(t).
4. **Validation:** a 20-flight Monte Carlo, with mass error RMS 0.15 g, length error RMS 0.95 % and 95 % coverage of 95–100 %.

**Live twin (M4).**
- `LiveSwingEstimator` feeds every row into the same per-axis filter as the offline twin. Equivalence with the offline filter is bit for bit, also with packet loss: a missing input holds its last value, and a missing measurement means predict only.
- It uses the parameters of the last identification (`live_params` in `identification.json`).
- The swing guard acts only during a move, when |θ̂| + 2σ > limit: it re-plans the move to the same target with a longer duration (`slow`, default) or holds (`hold`, the first design). It measures the ambient hover swing and refuses a limit below it. In 20 seeds, slow-down lowered the peak swing of a 1 m / 1.5 s move by 2.4° (median) at no cost in arrival time; hold raised it by 16° and stopped the drone short (`experiments/guard_policy_study.py`).
- Measured on the simulator: 0.8° RMS tracking; sample → guard command applied p95 15 ms; pacing 1.000×.

**Decision layer (Final deliverable).**
- `decide()` checks, in order:
  1. the thrust margin (proposal Eq. gonogo);
  2. a ≤ 2 m/s²;
  3. P(peak swing ≤ 15°) ≥ 0.95 for every candidate (duration × shaper);
  4. then picks the fastest expected delivery.
- An **independent confirmation** with fresh samples removes the winner's-curse bias. Without it, 15 % of flights exceeded the limit where 5 % was promised.
- Forecasts come from `SimulationForecaster` (exact) or `SurrogateForecaster` (fast), with every surrogate-admitted candidate re-checked exactly.
- **Delivery rule:** delivery time comes from the noise-free response; peak swing includes the noise.

**Surrogate (M3 / Assignment 2).**
- One GP per shaper on 2,100 simulated routes; test RMSE 0.27–0.40° (swing) and 0.17–0.36 s (delivery).
- A full decision (27 routes × 200 samples) takes 0.33 s, against about 1.6 h of exact simulation.
- It is optimistic near the limit, which is why the exact re-check exists.

**SwingSim app.**
- A runner thread steps `CrazyflieSim` at 1 kHz, paced to the wall clock (0.999× at 1×).
- Telemetry goes out at 50 Hz over WebSocket and includes every 100 Hz log row, ready for a live twin.
- Commands are validated, and firmware rejections (e.g. EBUSY before arming) are returned.
- Sessions are recorded in the flight format.
- The browser shows a three.js scene, controls, readouts and charts.

---

## 6. Key findings that change how to fly (check them on hardware)

| Finding | Consequence |
|---|---|
| The closed-loop swing is ~11–12 % faster than √(g/L) from a ruler | The ruler formula gives L ≈ 0.20 m for a 0.25 m string, so L must be **identified**, not measured |
| Take-off overshoots 9–10 cm and settles in ~15 s (`thrustBase` < hover thrust, so the z integrator winds up) | Start mass windows ≥ 15 s after take-off (the 6 s rule only holds after load changes in hover) |
| Landing: the firmware cuts to idle when the land plan ends, while the drone is still ~6–9 cm up; a fast landing with the bead can trip the tumble detector (CRASHED) | Land slowly: the app default is max(3 s, 4 s per metre) |
| Position-estimate noise keeps the bead swinging ±5° even in hover | Identification must be input–output (done), not free-decay |
| The noise-free manoeuvre design chose an unsafe nudge; the robust (noise Monte Carlo) design chose 0.25 m in 1.2 s | Always design manoeuvres under noise |
| Thrust-to-weight ≈ 1.38 at 47 g + 12 g (< 1.5 GO threshold) | Weigh the drone; a payload of ~8 g may be needed |
| The cap acts after battery compensation | Thrust saturation depends on the battery voltage |
| Thrust margin at a 47 g vehicle: a 12 g bead gives n = 1.37 (NO-GO); the largest GO payload is 6.8 g | Weigh the drone; choose the bead from the measured margin |
| With the assumed noise, hovering alone swings the bead about 11° over a delivery window | At that noise, shaping does not beat a slow plain move. At half the noise, twin-shaped routes are 13–17 % faster (proposal criterion 4 met in 2 of 3 cases). Measure the real noise in P0 |
| Choosing the fastest route that looks safe on one sample set is biased (winner's curse) | Always confirm the chosen route on independent samples |
| A single dropped radio packet used to ruin the offline filter (fixed: hold the last input) | Real-link robustness is now tested (2 % packet loss) |

---

## 7. Tests (the rule: a step is done only when its tests pass)

Run: `.venv/Scripts/python -m pytest -q` (all) or `-m "not slow"`.

| Area | Test files |
|---|---|
| Environment, lock file | `tests/test_environment.py` |
| Physics laws (Newton, energy, momentum, constraint, closed-form swing, signs) | `tests/test_dynamics.py`, `tests/test_dynamics_fast.py`, `tests/test_hybrid.py`, `tests/test_pendulum.py`, `tests/test_params.py`, `tests/test_rotation.py`, `tests/test_trajectory.py` |
| Firmware replica (filter, PID, cascade signs, mixer, compensation, cap, planner, HL commander, supervisor) | `tests/test_firmware_basics.py`, `tests/test_firmware_controller.py`, `tests/test_hl_commander.py`, `tests/test_supervisor.py` |
| Simulators, log format, cflib facade | `tests/test_simulator.py`, `tests/test_crazyflie_sim.py`, `tests/test_log_schema.py`, `tests/test_cflib_facade.py` |
| Protocols, virtual lab, identification (incl. slow Monte Carlo) | `tests/test_protocol.py`, `tests/test_virtual_lab.py`, `tests/test_identification.py` |
| App and twin hookup | `tests/test_swingsim.py`, `tests/test_twin_hookup.py`, `tests/test_showcase.py` |
| Identification robustness and script | `tests/test_identification_gaps.py`, `tests/test_identify_flight_script.py` |
| Decision layer and return arrow | `tests/test_decision_contract.py`, `tests/test_decision_simulate.py`, `tests/test_decision_forecast.py`, `tests/test_decision_decide.py`, `tests/test_decision_return_arrow.py`, `tests/test_decision_fly_route.py` |
| Surrogate | `tests/test_surrogate.py`, `tests/test_surrogate_trained.py` |
| Live twin | `tests/test_live_estimator.py`, `tests/test_live_swingsim.py` |
| SysML documents (every cited test and path exists) | `tests/test_sysml_docs.py` |
| This handbook (every referenced path exists) | `tests/test_handbook.py` |

**Mutation checks.** After adding physics, inject a bug (a sign, a dropped term) and confirm a test fails, then restore. This has been done in ten campaigns (about 30 injected bugs, WORKLOG); every bug was caught.

---

## 8. How to extend it (recipes)

**Use measured lab values (P0).** Edit `configs/cf21bl_swingtwin.yaml`: the `mass`, `attach_offset`, payload `mass` and `cable_length`, and the `ground.leg_height` marked `MEASURE`. Then measure the noise: record `fly_protocol.py static` (drone still, motors off, 2 min) and `fly_protocol.py hover` (no payload), and run `experiments/lab_noise_analysis.py --static <dir> --hover <dir>`. It prints the `SensorNoise.from_logged(...)` line for `sensors/models.py` next to the assumed values (position error and its correlation time, velocity, battery, IMU and rotor jitter; the hover IMU values are upper bounds). It is checked on the simulator, where the noise is known (`tests/test_lab_noise_analysis.py`). The whole lab session, in order: `docs/lab/lab_checklist.md`.

**Fly the real drone.**
1. Plug in the Crazyradio (Windows: libusb driver installed with Zadig, as Bitcraze describes). `cflib==0.1.34` is already in `.venv`.
2. Fly the protocols with `experiments/flight_scripts/fly_protocol.py {calibration|identify|hover} --uri radio://0/80/2M/<address> --out data/raw/<name>`, adding what you weighed and measured (`--scale-vehicle-g`, `--scale-payload-g`, `--ruler-length-m`). It logs the same four blocks, waits 15 s after take-off, sends the protocol's commands at their times, lands at 4 s/m and saves the flight with `io_flight` (protocol windows on the Crazyflie clock in `meta.json`). Rehearse every protocol on `sim://` first: the script is the same.
3. The `calibration` protocol is flown without the bead; `identify` with it. The order of the session and the measurements to bring are in `docs/lab/lab_checklist.md`.
4. Then: `experiments/identify_flight.py --flight <dir> --calibration <cal dir> --vehicle-mass <kg>`.

**Compare simulation with a real flight (validation, M3).** Fly the same command list in `CrazyflieSim` (the recorder stores commands with Crazyflie timestamps) and compare hover rpm, the take-off overshoot, the step response and the swing frequency. Then calibrate parameters (e.g. `thrust_scale` in `SimOptions`, mass, `attach_offset`) and document the residual errors.

**Add a log variable.**
1. Add it to `BLOCKS` in `sensors/log_schema.py` (keep each block ≤ 26 bytes).
2. Produce it in the simulators' log writers (`sim/simulator.py`, `sim/crazyflie.py` / facade TOC).
3. Use it through `to_si`.

`tests/test_log_schema.py` checks the byte limit.

**Add a manoeuvre.** Build a `FlightProtocol` from `HoldFor` / `GoTo` steps with purpose labels. Call `validate()`, fly it with `virtual_lab.run_protocol`, and get the real-drone command list from `cflib_commands()`.

**Make the twin live (M4).** SwingSim already streams every 100 Hz log row (`docs/telemetry_schema.md`). Wrap `identification/swing.kalman_filter` as an incremental update (one row in, an updated θ ± σ out) with L and the mass fixed from the last identification, subscribe it to the WebSocket, and publish its estimate back into telemetry and the UI.

**Decision layer (built in Step 6: `twin_core/decision/`, `docs/decision/trade_study.md`).** Still open:
- a Decide button in SwingSim (GO/NO-GO with the reason, draw and upload the route, refuse NO-GO);
- RL: a gymnasium environment wrapping `CrazyflieSim` (or the surrogate) with the twin's belief as observation.

**Use the original C firmware instead of the Python replica (future).** Bitcraze builds Python bindings of the firmware (`make bindings_python`, Linux/WSL). CrazySim runs the firmware as software-in-the-loop. Swap `twin_core/firmware/*` for the bindings behind the same interfaces (`Stabilizer`, `HighLevelCommander`, `Supervisor`), and keep the replica tests as an equivalence check.

---

## 9. What is verified, and what is still an assumption

**Verified (code does what the equations say):**
- physics laws;
- the firmware replica against its source, with sign tests;
- two implementations agreeing to 1e-12;
- partitioned vs monolithic models agreeing;
- the identification against hidden truth in 20 noisy simulated flights.

**Not validated against the real drone:**
- drone mass;
- sensor noise levels;
- the hook offset;
- leg height and contact parameters;
- the idle rpm (low-speed thrust branch);
- the yaw torque coefficient (the paper and the firmware differ by 2×);
- the on-board estimator's real error;
- radio latency and drops;
- battery sag;
- propeller wash on the bead;
- the ESC throttle → voltage mapping.

The real controller's estimator is replaced by truth + noise. Each item is marked `MEASURE` or `UNVERIFIED` in the config and the docs.

---

## 10. Course status and what remains (AE 541 deliverables)

| Deliverable | Status |
|---|---|
| M1 proposal (`../proposal/`) | Done (LaTeX, KFUPM style) |
| SysML model (requirements, structure, behaviour, parametrics; Cameo) | Content ready (`docs/sysml/`); **not yet entered in Cameo** |
| M2 live data pipeline → time-series database + dashboard | Partial: the WebSocket stream and recordings exist; no database or dashboard; Docker missing |
| M3 coupled models, calibrated + validated with an uncertainty statement; surrogate with speed–accuracy trade-off | Models + uncertainty + surrogate (`docs/surrogate/`) in simulation; **no real-data validation** |
| M4 synchronised twin with a live state estimator | **Done in simulation** (`docs/live/`); not yet on the real radio link |
| M5 containerised, reproducible repository someone else can run | Tests + README + this handbook; **no Docker, no GitHub repository yet** |
| Final: a trade study / decision the twin demonstrably changes; report; live demo | Decision layer + return arrow done; trade study **done in simulation** (`docs/decision/trade_study.md`: at the assumed noise the twin's value is the GO/NO-GO and 38-84 % less residual swing; at half noise its shaped routes are 13-36 % faster); **report and demo not done**; decision not yet integrated in the SwingSim UI; RL not started (optional) |
| Real flights (P0 measurements, identification flights) | **Not done** (needs the lab) |

---

## 11. Future direction (after the course)

Develop SwingSim into a general, fast, easy-to-use Crazyflie research simulator:
- payload optional;
- fusion with real flight data;
- the original C firmware instead of the replica;
- the twin as an optional module;
- a polished UI.

It may be open-sourced. Before that:
- get the instructor's agreement;
- validate on real flights;
- keep `twin_core/firmware/` under **GPL-3.0** (crazyflie-firmware is GPL-3.0, and the replica is a translation of it; the rest of the code is MIT), keep the Bitcraze attribution, and keep the three.js MIT licence (vendored);
- state the AI assistance;
- add CI (GitHub Actions on Windows + Linux), a `CITATION.cff` and Docker.

Related projects to compare against: CrazySim (firmware SITL, Gazebo), Crazyswarm2, gym-pybullet-drones, crazyflow (has Brushless parameters), RotorTM and Udaan (cable-suspended payloads).

---

## 12. Sources

- crazyflie-firmware 2026.08, commit `54f31e243a0b28b67efef5ba20dbb6d9890a5478` (GPL-3.0).
- Gräfe et al., *How to Model Your Crazyflie Brushless*, arXiv 2603.05944v1 (thrust/torque curves, inertia, motor time constant).
- learnsyslab/crazyflow @ c95f69bc (drag matrix, cross-check parameters).
- Bitcraze cflib 0.1.34 API (signatures mirrored by `twin_core/sim/cflib_facade.py`).
- Course material: `../../Lectures/` (AE 541 Modules 00, 01a, 01b).
