# SwingTwin

**A two-way digital twin of a nano-drone carrying a load it cannot see.**

SwingTwin is a digital twin of a Bitcraze Crazyflie 2.1 Brushless carrying a bead on a string. From the
drone's own telemetry it identifies the payload, tracks the swing that no sensor measures, forecasts candidate
routes with quantified uncertainty, decides whether and how fast to fly, uploads the chosen route to the
drone, and guards the flight live. **The loop has been closed on the real drone.**

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Tests](https://img.shields.io/badge/tests-518%20passing-brightgreen.svg)
![Hardware](https://img.shields.io/badge/validated-real%20Crazyflie-006633.svg)

<p align="center">
  <img src="docs/media/real_flight_guard.gif" alt="A real flight: the drone flies its round trip with the bead swinging; the live dashboard shows the twin's estimate, and on the way back the guard slows the drone down" width="100%">
</p>
<p align="center"><sub>A real flight in the lab, with the twin's live dashboard. On the way back the swing reaches the
35° ceiling and the twin slows the return by itself. The dashboard is re-run from this flight's radio log
by <code>replay_flight.py</code>, which reproduces the lab's live twin and its guard decision.</sub></p>

---

## Contents

- [The problem and the idea](#the-problem-and-the-idea)
- [Results on the real drone](#results-on-the-real-drone)
- [Results in simulation](#results-in-simulation)
- [Try it](#try-it): the simulator, the live dashboard, a real flight replayed
- [Architecture](#architecture)
- [SwingSim: the firmware-replica simulator](#swingsim-the-firmware-replica-simulator)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [License](#license) · [Acknowledgements](#acknowledgements)

---

## The problem and the idea

**The problem.** A load hanging under a drone swings. How far depends on its mass, the string length and
how the drone's controller reacts, and none of these is known for a new load. Nothing on the load can be
measured, so operators fly every load at one slow, conservative speed.

**The idea.** Give the drone a digital twin that answers four questions for a load it has never seen:

| Question | Twin property | What SwingTwin does | Component |
|---|---|---|---|
| **Who am I carrying?** | individualized | mass from rotor speed; effective length and damping by Kalman-filter maximum likelihood, from one short flight | `twin_core/identification` |
| **What is it doing now?** | synchronized | the hidden swing angle, live at 100 Hz from the drone's telemetry over the radio | `twin_core/estimation`, `twin_core/live_trip.py` |
| **What will happen if ...?** | predictive | peak swing and trip time of every candidate route, with uncertainty (exact Monte Carlo or a Gaussian-process surrogate) | `twin_core/decision`, `twin_core/surrogate` |
| **What should I do?** | actionable | GO/NO-GO, the fastest route that keeps the swing safe (plain or input-shaped), uploaded to the drone; in flight, slow down if the swing grows | `twin_core/decision`, `TripGuard` |

<p align="center">
  <img src="docs/media/twin_loop.png" alt="The twin loop: physical asset to live twin over the radio, to dashboard, identification, decision and act, back to the asset" width="85%">
</p>

## Results on the real drone

Two laboratory sessions with a Crazyflie 2.1 Brushless (42 g), Loco UWB positioning (8 anchors) and beads
of 4 and 9 g on strings of about 20 cm.

**Session 1: the twin's parts, offline.** The twin identified the payload mass to **0.85 g RMS**, its
reconstruction of the hidden swing followed a 120 fps camera with **r = 0.97**, and its identification
exposed a force the simulator lacked: the **rotor wake shakes the bead** (56 times the simulated
excitation). With the model updated, held-out forecasts contained **7 of 8** real peak swings in their 90 %
band, against **0 of 8** before.

**Session 2: the loop closed.** A round trip from a take-off box: out 0.75 m to a point B, hold, back.

| What | Result |
|---|---|
| Decision before take-off | GO (thrust-to-weight 1.59, payload limit 11.1 g); ZVD-shaped legs chosen, a faster plain route rejected (adds 11.1°, limit 10°) |
| Live twin on the radio | **0** lost packets; estimate ready within **8 ms** (p95) of each packet's arrival on the laptop; dashboard live |
| Forecast vs real flight | **6 of 7** 9 g peak swings at or below the forecast's 95th percentile (7 of 9 trips; the other two 0.5° and 0.8° above) |
| Guard in flight | the swing hit the 35° ceiling on the way back: the twin **slowed the return by itself** (1.90 s instead of 0.95 s) and landed on the box |
| Live twin vs a camera | median **r = 0.91** over 10 filmed flights, RMS difference 1.4–4.1° |
| Found by flight | strings of **26.5 cm and longer make the hover unstable**, which the model does not predict; a tilt watch lands the drone |
| Round-trip surrogate | same decision as the exact simulator for 3 of 3 beads, 3.5–4.7× faster |

<table>
<tr>
<td width="50%"><img src="docs/media/live_dashboard.png" alt="The live dashboard at the moment the guard acted"><br><sub><b>The live dashboard</b> at the moment the guard acted: swing estimate with the pre-flight forecast band and the guard ceiling, measured vs predicted acceleration, position along the trip, decision, twin health and guard.</sub></td>
<td width="50%"><img src="docs/media/forecast_vs_real.png" alt="Pre-flight forecast against the real peak swing"><br><sub><b>Forecast before take-off vs the real flight</b> (9 g bead): bar from the forecast median to its 95th percentile, marker the real peak.</sub><br><br><img src="docs/media/twin_vs_camera.png" alt="Live twin against the camera"><br><sub><b>The live twin against a camera</b>: one trip, and the correlation for all ten filmed flights.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/string_length_limit.png" alt="Hover tilt for four string lengths"><br><sub><b>A limit found by flight</b>: on 20.5 cm the hover is calm; on 26.5, 30 and 42 cm the swing grows into an oscillation.</sub></td>
<td width="50%"><img src="docs/media/routes.png" alt="Twin's route against the baselines"><br><sub><b>Routes on a 19 cm string</b>: the twin's shaped route, a fast and a slow plain route end in the same total swing, because the rotor wake dominates. The twin forecast exactly that, so it knows before take-off that flying slower would not help.</sub></td>
</tr>
</table>

**What we conclude.** A two-way twin of a nano-drone and an unsensed load works on hardware; its forecast
is its core, and the twin corrected that forecast itself from flight data; the value of input shaping
depends on the regime (position noise, rotor wake), and the twin can tell the regime before take-off;
safety comes in layers (decision, live guard, tilt watch), and a validity range for the model is the next
layer to add.

<table>
<tr>
<td width="32%"><img src="docs/media/living_poster.jpg" alt="The living expo poster at the guard moment"></td>
<td><b>The expo poster</b> is a 40 s living poster for a 1 m × 2 m portrait display: the real flights,
edited by phase (identify, decide, act, guard) with callouts that follow the drone, the string and the
bead; the twin's swing estimate drawing in sync under the film; the live dashboard as a picture in
picture while the guard acts; and the results on the real drone. Every number on it comes from the
flight records.</td>
</tr>
</table>

## Results in simulation

All numbers are graded against the simulator's hidden truth on data the models were not fitted on.

| Model | Metric | Result |
|---|---|---|
| Payload identification (20 noisy cases) | RMS error, mass / length | 0.15 g / 0.95 % (95 % intervals cover the truth 19/20 and 20/20) |
| Live swing tracking (unseen flight) | RMSE, R², ±2σ coverage | 0.82°, 0.953, 97.7 % |
| In-flight guard | latency sample → firmware command (p95) | 15.1 ms (budget 100 ms) |
| Gaussian-process surrogate (420 test flights) | peak-swing RMSE, R² | 0.32°, 0.997 |
| Decision screening | time for 5,400 forecasts | 0.33 s instead of 1.6 h of exact simulation |
| Closed-loop validation (120 flights) | within the 15° limit | 92.5 % (95 % promised; target inside the 95 % CI) |
| Round-trip surrogate (lab task, 194 test trips) | added-peak RMSE plain / ZV / ZVD | 0.49° / 0.32° / 0.06° |
| Trade study (16,769 flights) | twin vs a fixed conservative speed | 38–84 % less residual swing at the drone's noise level; 13–36 % faster at half the noise |

## Try it

Windows, Python 3.12:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements/core.lock.txt
.venv/Scripts/python -m pip install -e .
.venv/Scripts/python -m pytest -m "not slow"     # fast tests; drop -m to run all
```

**1. Fly the simulated drone in the browser** (SwingSim ground station, 3-D view, live twin panels):

```bash
.venv/Scripts/python -m swingsim --open          # http://localhost:8765
```

<p align="center">
  <img src="docs/media/swingsim_demo.gif" alt="SwingSim ground station: the simulated Crazyflie takes off, flies three moves with the bead swinging on its string, and lands" width="85%">
</p>

**2. Replay the real guard flight through the live twin and its dashboard.** The flight's radio packets
are shipped in `data/sample/`; they are fed, in their original order and pace, to a fresh live twin, which
re-estimates the swing packet by packet and re-decides the guard action:

```bash
.venv/Scripts/python experiments/flight_scripts/replay_flight.py --flight route_193335
```

**3. Fly a decided route on the simulator with the live dashboard**, exactly as on the real drone (the
same script flies `radio://` addresses):

```bash
.venv/Scripts/python experiments/flight_scripts/fly_route.py --uri sim://cf21bl \
    --plan data/sample/plan_demo_4g_loiter.json --sim-payload 4.7,0.17 --sim-wake 2.6 \
    --realtime --dashboard
```

**4. The same flight script on the simulator and on the real drone:**

```bash
.venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri sim://cf21bl
.venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri radio://0/80/2M/E7E7E7E7E7
```

## Architecture

### The twin loop for one delivery

```mermaid
flowchart LR
    A["Asset<br/>Crazyflie 2.1 Brushless<br/>+ string + bead"]
    I["1 Identify (Q1)<br/>mass from rotor speed<br/>length and damping by<br/>Kalman-filter maximum likelihood"]
    F["2 Forecast (Q3)<br/>GP surrogate screen<br/>+ exact Monte Carlo"]
    D["3 Decide (Q4)<br/>thrust GO/NO-GO<br/>fastest route within<br/>the swing limit (95 %)"]
    U["4 Act<br/>upload route into the<br/>trajectory memory"]
    T["5 Track (Q2)<br/>live Kalman filter, 100 Hz<br/>forecast band, dashboard"]
    G["6 Guard<br/>slow the trip down<br/>if the swing grows"]
    A -- "telemetry" --> I --> F --> D --> U
    U -- "fly" --> A
    A -- "100 Hz telemetry" --> T --> G
    G -- "slow down" --> A
    classDef act fill:#fde3d8,stroke:#eb6834,color:#000
    class U,G act
```

Orange boxes act on the drone: this return path is what makes SwingTwin a two-way digital twin rather than
a digital shadow.

### Functional bands (ISO 23247)

```mermaid
flowchart TB
    subgraph USER["User"]
        UI["Dashboards (live twin, SwingSim)<br/>measured vs twin · decision · guard"]
        OP["Operator: GO/NO-GO with its reason"]
    end
    subgraph CORE["Core: the digital twin"]
        ID["Identification"] --> LV["Live twin<br/>Kalman filter + NIS"] --> GD["Swing guard"]
        ID --> GP["GP surrogate"] --> DEC["Decision<br/>GO/NO-GO · shaped route · confirmation"]
        EX["Exact forecaster<br/>closed-loop Monte Carlo"] --> DEC
        EX -. trains .-> GP
    end
    subgraph DCDC["Data collection and device control"]
        FAC["cflib facade · sim://"]
        RAD["cflib + Crazyradio · radio://"]
        REC["Recorder · Parquet"]
    end
    subgraph OME["Observable element"]
        SIM["Firmware-replica simulator"]
        CF["Crazyflie 2.1 Brushless"]
    end
    SIM --- FAC
    CF --- RAD
    FAC --> CORE
    RAD --> CORE
    GD --> UI
    DEC --> OP
    DEC -- "route upload" --> FAC
    DEC -- "route upload" --> RAD
```

The same interface serves the simulator (`sim://`) and the real drone (`radio://`), so everything above
the data-collection band is shared: the twin cannot tell where its data come from.

## SwingSim: the firmware-replica simulator

How far the bead swings depends on how the drone's controller reacts to it, so a generic controller would
predict the wrong swing. The simulator therefore contains a **line-by-line Python replica of the control
path of crazyflie-firmware 2026.08** (PID cascade, power distribution, high-level commander and planner,
supervisor), coupled with a three-dimensional hybrid model of the vehicle, cable and floor contact, and,
since the lab, the **rotor-wake forcing of the bead** and the **measured noise of the real drone**. It
writes the drone's own 100 Hz log blocks with firmware variable names, raw units and Crazyflie time stamps,
and it exposes a facade of the Crazyflie Python library, so **a flight script written for the real drone
runs on the simulator by changing only its address** from `radio://` to `sim://`. The simulator is also
published on its own: [SwingSim](https://github.com/BahaaIbrahimK/swingsim).

## Reproducing the results

Raw lab data and simulated data are not version-controlled (`data/raw/`, `data/sim/` are git-ignored); one
real flight is shipped in `data/sample/`. Every data set is regenerated by its script, and every figure and
table is drawn by a script from stored results.

| Command | Produces |
|---|---|
| `python experiments/identify_flight.py --monte-carlo 20` | identification and its 20-case validation |
| `python experiments/guard_policy_study.py` | swing-guard policy study (hold vs slow down) |
| `python experiments/surrogate_generate_data.py`, `surrogate_study.py`, `surrogate_validate.py` | surrogate data, model comparison, validation |
| `python experiments/surrogate_benchmark.py` | five-family benchmark (about 3.6 h on four workers) |
| `python experiments/decision_closed_loop.py` | identify → decide → upload → fly, 120 flights |
| `python experiments/decision_trade_study.py` | trade study (about 4 h on four cores, resumable) |
| `python experiments/real_flights.py` | session 1: identification, model update, held-out forecasts |
| `python experiments/lab_loop.py prepare ...` | session 2: identification → wake calibration → decision → flight plan |
| `python experiments/lab_decision_study.py`, `lab_surrogate.py` | the lab decision study and the round-trip surrogate |
| `python experiments/lab_compare.py`, `video_track_session.py` | trips vs forecasts; the camera check of the live twin |
| `python experiments/report_figures_*.py`, `expo_figures.py --report` | the report's figures |

## Repository layout

```text
swingtwin/
├── configs/                   # every physical parameter with its source
├── twin_core/
│   ├── models/                # plant: 3-D dynamics, hybrid cable, contact, rotors, rotor-wake forcing
│   ├── firmware/              # plant: replica of crazyflie-firmware 2026.08 (GPL-3.0, see NOTICE.md)
│   ├── sensors/               # plant: IMU, rpm, estimate noise (incl. the measured C1 preset), log schema
│   ├── sim/                   # plant: 1 kHz simulator, virtual Crazyflie, cflib facade, recorder
│   ├── identification/        # twin Q1: mass from rotor speed; length, damping, hidden swing (Kalman ML)
│   ├── estimation/            # twin Q2: live swing estimator, block aligner, NIS monitor
│   ├── surrogate/             # twin Q3: DoE, Gaussian processes, ML benchmark, round-trip surrogate
│   ├── decision/              # twin Q4: shapers, routes (one-way, round trip), forecasts, decision, upload
│   ├── lab.py                 # the lab drone C1, trip geometry, wake calibration from a flight
│   └── live_trip.py           # the live twin of a trip: timeline, forecast band, swing guard
├── swingsim/                  # browser ground station with the live-twin and identification panels
├── experiments/               # every result and figure; flight_scripts/ (fly_route, live dashboard, replay)
├── data/sample/               # one real flight (the guard flight) and its plan
├── tests/                     # 518 tests
└── docs/                      # handbook, firmware facts, telemetry schema, SysML model, lab runbooks
```

Conventions: world frame x forward, y left, z up; attitude as a body-to-world quaternion; SI units inside
the code.

## License

The project is released under the [MIT License](LICENSE), with two exceptions (see [NOTICE](NOTICE.md)):

- `twin_core/firmware/` is a translation of Bitcraze's crazyflie-firmware and remains under the
  **GNU GPL-3.0** ([COPYING](twin_core/firmware/COPYING), [notice](twin_core/firmware/NOTICE.md)).
- `swingsim/static/vendor/three/` is three.js, under its own MIT license.

## Acknowledgements

- AE 541 Digital Twins, King Fahd University of Petroleum and Minerals; instructor Dr Mohammad Irfan Alam.
- [Bitcraze AB](https://www.bitcraze.io/) for the Crazyflie platform, its firmware and cflib.
- Gräfe et al., *How to Model Your Crazyflie Brushless* (arXiv:2603.05944), for the rotor and body parameters.
