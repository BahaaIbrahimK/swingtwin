# SwingTwin

**A digital twin of a nano-quadrotor delivering a cable-suspended payload.**

SwingTwin is a digital twin of a Bitcraze Crazyflie 2.1 Brushless carrying a bead on a string. From the
drone's own telemetry it identifies the payload, tracks the swing that no sensor measures, forecasts candidate
routes with quantified uncertainty, decides whether and how fast to fly, and uploads the chosen route back
to the drone.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Tests](https://img.shields.io/badge/tests-466%20passing-brightgreen.svg)

> **Status.** The complete twin runs end to end and is verified against a firmware-faithful simulator of
> the drone that was built for this project (see [SwingSim](#swingsim-the-firmware-replica-simulator)).
> Hardware integration with the real Crazyflie is under way; the flight scripts that collect the real data
> already run unchanged on the simulator.

---

## Contents

- [What the twin answers](#what-the-twin-answers)
- [Key results](#key-results-simulation)
- [Architecture](#architecture)
- [SwingSim: the firmware-replica simulator](#swingsim-the-firmware-replica-simulator)
- [Quick start](#quick-start)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Authors](#authors) · [License](#license) · [Acknowledgements](#acknowledgements)

---

## What the twin answers

| Question | Twin property | Component |
|---|---|---|
| **Q1 Who am I carrying?** Mass and effective pendulum length of the payload | individualized | `twin_core/identification` |
| **Q2 What is it doing now?** The unmeasured swing angle, live | synchronized | `twin_core/estimation` |
| **Q3 What will happen if ...?** Peak swing and delivery time of a route, with uncertainty | predictive | `twin_core/surrogate`, `twin_core/decision` |
| **Q4 What should I do?** GO/NO-GO, the fastest route within the swing limit, slow down in flight | actionable | `twin_core/decision`, `swingsim/live.py` |

## Key results (simulation)

All numbers are graded against the simulator's hidden truth on data the models were not fitted on.

| Model | Metric | Result |
|---|---|---|
| Payload identification (20 noisy cases) | RMS error, mass / length | 0.15 g / 0.95 % (95 % intervals cover the truth 19/20 and 20/20) |
| Live swing tracking (unseen flight) | RMSE, R², ±2σ coverage | 0.82°, 0.953, 97.7 % |
| In-flight guard | latency sample → firmware command (p95) | 15.1 ms (budget 100 ms) |
| Gaussian-process surrogate (420 test flights) | peak-swing RMSE, R² | 0.32°, 0.997 |
| Decision screening | time for 5,400 forecasts | 0.33 s instead of 1.6 h of exact simulation |
| Closed-loop validation (120 flights) | within the 15° limit | 92.5 % (95 % promised; target inside the 95 % CI) |

## Architecture

### The twin loop for one delivery

```mermaid
flowchart LR
    A["Asset<br/>Crazyflie 2.1 Brushless<br/>+ string + bead"]
    I["1 Identify (Q1)<br/>mass from rotor speed<br/>length and damping by<br/>Kalman-filter maximum likelihood"]
    F["2 Forecast (Q3)<br/>GP surrogate screen<br/>+ exact Monte Carlo"]
    D["3 Decide (Q4)<br/>thrust GO/NO-GO<br/>fastest route with<br/>P(swing ≤ 15°) ≥ 0.95"]
    U["4 Act<br/>upload route into the<br/>trajectory memory"]
    T["5 Track (Q2)<br/>live Kalman filter, 100 Hz<br/>NIS consistency check"]
    G["6 Guard<br/>slow the move down<br/>if the swing grows"]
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
        UI["Dashboard (SwingSim, browser)<br/>3-D view · measured vs twin · controls"]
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
        BUS["MQTT broker + cflib bridge<br/>(integration phase)"]
    end
    subgraph OME["Observable element"]
        SIM["Firmware-replica simulator"]
        CF["Crazyflie 2.1 Brushless"]
    end
    SIM --- FAC
    CF --- RAD
    FAC --> CORE
    RAD -.-> BUS -.-> CORE
    GD --> UI
    DEC --> OP
    DEC -- "route upload" --> FAC
    DEC -. "route upload" .-> RAD
```

The same interface serves the simulator (`sim://`) and the real drone (`radio://`), so everything above
the data-collection band is shared: the twin cannot tell where its data come from.

### Software

```mermaid
flowchart TB
    subgraph use["Use"]
        SS["swingsim/<br/>ground station"]
        EXP["experiments/<br/>every result, flight scripts"]
        DOC["docs/<br/>handbook, SysML, lab checklist"]
    end
    subgraph twin["Twin (twin_core)"]
        IDN["identification/"]
        EST["estimation/"]
        SUR["surrogate/"]
        DECI["decision/"]
    end
    subgraph plant["Plant: the simulator (twin_core)"]
        MOD["models/<br/>3-D coupled dynamics,<br/>hybrid cable, contact, rotors"]
        FW["firmware/<br/>replica of firmware 2026.08"]
        SEN["sensors/<br/>IMU, rpm, log schema"]
        SIMP["sim/<br/>1 kHz simulator,<br/>cflib facade, recorder"]
    end
    use --> twin --> plant
```

## SwingSim: the firmware-replica simulator

How far the bead swings depends on how the drone's controller reacts to it, so a generic controller would
predict the wrong swing. The simulator therefore contains a **line-by-line Python replica of the control
path of crazyflie-firmware 2026.08** (PID cascade, power distribution, high-level commander and planner,
supervisor), coupled with a three-dimensional hybrid model of the vehicle, cable and floor contact. It writes
the drone's own 100 Hz log blocks with firmware variable names, raw units and Crazyflie time stamps, and it
exposes a facade of the Crazyflie Python library, so **a flight script written for the real drone runs on the
simulator by changing only its address** from `radio://` to `sim://`. The simulator is also published on its
own, for use beyond this project: [SwingSim](https://github.com/BahaaIbrahimK/swingsim).

## Quick start

Windows, Python 3.12:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements/core.lock.txt
.venv/Scripts/python -m pip install -e .
.venv/Scripts/python -m pytest -m "not slow"     # fast tests; drop -m to run all 466
```

Fly the simulated drone in the browser:

```bash
.venv/Scripts/python -m swingsim --open          # http://localhost:8765
```

The same flight script on the simulator and on the real drone:

```bash
.venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri sim://cf21bl
.venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri radio://0/80/2M/E7E7E7E7E7
```

## Reproducing the results

Simulated data are not version-controlled (`data/sim/` is git-ignored); every data set is regenerated by
its script, and every figure and table of the report is drawn by a script from stored results.

| Command | Produces |
|---|---|
| `python experiments/identify_flight.py --monte-carlo 20` | identification and its 20-case validation |
| `python experiments/guard_policy_study.py` | swing-guard policy study (hold vs slow down) |
| `python experiments/surrogate_generate_data.py`, `surrogate_study.py`, `surrogate_validate.py` | surrogate data, model comparison, validation |
| `python experiments/surrogate_benchmark.py` | five-family benchmark (about 3.6 h on four workers) |
| `python experiments/decision_closed_loop.py` | identify → decide → upload → fly, 120 flights |
| `python experiments/decision_trade_study.py` | trade study (about 4 h on four cores, resumable) |
| `python experiments/report_metrics.py` | consolidated accuracy table and parity figure |
| `python experiments/report_figures_*.py` | the report's figures |

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | every physical parameter with its source; values to be measured are marked `MEASURE` |
| `twin_core/models/` | coupled 3-D dynamics, hybrid slack/taut cable, floor contact, rotors and motors, swing model |
| `twin_core/firmware/` | replica of crazyflie-firmware 2026.08 (GPL-3.0, see [notice](twin_core/firmware/NOTICE.md)) |
| `twin_core/sensors/`, `twin_core/sim/` | log schema and sensor models; 1 kHz simulator, virtual Crazyflie, cflib facade, recorder |
| `twin_core/identification/` | payload mass from rotor speed; length, damping and hidden swing by Kalman-filter maximum likelihood |
| `twin_core/estimation/` | live swing estimator, block aligner, NIS monitor |
| `twin_core/surrogate/` | design of experiments, Gaussian processes, benchmark (polynomial, RBF, GP, boosted trees, NN ensembles) |
| `twin_core/decision/` | routes and input shapers, forecasters, chance-constrained decision, trajectory upload |
| `swingsim/` | browser ground station (WebSocket server + three.js front end) with the live-twin and identification panels |
| `experiments/` | every result, report figures, laboratory flight scripts |
| `tests/` | 466 tests: physics laws, hand-derived firmware values, agreement with hidden truth and with the real cflib API |
| `docs/` | developer handbook, firmware facts, telemetry schema, write-ups, SysML model, laboratory checklist |

Conventions: world frame x forward, y left, z up; attitude as a body-to-world quaternion; SI units inside
the code.

## Authors

- **Bahaa Karawia**, PhD student, Aerospace Engineering, King Fahd University of Petroleum and Minerals
- **Amr Azazy**, PhD student, Aerospace Engineering, King Fahd University of Petroleum and Minerals

Developed for AE 541 *Digital Twin in Modern Engineering* (instructor: Dr Mohammad Irfan Alam).

## License

The project is released under the [MIT License](LICENSE), with two exceptions (see [NOTICE](NOTICE.md)):

- `twin_core/firmware/` is a translation of Bitcraze's crazyflie-firmware and remains under the
  **GNU GPL-3.0** ([COPYING](twin_core/firmware/COPYING), [notice](twin_core/firmware/NOTICE.md)).
- `swingsim/static/vendor/three/` is three.js, under its own MIT license.

## Acknowledgements

- [Bitcraze AB](https://www.bitcraze.io/) for the Crazyflie platform, its firmware and cflib.
- Gräfe et al., *How to Model Your Crazyflie Brushless* (arXiv:2603.05944), for the rotor and body parameters.
