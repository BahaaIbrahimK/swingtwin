# Lab day: closing the loop on the real drone

The goal of the session (see `Project/GOALS.md`): for a bead the twin has not seen, the twin
**identifies** it, **decides** GO/NO-GO and how to fly the round trip, **uploads** the route, and
the drone **flies** it while the twin **tracks** the swing live on the dashboard and **guards** the
trip. The camera films every trip as the referee.

Everything below was rehearsed on the simulator with the same commands
(`data/sim/rehearsal_2026-11-30/`): the twin's part between two flights takes about 3 minutes
(about 1 minute with the surrogate), so it fits in a battery change.

## What to bring

- Drone C1 (`radio://0/80/2M/E7E7E7E703`), its guards, **charged batteries (4-6 flights each
  payload)**, the Crazyradio, the laptop with this repository.
- The 4 g and 9 g beads on their strings, **one new payload** the twin has never seen (weigh it
  only after the flights), the scale, a ruler.
- Phone camera at 120 fps on a fixed stand, **side view, perpendicular to the trip direction**,
  the drone and the whole 0.75 m trip in the frame. No people or screens in the frame.

## Set-up (once)

1. Box in place, drone on the box, nose to +x. Pick the trip direction with ~1 m free space
   (`+x`, `-x`, `+y` or `-y`); the camera looks across it.
2. `python experiments/lab_checks.py scan` / `anchors` / `view`: all 8 anchors heard, estimate steady.
3. Weigh the drone with battery (enter it as `--vehicle-g`).

## Per payload (about 15 minutes)

| # | What | Command (repository root, `.venv\Scripts\python`) | Who / time |
|---|---|---|---|
| 1 | Calibration hover, **no bead** (once per battery) | `experiments/flight_scripts/fly_protocol.py calibration --uri radio://0/80/2M/E7E7E7E703 --height 1.5 --scale-vehicle-g 42` | 45 s flight |
| 2 | Identification flight, **with the bead** (camera rolling) | `experiments/flight_scripts/fly_protocol.py identify --uri radio://0/80/2M/E7E7E7E703 --height 1.5 --video <file>` | 50 s flight |
| 3 | **The twin decides** (battery change meanwhile) | `experiments/lab_loop.py prepare --flight <identify folder> --calibration <calibration folder> --limit 10 --direction +x --vehicle-g 42 [--surrogate docs/lab_loop/round_trip_surrogate.pkl]` | ~3 min (~1 min with the surrogate) |
| 4 | **The decided trip** with the live twin, guard and dashboard (camera rolling) | `experiments/flight_scripts/fly_route.py --uri radio://0/80/2M/E7E7E7E703 --plan <identify folder>/flight_plan.json --dashboard --video <file>` | ~45 s flight |
| 5 | Baseline 1: the same trip, **plain and fast** (the fastest plain legs the acceleration limit allows, 1.75 s) | `experiments/lab_loop.py baseline --plan <identify folder>/flight_plan.json --shaper none --leg 1.75`, then `fly_route.py --plan <identify folder>/baseline_none_1.75s.json --dashboard ...` | ~30 s + ~45 s flight |
| 6 | Baseline 2: the same trip at a **fixed slow speed** | as 5 with `--leg 4` | ~30 s + ~50 s flight |
| 7 | Repeat 4-6 if the battery allows (2-3 repeats are the goal) | | |

Every motor spin needs the operator's explicit "go". The stop window (LAND / EMERGENCY STOP,
Space) is open during every real flight; Ctrl-C lands.

## Test matrix (many batteries: repeats, not single flights)

Per payload: 4 g bead, 9 g bead, and one **new payload the twin has not seen** (weighed only after
its flights).

| Flight | Count | Notes |
|---|---|---|
| Calibration hover (no bead) | 1 | fresh battery, before the identification |
| Identification flight | 1 | camera rolling; then `lab_loop.py prepare` |
| **Twin's trip** (`flight_plan.json`) | 3 | camera rolling, dashboard on |
| Baseline plain fast (1.75 s legs) | 3 | camera rolling |
| Baseline fixed slow (4 s legs) | 2 | camera rolling |

Fly the trips **alternating** (twin, fast, slow, twin, fast, slow, twin, fast) so a draining battery
does not favour one route; change the battery at about 3.5 V under load (the drone warns) and note
the battery number in `--note`. About 11 flights per payload, 3 payloads: 33 flights.

## What is measured

- The twin's forecast (band and peak distribution) against the real peak swing (camera and the
  twin's own reconstruction after the flight).
- The live estimate against the camera (correlation, RMSE, coverage of +-2 sigma).
- The twin's route against the two baselines: added swing, swing at B, time back home.
- Latency of the live twin on the radio, packet loss, NIS consistency; whether the guard acted.

## Swing limit (to confirm)

With the real rotor-wake buffeting (about 10 deg RMS in hover) an absolute limit is broken by
hovering alone (study: `docs/lab_loop/decision_study.md`). The proposed rule limits what the route
controls: **the swing the trip adds, at most 10 deg with 95 % confidence**, and the in-flight guard
watches the **total** swing against a **35 deg ceiling**.
