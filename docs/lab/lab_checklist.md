# Laboratory session checklist (hardware plan P0–P1)

What to do in the first lab session, in order, with the exact commands. Every script below has been
rehearsed end to end on the simulator (`--uri sim://cf21bl`, the default); on the real drone only the
URI changes. The aim of the session: measured inputs (P0.1), a firmware and rpm check (P0.2), the real
sensor noise (P0.3), and the first identification flights (P1). Report Sec. 13.1 lists the later steps.

Commands run from the repository root (`swingtwin/`), in PowerShell or Git Bash.

---

## 0. Before the lab (laptop, at home)

- [ ] `.venv/Scripts/python -m pytest -q tests/test_cflib_real_api.py tests/test_fly_protocol.py tests/test_lab_noise_analysis.py`
  passes. This proves that the scripts use real cflib 0.1.34 correctly and that the sim rehearsal works.
- [ ] Rehearse the whole session on the simulator once (section 2 with `--uri sim://cf21bl`, the
  default). It takes about a minute and leaves the same files the lab will produce.
- [ ] Crazyradio driver (Windows): install it as Bitcraze's documentation describes (Zadig). Then plug
  in the radio and check that it is found:
  `.venv/Scripts/python -c "import cflib.crtp; cflib.crtp.init_drivers(); print(cflib.crtp.scan_interfaces())"`.
  Without a radio this prints `Cannot find a Crazyradio Dongle` and `[]`, which is what it printed on
  the development laptop on 2026-10-19 (cflib and its libusb DLL load; no radio plugged in).
- [ ] Charge every battery and label them; the thrust calibration holds for one drone and battery.
- [ ] Bring: 0.01 g scale, ruler or calliper, the beads and strings, spare propellers, tape for the
  floor marks, a phone for video (it is not ground truth, but it helps to explain a log).

## 1. P0.1–P0.2: measure, flash, check (no flight)

| Item | How | Goes to |
|---|---|---|
| Vehicle mass (battery, Loco deck, guards, hook; no payload) | scale, 0.01 g | `--scale-vehicle-g`; `configs/cf21bl_swingtwin.yaml` `vehicle.mass`; `identify_flight.py --vehicle-mass` (kg) |
| Each payload: bead + string + knot/hook part that hangs | scale | `--scale-payload-g` |
| String length, attachment point to bead centre | ruler | `--ruler-length-m` |
| Hook offset below the centre of mass, leg height, bead radius | ruler | config `attach_offset`, `ground.leg_height`, `payload.radius` (marked `MEASURE`) |
| Firmware | flash **2026.08** with Bitcraze's client; note the version the console prints | the twin replicates 2026.08 |
| rpm channels | arm on the floor (motors idle): `motor.m1_rpm`–`m4_rpm` must all be non-zero; note the idle rpm | model check (P0.2) |
| Loco positioning | anchors placed and configured; the estimate is steady with the drone still | needed by every flight |

Write the radio URI on the drone (e.g. `radio://0/80/2M/E7E7E7E7E7`). Below it is `$URI`.

## 2. P0.3–P1: record and fly

Safety first: a clear area, everyone behind the line, the bead hanging beside the drone on the floor
before take-off, a spare person on the laptop. **Ctrl-C lands the drone** (4 s per metre). The scripts
never use `stop()` to hold: it cuts the motors (report Sec. 4).

| # | What | Command (`$URI` = the radio URI) | Lasts |
|---|---|---|---|
| 1 | Static noise: drone on the floor, motors **off**, Loco running, nobody touching it | `fly_protocol.py static --uri $URI --hover-s 120 --out data/raw/static_001` | 2 min |
| 2 | Hover **without** payload | `fly_protocol.py hover --uri $URI --hover-s 30 --out data/raw/hover_001 --scale-vehicle-g <g>` | ~60 s |
| 3 | Noise analysis (laptop) | `experiments/lab_noise_analysis.py --static data/raw/static_001 --hover data/raw/hover_001` | s |
| 4 | Thrust calibration hover, **without** payload | `fly_protocol.py calibration --uri $URI --out data/raw/cal_001 --scale-vehicle-g <g>` | ~37 s |
| 5 | Identification flight, **with** payload k | `fly_protocol.py identify --uri $URI --out data/raw/ident_<k> --scale-vehicle-g <g> --scale-payload-g <g> --ruler-length-m <m>` | ~50 s |
| 6 | Identification (laptop) | `experiments/identify_flight.py --flight data/raw/ident_<k> --calibration data/raw/cal_001 --vehicle-mass <kg>` | ~10 s |

(`fly_protocol.py` is `experiments/flight_scripts/fly_protocol.py`; prefix every command with
`.venv/Scripts/python`.)

- Step 3 prints the measured noise next to the assumed values and the `SensorNoise.from_logged(...)`
  line for `twin_core/sensors/models.py`. The hover values for the IMU and the rotor jitter are upper
  bounds (they keep any real motion above 10 Hz). **This decides the noise regime of the trade study
  (report Sec. 10).** Keep the output and `noise_analysis.json`.
- Step 6 writes `identification.json` and `identification.png` into the flight folder. Compare the
  identified mass and length with the scale and the ruler (they are stored in `meta.json` under
  `measured`): that comparison is success criterion 1.
- Repeat 5–6 for each payload (and a second flight of one payload, for repeatability). Re-fly step 4
  after a battery change.
- If a flight looks wrong (drift, a hard landing, a slack string at take-off), keep the folder, write a
  note with `--note "..."` on the next flight, and do not delete anything: failed flights are data.

## 3. Bring back

- [ ] `data/raw/` (all flight folders, including failed ones) and `noise_analysis.json`.
- [ ] The measured values (the table in section 1), the firmware version, battery labels and voltages.
- [ ] Notes: anything the drone did that the simulator never did (that is where the twin is wrong).

After the session: enter the measured values in the config (`MEASURE` fields), paste the measured
noise, re-run the virtual-laboratory and trade-study scripts with it, and log the session in
`WORKLOG.md`.
