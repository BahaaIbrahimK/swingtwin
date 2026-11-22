# SwingSim link: telemetry and command schema (`swingsim.telemetry/1`)

The SwingSim server (`python -m swingsim`) serves the ground station on HTTP and a live link on the **WebSocket `ws://<host>:<port>/ws`** (default port 8765). All messages are JSON text frames. The format is versioned by the `schema` field, and fields are only ever added within a version.

This link is meant for the ground station **and for any live-twin consumer**. Each telemetry message carries every 100 Hz log-block row produced since the previous message, in exactly the radio bridge's format. A consumer can therefore rebuild the same tables the twin reads from a stored flight (`twin_core.io_flight`) with no loss and no resampling. The server's own live twin (M4, `swingsim/live.py`, see `docs/live/live_twin.md`) receives the same rows directly from the simulated firmware and publishes its estimate in the `twin_live` block.

Units are SI unless the name says otherwise (`_deg`, `_dps`, `rpm`). Frames: world x forward, y left, z up. Attitude quaternions are body-to-world, scalar last (`qx, qy, qz, qw`), as in `twin_core`.

## Server → client

### `hello` (once, on connect)

| Field | Content |
|---|---|
| `schema` | `"swingsim.telemetry/1"` |
| `drone` | `rotors_xy` (m, body, M1..M4), `yaw_sign`, `prop_radius`, `guard_radius`, `leg_height`, `attach_offset` (hook, body, m), `mass` (kg) |
| `volume` | flight volume `x`, `y` (extent, centred on the origin) and `z` (height), in m; `anchors`: 8 corner positions (Loco anchor markers) |
| `noise_presets`, `speeds` | allowed values for `set_noise` and `set_speed` |
| `config_file`, `data_dir` | the vehicle config used, and where recordings go |
| `history` | `columns` = `t, x, y, z, sp_x, sp_y, sp_z, theta_x_deg, theta_y_deg, rpm1..rpm4, twin_theta_x_deg, twin_theta_y_deg, twin_sigma_x_deg, twin_sigma_y_deg`; `rows` = the last 30 s at 25 Hz of simulated time (`null` where undefined; the four `twin_*` columns are the live twin's estimate and 1σ, `null` without a live twin or while it is inactive) |

### `telemetry` (50 Hz of wall-clock time)

| Field | Content |
|---|---|
| `t`, `tick` | Crazyflie clock: s since boot, and ms since boot (= the log timestamp `t_cf_ms`) |
| `sim` | `speed` (requested), `realtime_factor` (achieved sim s per wall s), `lagging` (CPU cannot keep up), `paused`, `noise` (preset) |
| `phase` | `DISARMED`, `ARMING`, `ARMED`, `FLYING`, `LANDING`, `MOTORS IDLE` (planner idle while the supervisor still reports flying, e.g. after a landing), `LANDED`, `LEVEL OUT`, `LOCKED`, `CRASHED` |
| `supervisor` | `state` (enum, see `firmware/supervisor.py`), `name`, `armed`, `can_fly`, `is_flying`, `locked`, `crashed`, `tumbled`, `info` (the firmware's `supervisor.info` bitfield) |
| `planner` | HL-commander planner: `state` (0 idle, 1 flying, 3 landing, 4 disabled), `name`, `finished` |
| `state` | **truth**: `pos` (m), `vel` (m/s), `quat`, `omega_dps` (body rates) |
| `estimate` | what the firmware sees (`stateEstimate.*`): `pos`, `vel`, `rpy_deg` (roll, pitch in the **legacy** sign: positive is nose up, yaw) |
| `setpoint` | HL-commander setpoint used by the controller: `active` (false = null setpoint, motors idle/off), `pos`, `vel`, `yaw_deg` |
| `motors` | `rpm` (DShot telemetry, as logged), `ratio` (`motor.m1..m4`, 0-65535), `dshot` (throttle 0-2047), `thrust_n` (truth, per rotor), `running` (motors allowed by the supervisor) |
| `battery` | `vbat` (V; constant in this version) |
| `contact` | `leg_normal_n` (floor force on the legs), `on_ground`, `payload_editable` (on the ground and disarmed) |
| `swing` | **truth** for the payload: `present`, `taut`, `theta_deg` (cable angle from the downward vertical toward +x and toward +y; `null` while the string is slack), `tension_n`, `payload_pos`, `bead_on_floor`, `mass_kg`, `length_m`, `radius_m` |
| `logs` | latest raw sample of each log block: `{"imu": {"t_cf_ms": …, "acc.x": …}, "mot": …, "att": …, "kin": …}`, with firmware names and units (acc in g, gyro in deg/s, rpm, V, m, m/s) |
| `log_rows` | **every** 100 Hz row since the previous message, per block: `{"imu": [[t_cf_ms, acc.x, acc.y, acc.z, gyro.x, gyro.y, gyro.z], …], "mot": [[t_cf_ms, m1_rpm, m2_rpm, m3_rpm, m4_rpm, pm.vbat], …], "att": [[t_cf_ms, qx, qy, qz, qw], …], "kin": [[t_cf_ms, x, y, z, vx, vy, vz], …]}`. Column order is `twin_core.sensors.log_schema.raw_columns(block)`. The rows of successive messages are contiguous (10 ms apart, no gaps or duplicates). |
| `recording` | `active`, `path` (while recording), `last` (the last saved flight) |
| `notices` | events since the previous message: `{"t", "level": "info" or "warning" or "critical", "text"}` (firmware rejections, emergency stop, flights saved) |
| `twin` | (part C) `status`, `busy`, `calibration` (κ or null), `windows`, `result` (`mass_g`, `mass_std_g`, `length_m`, `length_std_m`, `true_mass_g`, `true_length_m`) |
| `twin_live` | (M4) the live twin, computed from the log rows only (never the truth); table below |

#### `twin_live` (M4: the live swing estimate and the swing guard)

| Field | Content |
|---|---|
| `status` | `no_identification` (no parameters yet: no angle is given), `inactive` (height ≤ L + 0.10 m: the string may be slack), `tracking` (the latest grid row updated the filter), `coasting` (a row without measurement: predicted only), `stalled` (active, but no new estimate for > 0.25 s of simulated time) |
| `t`, `age_s` | Crazyflie time (s) of the latest estimate (a grid row of the 100 Hz log), and how far it lags the simulation clock |
| `active`, `tracking_s`, `height_m` | filter running; seconds since it started (take-off); `stateEstimate.z` used by the gate |
| `theta_deg`, `sigma_deg`, `rate_dps` | θ̂x, θ̂y (deg, cable from the downward vertical toward +x / +y, as `swing.theta_deg`), their 1σ (deg), θ̇ (deg/s); `null` when there is no estimate |
| `nis` | `mean` of the normalised innovation squared over the last `window_s` (2 s, both axes), its 95 % bounds `lo`, `hi` (χ², with the effective degrees of freedom of the identified innovation correlation), `n` terms, `consistent` (true / false; `null` while the window is less than half full) |
| `latency_ms` | host time from the sample nearest to a grid row to its estimate: `last_ms`, `mean_ms` (last 500), `p95_ms`, `max_ms`, `n` |
| `counts` | `rows` (grid rows), `updates`, `late` and `out_of_order` (packets dropped), `missing` (grid rows without a sample, per block), `reboots` |
| `params` | the identification in use (`null` = none): `length_m`, `length_std_m`, `mass_ratio`, `payload_mass_g`, `damping_per_s`, `frequency_hz` (√(g(1+μ)/L)/2π), `bias_mps2` [x, y], `accel_noise_std_g`, `process_noise`, `source`, `flight` |
| `pending_params` | true when a new identification arrived during a flight: it is used from the next take-off |
| `load` | CPU share of the live-twin worker thread over the last ~5 s (`null` without a worker) |
| `guard` | the swing guard: `enabled`, `limit_deg`, `cooldown_s`, `settle_s`, `armed` and `why` (e.g. `waits for FLYING (LANDING)`, `estimate settling`, `waits for the take-off to settle`, `waits for the move's swing to settle`, `armed; acts only during a move`, `inactive: limit … is not above the ambient swing (…)`), `metric_deg` = max over the axes of \|θ̂\| + 2σ, `action` (`slow` or `hold`), `ambient_deg` (95th percentile of the metric over the last 10 s of steady hover; `null` until 5 s are measured), `actions` and `holds` (counts), `e2e_ms_max` (log sample → command applied, worst so far), `last` (the last action: `t`, `ok`, `action`, `pos` [m], `metric_deg`, `limit_deg`, `axis`, `theta_deg`, `sigma_deg`, `slow_duration_s` for a slow-down, `e2e_ms`; or `null`), `alert` (true for 3 s of simulated time after an action) |

The fields marked **truth** exist only in simulation. A live-twin consumer must use only `logs` / `log_rows` (what the radio delivers on the real drone) and keep the truth for validation, as the identification code does with `truth.parquet`.

### `reply` (one per command)

`{"type": "reply", "id": <the command's id>, "cmd": …, "ok": true|false, "result": {…}, "error": "…"}`

## Client → server: commands

`{"cmd": "<name>", "id": <any>, …arguments}`. Numbers are validated, and an unknown command or an out-of-range value gives `ok: false` with a reason.

| Command | Arguments (defaults) | Effect / firmware path |
|---|---|---|
| `arm` / `disarm` | | supervisor CMD_ARM_SYSTEM. Arming is accepted only in "pre-flight checks passed". |
| `takeoff` | `height` (1.0 m, 0.1 to volume z), `duration` (2.5 s), `keep_yaw` (true) | HL takeoff2. EBUSY unless armed. |
| `go_to` | `x`, `y`, `z` (required, inside the flight volume), `yaw_deg` (0), `duration` (2.0 s), `relative` (false), `linear` (false) | HL go_to2 |
| `hold` | `duration` (1.0 s) | HL go_to to the current position estimate (never `stop`). Also sent by the live twin's swing guard when its action is `hold`. |
| `land` | `height` (0.0), `duration` (default max(3 s, 4 s per metre); see the WORKLOG for why) | HL land2 |
| `stop` | | HL stop: motors to idle thrust; an airborne drone falls |
| `emergency_stop` | | supervisor CMD_EMERGENCY_STOP: motors off, locked until `reset` |
| `crash_recovery` | | supervisor CMD_RECOVER_SYSTEM |
| `set_payload` | `mass_g`, `length_m`, `radius_mm`, or `none: true` | only on the ground and disarmed. The bead is laid on the floor. |
| `set_noise` | `preset` | sensor-noise preset (`none`, `assumed_inflight`) |
| `set_speed` | `speed` ∈ {0.25, 0.5, 1, 2, 4} | wall-clock pacing |
| `pause` | `paused` (toggle) | |
| `set_param` | `name`, `value` | simulated parameter TOC (e.g. `posCtlPid.xVelMax`) |
| `reset` | | reboot on the floor (saves a running recording first) |
| `record_start` / `record_stop` | | record the session in the `io_flight` format. The result's `path` is the flight folder. |
| `calibration_hover` / `identify` | | part C: see `swingsim/twin.py`. A successful `identify` also gives the live twin its parameters (from the next flight on; kept in `<data_dir>/live_params.json`). |
| `set_guard` | `enabled` (bool), `limit_deg` (1 to 60, default 15), `action` (`slow` default, or `hold`), `cooldown_s` (0.5 to 30, default 3) | the live twin's swing guard (M4); acts only during a move (`docs/live/live_twin.md` §3). A limit not above the measured ambient swing is refused. The reply's `result.guard` is the guard state. |

### Who sent a command: `source`

Every command that reaches the virtual Crazyflie (`arm`, `disarm`, `takeoff`, `go_to`, `hold`, `land`, `stop`, `emergency_stop`, `crash_recovery`, `set_payload`, `set_noise`, `set_param`) is entered in the simulator's command log, and so in `meta.json` → `commands` of a recorded flight, with a `source`:

| `source` | Sender |
|---|---|
| `user` | the ground station (every command received on the WebSocket) |
| `autopilot` | a scripted mission of the server (the calibration hover) |
| `twin` | the live twin's swing guard: a `go_to` to the move's own target (slow-down) or a `hold`. The entry also has `twin`: `reason` (`swing_guard`), `action`, `metric_deg`, `limit_deg`, `axis`, `theta_deg`, `sigma_deg`, `t_estimate`, `slow_duration_s` (slow-down), `e2e_ms` |

Entries without `source` come from scripts that drive the simulator directly (not through the server).

### Recorded live estimates

A recorded flight also gets `live_twin.parquet` (one row per 10 ms grid row of the recording: `t`, `status`, `active`, `theta_x`, `theta_y`, `sigma_x`, `sigma_y` in rad, `nis_x`, `nis_y`, `latency_s`, `guard_metric_deg`) and `live_twin.json` (the parameters used, the guard settings, the guard actions, flight-level NIS and latency figures).
