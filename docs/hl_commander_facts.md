# Flying from the floor: high-level commander, supervisor and stabilizer loop

Compiled 2026-10-17 for SwingSim (Step 5A). It complements `firmware_facts.md`, which covers the
controller, mixer and motor path. Every behaviour replicated in `twin_core/firmware/planner.py`,
`hl_commander.py`, `supervisor.py`, `stabilizer.py` and the controller-mode additions in
`controller_pid.py` is listed here with its source. The same labels are used:

- `Lnn` is line nn of the named file at the pinned commit.
- **DERIVED** means I computed it from the cited code.
- **UNVERIFIED** means I could not confirm it from a primary source.

## S0. Sources

| Source | Version | Files read |
|---|---|---|
| `bitcraze/crazyflie-firmware` | tag 2026.08, commit `54f31e243a0b28b67efef5ba20dbb6d9890a5478` (raw files from raw.githubusercontent.com) | `src/modules/src/planner.c`, `interface/planner.h`, `src/modules/src/pptraj.c`, `interface/pptraj.h`, `interface/math3d.h`, `src/modules/src/crtp_commander_high_level.c`, `src/modules/src/supervisor.c`, `supervisor_state_machine.c/.h`, `crtp_supervisor.c`, `stabilizer.c`, `commander.c/.h`, `controller/controller_pid.c`, `controller/position_controller_pid.c`, `power_distribution_quadrotor.c`, `src/utils/src/pid.c`, `src/drivers/src/motors.c`, `src/modules/src/Kconfig`, `src/platform/interface/platform_defaults.h` |
| `bitcraze/crazyflie-lib-python` (cflib) | release 0.1.34 (2026-09-30, commit `3c1cb0d0`) | `cflib/crazyflie/high_level_commander.py`, `supervisor.py`, `log.py`, `param.py`, `syncCrazyflie.py`, `syncLogger.py`, `__init__.py`, `cflib/utils/callbacks.py` |

Permalink prefix: `FW = https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478`.

---

## S1. The planner (`planner.c`, `pptraj.c`), replicated in `firmware/planner.py`

| Behaviour | Source |
|---|---|
| The planner has four states: IDLE (0, "motors off"), FLYING (1, "follow a trajectory, then hover at its endpoint"), LANDING (3, "cut motors when it ends") and DISABLED (4, "not producing setpoints but also not wanting motors off"). | planner.h L47-57 |
| The on-board planner holds a **single** polynomial piece. | planner.h L77 |
| `plan_stop` sets IDLE. `plan_disable` sets DISABLED. | planner.c L74-77, L101-104 |
| **Takeoff is accepted only from IDLE** (it returns 1 otherwise). It plans a vertical rest-to-rest 7th-order move from the current position to `hover_height` at the same x, y, and turns yaw the shortest way. | planner.c L45-58, L154-167 |
| **Land is accepted in any state except LANDING.** It uses the same vertical plan and sets LANDING. | planner.c L169-182 |
| `plan_current_goal`: a LANDING plan that has finished switches to **IDLE**, but still returns its final evaluation once. FLYING returns the evaluation. IDLE and DISABLED return an invalid (NaN) evaluation. | planner.c L111-125 |
| **go_to plans from the current evaluation: position, velocity, yaw rate ω_z and acceleration.** The end state is the goal with v = a = 0 and ω_z = 0. It is rest-to-rest only when the plan starts from rest. | planner.c L184-217 (L206-208) |
| go_to `relative`: goal = current position + offset, goal yaw = current yaw + offset. | planner.c L186-189 |
| go_to `linear`: start and end velocity are (goal − start)/T, yaw rate is Δyaw/T, and the acceleration is 0. It uses the same 7th-order planner. | planner.c L197-204 |
| `plan_go_to` evaluates `plan_current_goal(t)` and plans from it. | planner.c L219-223 |
| `poly7_nojerk`: p, v and a are matched at both ends, jerk = 0 at both ends (poly[3] = 0). For T ≤ 0 it is the constant end state. | pptraj.c L148-178 |
| Horner evaluation, derivative and time stretch. | pptraj.c L111-118, L121-127, L93-101 |
| `poly4d_eval`: position, velocity, acceleration and jerk. The body rates come from differential flatness: z_body ∥ a + g e3, h = jerk⊥z_body / \|a + g\|, ω = (−h·y_body, h·x_body, z_body,z · ẏaw). | pptraj.c L292-330 |
| After the end of the trajectory, the end point is held with v = a = jerk = ω = 0. | pptraj.c L373-383 |
| A trajectory is finished when t − t_begin ≥ duration. | pptraj.h L181-184 |
| `piecewise_plan_7th_order_no_jerk` uses one piece, timescale 1 and shift 0. The yaw polynomial has zero acceleration at both ends. | pptraj.c L434-447 |
| Angles: `normalize_radians` uses C `fmodf` with a signed π. `shortest_signed_angle_radians` uses a floored modulo, so the result is in [−π, π). | math3d.h L51-58, L62-66, L70-75 |

DERIVED: from rest, `poly7_nojerk` equals Step 2's `RestToRest` smoothstep 35τ⁴ − 84τ⁵ + 70τ⁶ − 20τ⁷ (`test_rest_to_rest_plan_is_the_step2_trajectory`).

## S2. The high-level commander (`crtp_commander_high_level.c`), in `firmware/hl_commander.py`

| Behaviour | Source |
|---|---|
| "Last known setpoint" `pos`, `vel`, `yaw` (rad) are 0 at init. Every takeoff, land and go_to from IDLE starts from these. | L101-103, L316-318 |
| `crtpCommanderHighLevelGetSetpoint` runs only on **100 Hz** ticks (`RATE_DO_EXECUTE(RATE_HL_COMMANDER, step)`), with t = `usecTimestamp()/1e6`. | L345-352 |
| While the planner is IDLE or DISABLED, `pos`/`vel`/`yaw` **track the state estimate**. IDLE then returns the **null setpoint** ("when the HLcommander is stopped, it wants the motors to be off"). DISABLED leaves the setpoint unchanged. | L356-373 |
| While a plan runs, the setpoint gets position, velocity, yaw (deg), body rates (deg/s), acceleration and jerk. Modes: x/y/z = `modeAbs`, yaw = `modeAbs`, roll/pitch/quat = `modeDisable`. `pos`/`vel`/`yaw` become the plan's output. | L374-405 |
| An invalid evaluation while active disables the planner (programming-error guard). | L407-411 |
| `takeoff2(height, yaw, useCurrentYaw, duration)` → `plan_takeoff(pos, yaw, ...)`. It returns **EBUSY** while blocked. | L511-531 |
| `land2` mirrors takeoff2 with `plan_land`. | L579-599 |
| `takeoff_with_velocity` / `land_with_velocity`: duration = \|Δh\|/v, default v = 0.5 m/s (params `hlCommander.vtoff`/`vland`). | L533-560, L601-628, L112-113, L1084-1105 |
| **`stop` → `plan_stop` (IDLE), with no blocked check.** The next setpoint is the null setpoint, so the motors are cut. | L630-639 |
| `go_to` (legacy, always smooth) and `go_to2` (smooth or linear): from IDLE or DISABLED, the plan starts from a static eval with `pos`, `vel`, `yaw` and **acc = 0, ω = 0**. Otherwise it plans from the planner's current goal. | L641-701 (static `ev` L643-647, L674-678) |
| `crtpCommanderBlock(true)`: if not already blocked and the planner is active, the planner is stopped. Blocked commands return EBUSY. | L929-949 |
| Command packets are handled by the HL task as they arrive. The reply carries the return code. | L470-485 |

cflib 0.1.34 side:

| Behaviour | Source |
|---|---|
| `takeoff(absolute_height_m, duration_s, group_mask=ALL_GROUPS, yaw=0.0)` sends COMMAND_TAKEOFF_2. `yaw=None` means use the current yaw. `land` is the same with COMMAND_LAND_2. | `high_level_commander.py` L83-131 |
| `go_to(x, y, z, yaw, duration_s, relative=False, linear=False, group_mask)` sends COMMAND_GO_TO_2 for protocol ≥ 8. | L144-193 |
| `stop(group_mask)` sends COMMAND_STOP. | L133-142 |
| `supervisor.send_arming_request(do_arm)` sends CMD_ARM_SYSTEM. `send_emergency_stop()` sends CMD_EMERGENCY_STOP. Both are on the supervisor port for CRTP protocol ≥ 12. | `supervisor.py` L259-320 |
| `param.get_value` returns the value **as a string**. | `param.py` L209-215, L376-388 |
| Log data arrive with a **24-bit** ms timestamp and are unpacked per `fetch_as`. | `log.py` L334-348, `_new_packet_cb` L627-632 |

### What happens after `land`, and when the motors stop (DERIVED from S1-S4)

1. When the land trajectory ends, the planner goes **IDLE** (planner.c L114-117). The HL commander now returns the null setpoint. All modes are disabled and thrust is 0 (L363-369).
2. The PID controller sees thrust 0. It zeroes the commands and resets every PID (controller_pid.c L161-179).
3. The motors run at **idle thrust 7000** while armed. The mixer gives 0, battery compensation returns 0 below `THRUST_MIN`, and `capMinThrust` raises each motor to the idle thrust (power_distribution_quadrotor.c L76-82, L183-187).
4. If the drone has not reached the floor when the trajectory ends, it **drops**. In the simulator, a land to z = 0 over 3 s cuts the motors with the drone still about 6 cm up, because the PID lags the plan.
5. The supervisor still reports **Flying** until no motor has been above idle for **2 s** (IS_FLYING_HYSTERESIS, supervisor.c L56, L278-301). It then reports **Landed**.
6. After a further **3 s** in Landed (LANDING_TIMEOUT_MS) it goes Landed → Reset → pre-flight checks, which **disarms**: `supervisorRequestArming(false)` in `postTransitionActions` (supervisor.c L443-449). From then on `motorsStop()` sets every ratio to 0 (stabilizer.c L360-367, motors.c L378-391).

So the HL commander is idle immediately, the propellers idle for about 5 s, and the motors stop about 5 s after the land trajectory ends. To fly again within the 3 s in Landed, a takeoff is enough. After that, the drone must be re-armed. `tests/test_crazyflie_sim.py::test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms` checks this timeline (2.0 s and 3.0 s ± 0.1 s).

### Why "hold" must be a go_to

`stop()` makes the planner IDLE, so the next setpoint is the null setpoint and the motors drop to idle thrust: **the drone falls** (`test_stop_cuts_motors_but_hold_hovers_in_place`). Hovering in place is `go_to(current position estimate, current yaw, T)`. It is planned from the current setpoint's position, velocity and acceleration, so a moving drone brakes smoothly.

## S3. The stabilizer loop and the commander (`stabilizer.c`, `commander.c`), in `firmware/stabilizer.py`

| Behaviour | Source |
|---|---|
| Order inside one 1 kHz iteration: sensors, estimator, `canFly = supervisorCanFly()`, `crtpCommanderBlock(!canFly)`, the HL setpoint if `canFly` (priority HIGHLEVEL), `commanderGetSetpoint`, **setpoint zeroed if !canFly**, `supervisorUpdate`, `supervisorOverrideSetpoint`, controller, then `controlMotors` + DShot if the motors are allowed, otherwise `motorsStop`. | stabilizer.c L317-384 |
| `commanderSetSetpoint` stamps `timestamp = xTaskGetTickCount()` when priority ≥ the current priority. The queue starts with the null setpoint at priority DISABLE (0). | commander.c L57-91 |
| The controller always runs. When the motors are not allowed, `motorsStop` writes ratio 0 and still bursts DShot, so the RPM telemetry keeps coming. | stabilizer.c L356-367, motors.c L378-391 |
| Battery compensation (and its voltage filter) runs only inside `controlMotors`, i.e. while the motors are allowed. The filter starts at 4.2 V. | stabilizer.c L208-219, L255-261 |

Simplification: only the HL commander produces setpoints. There are no low-level CRTP setpoints, so the priority logic reduces to "latest HL setpoint, stamped with its tick".

## S4. The supervisor (`supervisor.c`, `supervisor_state_machine.c`, `crtp_supervisor.c`), in `firmware/supervisor.py`

Build: the cf21bl defconfig has `CONFIG_MOTORS_REQUIRE_ARMING=y` (so **no auto-arming**, supervisor.c L61-65), bidirectional DShot is on (RPM checks enabled), and the idle thrust is 7000 (`firmware_facts.md` Q1.2).

| Behaviour | Source |
|---|---|
| States: not initialised, pre-flight checks not passed/passed, arming, ready to fly, flying, landed, reset, warning level out, exception free fall, locked, crashed. | supervisor_state_machine.h L29-43 |
| Transition tables. They are evaluated in order and the first match wins. Combiners: ALL = all triggers set and no negated trigger set. ANY = any trigger set **or** not all negated triggers set. | SM L73-371, L383-429 |
| Updated at **25 Hz**, with the tick in ms. | supervisor.c L588-610 |
| `canFly` in ReadyToFly, Flying, WarningLevelOut and Landed. Motors allowed in those states plus **Arming**. | supervisor.c L132-140, L644-651 |
| **Arming request accepted only in "pre-flight checks passed".** | supervisor.c L150-152, L262-273; crtp_supervisor.c L158-169 |
| Arming → ReadyToFly when **all four RPMs are in [1000, 3500] for 200 ms**. Out of range for > 2 s (spin-up timeout) → back to pre-flight checks, disarmed. | supervisor.c L208-229, L531-535; Kconfig `MOTORS_ARMING_RPM_MIN/MAX/DURATION_MS`; platform_defaults.h L185-187 |
| Is-flying = any motor ratio **above** idle thrust, with **2 s** hysteresis. | supervisor.c L56, L278-301 |
| Landed is entered when not flying. Landed → Reset (disarm) when not armed or after **3 s** (landing timeout). Landed → Flying when flying again. | SM L246-274; supervisor.c L183-190; platform_defaults.h L180-182 |
| Pre-flight timeout: ReadyToFly for **30 s** without flying → disarmed. | supervisor.c L174-181; platform_defaults.h L175-177 |
| Disarm while flying → Reset → motors stop. | SM L217-225 |
| **Emergency stop** (CMD_EMERGENCY_STOP) is **latched** → ExceptFreeFall → **Locked** (reboot required). Also set by param `stabilizer.stop`. In the Landed state the table has no emergency-stop transition, so it takes effect after Reset. | crtp_supervisor.c L150-152, L197-199; supervisor.c L489-499; SM L246-274, L316-334 |
| Tumble: acc.z < 0.5 g for > 1 s, or < −0.2 g for > 0.1 s. Free fall (\|acc\| < 0.1 g on all axes) resets the timer. While Flying → **Crashed** (motors off). Recovery only when not tumbled. | supervisor.c L311-359, L192-205; platform_defaults.h L151-172 |
| Crash detection by G-force is off by default (`CONFIG_SUPERVISOR_CRASH_DETECTION_G` = 0). | Kconfig L298-304 |
| Commander watchdog: setpoint age > **0.5 s** → WarningLevelOut (x/y disabled, level, hold z). > **2 s** → free fall → locked. The HL commander refreshes the setpoint every 10 ms, so it never fires in HL flight. | supervisor.c L58-59, L481-487, L625-635 |
| Motors not responding: in a can-fly state, any RPM non-zero and < 500 for 200 ms → free fall → locked. | supervisor.c L231-259 |
| `supervisor.info` bitfield: can-arm, armed, auto-arm, can-fly, is-flying, tumbled, locked, crashed, HL active (FLYING or LANDING), trajectory finished, HL disabled, deck fault. | supervisor.c L540-586, L707-728 |
| `supervisorOverrideSetpoint`: no change in Arming/ReadyToFly/Landed/Flying. Level-out in WarningLevelOut. Null setpoint otherwise. | supervisor.c L612-642 |

**The idle RPM depends on the motor model (consequence for the model).** With the paper's cubic thrust curve, the model spins the idle thrust (7000, DShot 218) at **3,540-4,205 rpm** for V_bat = 3.7-4.2 V. That is outside the firmware's arming window, so the simulated Brushless could never arm. The cubic is fitted on the flight range and is negative below 2,209 rpm. The config therefore uses a C¹ quadratic branch below 12,016 rpm (`thrust_low_speed: quadratic_tangent`, `params.py`). It gives an idle of 2,590-3,440 rpm and leaves every speed above 12,016 rpm unchanged (hover is 16,000-18,000 rpm). The real idle speed is **UNVERIFIED** and should be MEASURED: log `motor.m1_rpm` while armed on the ground in P0.

## S5. Controller modes (`controller_pid.c`, `position_controller_pid.c`), added to `firmware/controller_pid.py`

| Behaviour | Source |
|---|---|
| **A change of setpoint mode resets every PID and the position D-filters** ("to prevent control bump"). The previous mode is a zero-initialised static. | controller_pid.c L66-72, L81-83 |
| `controllerPidReinitialize` resets the position PIDs at the current position (velocity PIDs at 0) and the attitude PIDs at the current attitude, and sets the desired roll/pitch to the current roll/pitch. | controller_pid.c L43-50; position_controller_pid.c L269-286; pid.c L205-211 |
| Yaw setpoint at 500 Hz: `modeVelocity` integrates the yaw rate, `modeAbs` copies the yaw. | controller_pid.c L85-113 |
| `mode.z == modeDisable` → thrust = setpoint thrust. x or y disabled → roll/pitch from the setpoint. roll/pitch `modeVelocity` → rate override. | controller_pid.c L119-139 |
| Position controller: non-absolute axes use the setpoint velocity, rotated by yaw unless `velocity_body` is set. | position_controller_pid.c L211-231 |
| Thrust 0 → all commands 0 and every PID reset. | controller_pid.c L161-179 |

**Take-off consequence (DERIVED, found in simulation):** the mode change at take-off resets the z-velocity integrator. `thrustBase` (30,000 ≈ 37 g) is below the hover thrust (47 g bare, 59 g with the bead), so the drone leaves the floor about 1 s late and lags the take-off plan. The z-position integrator (ki = 0.5) winds up to about 0.65 m·s and the drone **overshoots by 9-10 cm**, then creeps back with a time constant of about 3.4 s: within 1 cm only about 15 s after take-off. This is checked in `test_takeoff_and_go_to_reach_their_targets`. **To verify on hardware** in P0.

## S6. Not modelled / UNVERIFIED

1. **ESC behaviour at low throttle and the real idle RPM.** See S4. The DShot-to-voltage mapping is the same assumption as in `firmware_facts.md` (UNVERIFIED item 3).
2. **EBUSY = 16.** This is the newlib/POSIX value. The packet reply carries the return code in `data[3]` (L481-483), but I did not check the errno header of the firmware toolchain. UNVERIFIED.
3. **Command timing.** In the simulator a command is applied between two stabilizer ticks, with t = the last tick's time. On the drone the HL task handles the packet asynchronously, about 1 ms later. Radio latency and packet loss are not modelled.
4. **Battery** voltage is constant (no discharge, no low-battery warnings or `pm` state machine).
5. Not simulated: the deck supervisor, the emergency-stop watchdog (`send_emergency_stop_watchdog` raises NotImplementedError), low-level setpoints and their priorities, spirals, group masks other than "all". (Uploaded trajectories were added in Step 6, see S7.)
6. **Estimator.** The state estimate is the true state plus the configured noise (as in Step 2), not a Kalman replica. The supervisor and controller therefore see the true attitude.
7. **Float precision.** The firmware uses float32 and the replica float64. Log values passed through the cflib facade are packed as the radio does (float32, FP16, uint16).
8. **Floor contact** uses legs under the motors, 25 mm below the CoM, and penalty-contact parameters chosen for no visible sink or bounce (`configs/cf21bl_swingtwin.yaml`, section `ground`). The geometry is an estimate (MEASURE). Collisions between the bead and the drone are not modelled.

## S7. Uploaded trajectories (the return arrow), in `firmware/planner.py`, `firmware/hl_commander.py`, `sim/crazyflie.py`, `sim/cflib_facade.py`

Added in Step 6 (Decision agent). Sources, same pins as S0: firmware `crtp_commander_high_level.c` (lines below without a file name), `interface/crtp_commander_high_level.h`, `planner.c/.h`, `pptraj.c/.h`, `interface/math3d.h`, `mem.c`, `crtp_mem.c`; cflib 0.1.34 (commit `3c1cb0d024fef6f45d08f0ad236a22ac395dd924`) `cflib/crazyflie/mem/trajectory_memory.py`, `mem/__init__.py`, `mem/memory_element.py`, `high_level_commander.py`. Tests: `tests/test_decision_return_arrow.py`, `tests/test_decision_fly_route.py`.

**Trajectory memory and upload**

| Behaviour | Source |
|---|---|
| The trajectory memory is a 4096-byte, zero-initialised array ("4k allows us to store 31 poly4d pieces"). | L81-89 |
| It is registered with the memory subsystem as `MEM_TYPE_TRAJ` (size, read and write handlers). | L115-124, L308 |
| **A write is all or nothing:** refused (false) when offset + length > 4096, with nothing copied. A read is refused the same way. | L1047-1068 |
| The memory module answers each write packet with STATUS_OK (0) or EIO. | `crtp_mem.c` L222-240 (L237) |
| cflib splits a write into **24-byte packets**. The first packet answered with an error ends the request and calls the failure callback; earlier packets stay written. | cflib `mem/__init__.py` L140-235 (`_WriteRequest`, `MAX_DATA_LENGTH = 24`), L568-605 |
| A `Poly4D` piece is packed as 4 × 8 little-endian float32 coefficients (x, y, z, yaw; ascending powers of the local time) followed by the float32 duration: 132 bytes, exactly `struct poly4d`. | cflib `trajectory_memory.py` L32-53; `pptraj.h` L84-88 |
| `write_data` returns the number of bytes; `write_data_sync` returns True only if every packet was accepted. | cflib `trajectory_memory.py` L182-216 |
| DERIVED: 31 pieces (4092 bytes) fit. With 32 pieces (4224 bytes) the packet at address 4080 is refused, so bytes 0-4079 are written and the upload reports failure. | from the rows above; tested |

**Defining and starting**

| Behaviour | Source |
|---|---|
| There are 31 trajectory definitions (ids 0-30). `define_trajectory` stores {location = MEM, type, offset, n_pieces}; an id ≥ 31 gives ENOEXEC. **There is no blocked check and no check of the offset or the piece count against the memory.** | header L49; L813-820 |
| The packet carries the id and the piece count as uint8 and the offset as uint32 (cflib packs `<BBBBIB`). | cflib `high_level_commander.py` L274-290 |
| cflib `start_trajectory(trajectory_id, time_scale=1.0, relative_position=False, relative_yaw=False, reversed=False, group_mask)` sends COMMAND_START_TRAJECTORY_2 (`<BBBBBBf`, CRTP protocol ≥ 10). | cflib `high_level_commander.py` L234-272 |
| `start_trajectory2`: EBUSY while blocked. For a defined POLY4D trajectory: t_begin = now, the time scale, n_pieces, and `pieces` = a **pointer into the trajectory memory**; then `plan_start_trajectory(reversed, relativePosition, relativeYaw, pos, yaw)` with the last known setpoint position and yaw. | L771-811 (L783-790) |
| DERIVED: an **undefined id** (location INVALID) or an id ≥ 31 **returns 0 and does nothing**: the drone keeps doing what it did. | L777-810 |
| Compressed trajectories: ENOEXEC if the time scale is not 1 or reversed is set. | L791-808 |
| `plan_start_trajectory` has **no planner-state check** (it also starts from IDLE). It sets FLYING, the PIECEWISE type and the reversed flag. With relative position, the shift is start_from minus the trajectory's first point (its last point when reversed), evaluated with zero shift and **no rotation**. With relative yaw (only together with relative position), `shift_yaw` is the shortest signed angle from the trajectory's start yaw to the current yaw. Without relative position, shift = 0 and shift_yaw = 0. | `planner.c` L328-363 |
| `plan_eval` plays the trajectory forward or reversed. | `planner.c` L127-152 |
| `piecewise_eval`: the pieces are walked with durations × time scale. Each piece is time-stretched (coefficient k scaled by s^-k) and evaluated; then `traj_eval_transform` **rotates position, velocity and acceleration about the world z axis through the origin** by `normalize_radians(shift_yaw)`, adds that angle to the yaw, and adds the shift to the position. Jerk and body rates are not rotated. After the end, the last point is held with v = a = jerk = ω = 0. | `pptraj.c` L351-383, L332-344, L93-101; `math3d.h` L531-551 (Rodrigues, counter-clockwise) |
| `piecewise_eval_reversed`: the pieces are walked from the last one. The shift is added to the constant coefficients (**no rotation; shift_yaw is ignored**), and the piece is stretched, reflected (odd coefficients negated) and evaluated at (t − stretched duration). So the position is p(D − t), the velocity −p′(D − t), the acceleration p″(D − t). After the end, the first point + shift is held. | `pptraj.c` L385-414, L103-108, L214-220 |
| A trajectory is finished when t − t_begin ≥ Σ durations × time scale. A finished uploaded trajectory stays FLYING: the drone hovers at the end point. A later go_to is planned from that held point. | `pptraj.h` L157-184; `planner.c` L111-125, L219-223 |

**Consequences (DERIVED, tested in `test_decision_return_arrow.py`):**
1. With relative yaw, the rotation is about the world origin and the shift is computed before it. So **a trajectory that does not start on the z axis does not begin at the current setpoint**: p(0) = R·p0 + (start − p0). Relative trajectories should be written to start at the origin. The SwingTwin route uses absolute coordinates (no relative flags).
2. Time scale s: position p(t/s), velocity p′(t/s)/s, acceleration p″(t/s)/s².
3. Because the pieces are read in place, rewriting the memory while a trajectory runs changes the flight. Upload before `start_trajectory`, and do not reuse the memory region while it flies.
4. Starting an undefined id is silent. The flight script checks that the upload succeeded and that the definition was sent before it starts the trajectory.

**Replica differences**
- Arithmetic is float64. The coefficients are read back as float32 (exactly the stored values), so the flown reference is the float32 route. For 1-1.5 m routes it differs from the float64 `RouteSpec.reference` by ≤ 2e-6 m and ≤ 1e-5 m/s (tested). With float64 pieces, the planner path matches the route to 1e-9.
- A definition that reaches past the memory (offset + 132·n_pieces > 4096, or n_pieces = 0) makes the firmware read outside `trajectories_memory` (undefined behaviour). The replica raises `TrajectoryUndefinedBehaviour` when such a trajectory is started.
- Not replicated: compressed trajectories (NotImplementedError), the deprecated COMMAND_START_TRAJECTORY (v1), memory reads over CRTP (the simulator has `mem_read`), and the float32 time base.
- The upload is applied between two ticks, instantly. On hardware, a 31-piece upload is 171 memory packets over the radio.

**Closed-loop check:** with no sensor noise, the same route flown through the trajectory memory on `CrazyflieSim` (HL commander, supervisor, hybrid cable) scores exactly like `decision.simulate.simulate_outcome` (reference fed directly). For the 1 m / 1.5 s plain route with the 12 g bead, the peak swing is 19.623837° in both. The states are bit-identical until the ≤ 1e-6 m float32 setpoint difference crosses an int16/DShot quantisation step, about 1 s after the move (`test_uploaded_route_in_crazyflie_sim_matches_the_forecast_model`).

**UNVERIFIED (S7)**
1. ENOEXEC = 8 is the newlib value. It was not checked in the firmware toolchain's errno header (same caveat as EBUSY, S6.2).
2. The trajectory memory's id in the memory TOC: the facade uses 1 (after the memory tester). Scripts select the memory by type, as cflib's examples do.
3. The radio upload time and packet loss during the upload were not measured.
4. In the replica, a started trajectory's first setpoint comes at the next 100 Hz stabilizer tick. On the drone, the HL task handles the packet asynchronously (≤ 10 ms difference).
