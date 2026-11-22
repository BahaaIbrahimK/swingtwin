# SwingTwin: SysML system model (content for Cameo Systems Modeler)

AE 541 *Digital Twin in Modern Engineering* (KFUPM, Dr Mohammad Irfan Alam), capstone deliverable "A SysML system model: requirements, structure, behaviour, parametrics" (Module 00, due M1-M2; Assignment 1).

This file holds the complete content of the model, so that the team can enter it in Cameo quickly and defend every element. Every block, value, interface and equation comes from the repository or the proposal, and the source is cited next to it. Nothing here is aspirational unless it is marked so.

**State of the model:** 2026-10-17, during Step 6 of the work log (`../WORKLOG.md`, one folder above the repository). Everything marked *implemented* exists in the code and is tested in simulation. Three Step 6 agents (decision layer, surrogate, live twin) are building more of the twin in parallel. Their modules and test files already exist (`twin_core/decision/decide.py`, `twin_core/surrogate/`, `twin_core/estimation/live_swing.py`), but none had been reported finished when this model was last updated, so their parts are marked *in development* and are not counted as verification. No real-drone data has been used yet.

---

## 0. Reading guide

### 0.1 Files

| File | Content |
|---|---|
| `docs/sysml/SwingTwin_SysML_model.md` | this file: the whole model, organised by diagram |
| `docs/sysml/requirements.csv` | requirements for Cameo's CSV/Excel import; the single source of Sec. 2 |
| `docs/sysml/build_requirements.py` | regenerates Sec. 2 of this file and `diagrams/01_requirements.puml` from the CSV |
| `docs/sysml/cameo_build_guide.md` | step by step: building the model in Cameo, and what to show in the defence |
| `docs/sysml/diagrams/*.puml` | PlantUML sources of the eight diagrams, to preview before entering them in Cameo |
| `tests/test_sysml_docs.py` | checks that every test and file cited here exists, and that the CSV and this file agree |

### 0.2 Stable identifiers

| Prefix | Element | Example |
|---|---|---|
| `STK-nn` | stakeholder requirement | STK-01 per-delivery decision |
| `REQ-<group>-nn` | system requirement | REQ-FID-01 effective length within +/-10 % |
| block name (UpperCamelCase) | block, interface block or item type | `SwingIdentifier` |
| `IF-nn` | item flow (a row of the interface table) | IF-03 rotor speeds |
| `SM-n`, `ACT-n`, `SD-n` | state machine, activity, sequence | SM-1 flight phases |
| `CB-nn` | constraint block | CB-08 calibrated-ratio mass |
| `BDD-1`, `IBD-1`, `PAR-1`, `REQ-D` | diagrams | |

IDs are never renumbered. A removed element keeps its ID and is marked obsolete.

### 0.3 Status tags

- **implemented**: in the code and covered by tests (simulation only).
- **in development**: being built now by a Step 6 agent (decision layer, surrogate or live twin; WORKLOG "Step 6").
- **planned**: in the proposal, not started (e.g. the M2 database, the M5 container).
- **MEASURE**: a value to replace with our own lab measurement in phase P0.
- **UNVERIFIED**: a fact not confirmed from a primary source (`docs/firmware_facts.md`, `docs/hl_commander_facts.md`).

### 0.4 Conventions (from `twin_core/__init__.py`, Handbook Sec. 4)

- World frame x forward, y left, z up (m); gravity g = 9.81 m/s^2 along -z (the firmware value).
- Body frame x forward, y left, z up through the rotor plane. Attitude is the quaternion (qx, qy, qz, qw), body to world. The logged Euler `stateEstimate.pitch` has an inverted sign and is never used.
- Motors: M1 front-right (CCW), M2 back-right (CW), M3 back-left (CCW), M4 front-left (CW). The spin directions are derived from the mixer signs (UNVERIFIED in text).
- Swing angles (theta_x, theta_y): the cable from the downward vertical, positive toward +x and +y.
- SI inside the twin. Log units (g, deg/s, rpm; 65535 = invalid rpm) are converted only in `twin_core/sensors/log_schema.py`.
- Time: the Crazyflie clock in ms since boot (`t_cf_ms`); blocks are aligned on it, never on the PC arrival time.

### 0.5 Main sources

- Proposal: `202510630_Bahaa_Karawia_Project_Proposal.tex` (in `../proposal/`): requirements, budgets, success criteria, architecture, interface table, Eqs. (gonogo), (timing), (freq), (zv), (residual), (quadx)-(quadphi), (pend), (tension), (ukfstate), (nis).
- Lectures: AE 541 Modules 00 (deliverables), 01a (four twin properties, the loop), 01b (four ISO 23247 bands, interface table, three budgets, probabilistic graphical model).
- Code: `twin_core/`, `swingsim/`, `experiments/`, `configs/cf21bl_swingtwin.yaml`; facts in `docs/firmware_facts.md`, `docs/hl_commander_facts.md`, `docs/telemetry_schema.md`; overview in `docs/HANDBOOK.md`.

---

## 1. Model organisation

### 1.1 Package structure (create it in Cameo first)

```
SwingTwin                                  (model root)
├─ 00_Context        SwingTwinContext, Operator, LabEnvironment, GroundTruthRig
├─ 01_Requirements   Stakeholder, Twin properties, Decision, Latency, Fidelity, Synchronisation,
│                    Safety, Observability, Data, Reproducibility, Coupled models, Identification,
│                    Estimation, Surrogate, Virtual asset, User, Validation
├─ 02_Structure
│  ├─ OME            ObservableElement and its parts (vehicle, string, bead, Loco anchors)
│  ├─ DCDC           DataCollectionDeviceControl and its parts (sensors, firmware, radio, cflib)
│  ├─ Core           TwinCore and its parts (models, simulator, identification, estimator, ...)
│  ├─ User           UserEntity and its parts (SwingSim ground station, console, dashboard)
│  ├─ Interfaces     interface blocks and item types (log blocks, commands, belief, forecast)
│  └─ ValueTypes     SI value types and units
├─ 03_Behaviour      SM-1 flight phases, SM-2 twin lifecycle, ACT-1 twin loop, SD-1 one delivery
├─ 04_Parametrics    constraint blocks CB-01..CB-19 and PAR-1
└─ 05_Verification   one «testCase» per automated test (Sec. 2), plus HW test cases
```

### 1.2 Diagrams

| ID | SysML kind | Owner (context) | Preview source |
|---|---|---|---|
| REQ-D | Requirement diagram | 01_Requirements | `docs/sysml/diagrams/01_requirements.puml` |
| BDD-1 | Block definition diagram | 02_Structure | `docs/sysml/diagrams/02_bdd_structure.puml` |
| IBD-1 | Internal block diagram | SwingTwinSystem | `docs/sysml/diagrams/03_ibd_swingtwin.puml` |
| SM-1 | State machine diagram | Supervisor / Crazyflie21Brushless | `docs/sysml/diagrams/04_stm_flight_phases.puml` |
| SM-2 | State machine diagram | TwinCore | `docs/sysml/diagrams/05_stm_twin_lifecycle.puml` |
| ACT-1 | Activity diagram | TwinCore | `docs/sysml/diagrams/06_act_twin_loop.puml` |
| SD-1 | Sequence diagram | SwingTwinContext | `docs/sysml/diagrams/07_sd_delivery.puml` |
| PAR-1 | Parametric diagram | SwingTwinSystem | `docs/sysml/diagrams/08_par_constraints.puml` |

The PlantUML files are previews only: PlantUML has no native SysML IBD or parametric diagram, so IBD-1 is drawn as a component diagram with ports and PAR-1 as a class diagram of constraint blocks. In Cameo use the real SysML diagram kinds.

<!-- BEGIN GENERATED: requirements (docs/sysml/build_requirements.py) -->

## 2. Requirements

Diagram: `docs/sysml/diagrams/01_requirements.puml` (containment by group and «deriveReqt»). Cameo import: `docs/sysml/requirements.csv` (one row per requirement, same IDs and text as below). The text is ASCII on purpose, so the CSV imports without encoding problems. This section and the diagram are generated from the CSV by `docs/sysml/build_requirements.py`: edit the CSV, then run the script.

### 2.1 How to read a requirement

- **ID**: `STK-nn` for stakeholder needs, `REQ-<group>-nn` for system requirements. IDs are stable: never renumber, only add or mark obsolete.
- **Verification method**: Test, Analysis, Inspection or Demonstration (SysML «verify» source: a test case, an analysis or a demonstration).
- **Satisfied by**: the block(s) of Sec. 3 that carry a «satisfy» relationship to the requirement.
- **Verified by**: the evidence, one entry per «verify» source:
  - `tests/<file>.py::<test>`: an automated test that exists today (checked by `tests/test_sysml_docs.py`);
  - `HW:` verification on the real drone (lab phases P0-P7 of the proposal);
  - `DEV(<agent>):` a test being written now by a Step 6 agent (decision, surrogate or live twin), with its test file where it exists;
  - `ANALYSIS:` / `INSPECTION:` non-test evidence; `PLANNED:` not started;
  - `via REQ-...`: a stakeholder need is verified through its derived requirements.
- **Status**: `verified (automated)` = every simulation-checkable part has a passing automated test (hardware confirmation may still be listed); `partly verified (automated)` = some tests exist, the rest is in development or on hardware; `in development`; `hardware only`; `analysis`; `not started`; `via derived` for stakeholder needs.

### 2.2 Coverage

**Coverage** (computed from `requirements.csv`): 6 stakeholder and 62 system requirements. Of the 62 system requirements, 55 cite at least one existing automated test (43 fully verified by automated tests, 12 partly); 0 are in development by the Step 6 agents; 4 can only be verified on hardware; 1 is verified by analysis; 2 are not started. 25 system requirements still need verification on the real drone.

Everything verified so far is verified **in simulation**. No real-drone data has been used yet (Handbook Sec. 9).

### 2.3 Stakeholder requirements

#### STK-01 - Per-delivery decision

- *Text:* For each delivery the operator, or the autopilot acting for the operator, shall get from the twin: (a) GO or NO-GO for this vehicle with this payload, (b) the fastest route timing whose peak swing stays below the swing limit with 95 % confidence, and (c) in flight, continue, slow down or hold.
- *Rationale:* Module 01a: a twin exists to change a named decision with a named owner. Today one fixed, conservative speed limit is used for every load (proposal Sec. 2.2).
- *Verification method:* Demonstration
- *Satisfied by:* DecisionLayer, Operator
- *Verified by:*
  - via REQ-DEC-01
  - via REQ-DEC-02
  - via REQ-DEC-03
  - HW: final live demonstration (S20)
- *Status:* via derived

#### STK-02 - Safe operation with a thin thrust margin

- *Text:* The system shall never command a flight that the vehicle cannot fly with margin, and shall keep the vehicle, the payload and people safe in the lab.
- *Rationale:* The default firmware caps total thrust at 0.80 N. With the config vehicle mass (47 g) and a 12 g bead the thrust-to-weight ratio is 1.38, or 1.368 with the 2-sigma mass margin of the GO test (sigma = 0.3 g) (Handbook Sec. 6; docs/decision/trade_study.md). Crashes are the main project risk (proposal, risks table).
- *Verification method:* Demonstration
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - via REQ-SAF-01
  - via REQ-SAF-02
  - via REQ-SAF-03
  - via REQ-SAF-04
  - via REQ-SAF-05
  - via REQ-SAF-06
  - via REQ-SAF-07
  - via REQ-SAF-08
  - via REQ-SAF-09
  - via REQ-SAF-10
- *Status:* via derived

#### STK-03 - Trustworthy predictions

- *Text:* Every prediction the twin uses for a decision shall carry a quantified uncertainty whose calibration has been checked on data the twin never saw.
- *Rationale:* Module 01b (the twin gap): a twin that reports a prediction without an uncertainty is dangerous in a safety-relevant decision.
- *Verification method:* Analysis
- *Satisfied by:* Identification, Surrogate, LiveSwingEstimator
- *Verified by:*
  - via REQ-IDN-03
  - via REQ-FID-04
  - via REQ-EST-02
- *Status:* via derived

#### STK-04 - A digital twin, not a shadow

- *Text:* The system shall have the four properties of the course definition: individualised, synchronised, predictive and actionable.
- *Rationale:* Module 01a working definition: drop any one and the result is a model, a shadow or a dashboard. The automatic return arrow is what makes it a twin (Kritzinger et al., 2018).
- *Verification method:* Demonstration
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - via REQ-TWN-01
  - via REQ-TWN-02
  - via REQ-TWN-03
  - via REQ-TWN-04
- *Status:* via derived

#### STK-05 - Reproducible by someone else

- *Text:* Someone outside the team shall be able to install, test and run the twin end to end from the repository (milestone M5).
- *Rationale:* Module 00: code and models must run; a result that cannot be reproduced from the repository is incomplete.
- *Verification method:* Demonstration
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - via REQ-REP-01
  - via REQ-REP-02
  - via REQ-REP-03
  - via REQ-REP-04
  - via REQ-REP-05
- *Status:* via derived

#### STK-06 - Course capstone content

- *Text:* The system shall contain the AE 541 capstone elements: a SysML model; data ingestion into a time-series store; two coupled discipline models with an explicit interface, calibrated and validated with an uncertainty statement; a surrogate fast enough for online use with its speed-accuracy trade-off; a state estimator keeping the model synchronised; a reproducible repository; and a trade study that the twin's output changes.
- *Rationale:* Module 00, 'What the finished twin has to contain' (M1-M5 and Final).
- *Verification method:* Inspection
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - via REQ-INT-01
  - via REQ-INT-04
  - via REQ-DAT-04
  - via REQ-SUR-01
  - via REQ-EST-01
  - via REQ-REP-04
  - via REQ-DEC-06
  - INSPECTION: this SysML model (docs/sysml/)
- *Status:* via derived

### 2.4 Twin properties (course definition)

#### REQ-TWN-01 - Individualised

- *Text:* The twin shall describe one specific Crazyflie 2.1 Brushless, recorded by its radio URI, and the payload it carries now: the thrust-curve scale kappa is calibrated for this vehicle, and m_p, L_eff and the swing damping b are identified from this vehicle's own logged data. The true payload mass and string length are never given to the twin.
- *Rationale:* Module 01a property 1. The closed-loop swing frequency differs from the ruler formula sqrt(g/L) by -6 % to +16 % depending on the controller (proposal Sec. 2.3), so L_eff must be identified, not measured.
- *Verification method:* Test
- *Satisfied by:* Identification, MassIdentifier, SwingIdentifier, FlightStorage
- *Verified by:*
  - `tests/test_identification.py::test_calibration_cancels_a_thrust_curve_error`
  - `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session`
  - `tests/test_simulator.py::test_swing_frequency_is_visible_in_the_logged_accelerometer`
  - HW: identification of the real vehicle (P3)
- *Derived from:* STK-04
- *Status:* verified (automated)

#### REQ-TWN-02 - Synchronised

- *Text:* The twin shall be updated automatically from the asset's data at stated rates: every 100 Hz log row reaches the core, the live estimator assimilates each row as it arrives, and the payload parameters are re-identified at every pick-up (REQ-SYN-01 to REQ-SYN-03).
- *Rationale:* Module 01a property 2: updated automatically at a stated frequency and fidelity.
- *Verification method:* Test
- *Satisfied by:* CflibBridge, SwingSimGroundStation, LiveSwingEstimator
- *Verified by:*
  - `tests/test_swingsim.py::test_telemetry_schema_and_json`
  - `tests/test_swingsim.py::test_websocket_flight_arm_takeoff_goto_land_with_recording`
  - `tests/test_live_swingsim.py::test_live_twin_tracks_and_its_estimates_are_recorded`
  - `tests/test_live_swingsim.py::test_websocket_live_twin_guard_and_pacing_at_1x`
  - `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session`
  - PLANNED: re-identification at every pick-up (identify while hovering) and on an NIS failure - today the payload is identified after landing (REQ-SYN-03)
- *Derived from:* STK-04
- *Status:* partly verified (automated)

#### REQ-TWN-03 - Predictive

- *Text:* The twin shall estimate quantities nobody measures - the swing angle and rate during flight, and the peak swing and delivery time of a candidate route before flight - each with a quantified uncertainty (a standard deviation or a prediction interval).
- *Rationale:* Module 01a property 3. Nothing on the payload is instrumented (proposal Sec. 2.3).
- *Verification method:* Test
- *Satisfied by:* OfflineSwingSmoother, LiveSwingEstimator, Forecaster, Surrogate
- *Verified by:*
  - `tests/test_identification.py::test_length_and_hidden_swing_from_a_noisy_flight`
  - `tests/test_live_estimator.py::test_live_tracking_of_the_hidden_swing_on_a_new_flight`
  - `tests/test_decision_contract.py::test_belief_sampling_and_construction`
  - `tests/test_decision_forecast.py::test_noisy_forecast_common_random_numbers_in_a_process_pool`
  - `tests/test_surrogate.py::test_model_uncertainty_and_noise_term_widen_the_forecast`
  - `tests/test_surrogate_trained.py::test_surrogate_matches_a_fresh_exact_simulation`
- *Derived from:* STK-04
- *Status:* verified (automated)

#### REQ-TWN-04 - Actionable (return arrow)

- *Text:* The twin's output shall feed the decision, and the decision shall return to the vehicle automatically as high-level-commander commands: an uploaded (shaped) trajectory or go_to set-points, a speed-limit parameter, hold, land, or refusal of a NO-GO payload.
- *Rationale:* Module 01a property 4 and Module 01b: the return arrow is the twin; without it the system is a digital shadow.
- *Verification method:* Test; Demonstration
- *Satisfied by:* DecisionLayer, TrajectoryUploader, SwingGuard, CflibBridge
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_stop_cuts_motors_but_hold_hovers_in_place`
  - `tests/test_cflib_facade.py::test_params_round_trip_and_velocity_limit_is_effective`
  - `tests/test_decision_contract.py::test_belief_sampling_and_construction`
  - `tests/test_decision_contract.py::test_poly4d_pieces_reproduce_the_reference`
  - `tests/test_decision_return_arrow.py::test_cflib_script_uploads_and_flies_a_route_on_the_virtual_crazyflie`
  - `tests/test_decision_return_arrow.py::test_uploaded_route_in_crazyflie_sim_matches_the_forecast_model`
  - `tests/test_decision_fly_route.py::test_go_plan_is_uploaded_and_flown`
  - `tests/test_decision_fly_route.py::test_no_go_plan_is_refused`
  - `tests/test_live_swingsim.py::test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing`
  - HW: final demonstration
- *Derived from:* STK-04
- *Status:* verified (automated)

### 2.5 Decision and return arrow

#### REQ-DEC-01 - GO / NO-GO

- *Text:* Before each delivery the twin shall decide GO only if the thrust-margin condition of REQ-SAF-01 holds and at least one admissible route pi exists with Pr(theta_max(pi) <= theta_lim | D_t) >= 0.95 and |a_cmd(pi)| <= a_max (proposal Eq. gonogo); otherwise NO-GO. The reason (thrust margin or swing risk) shall be reported.
- *Rationale:* Proposal Sec. 2.2, decision (a). theta_lim = 15 deg, a_max = 2 m/s^2 and n_min = 1.5 are to be confirmed in P0.
- *Verification method:* Test; Demonstration
- *Satisfied by:* GoNoGoEvaluator, Forecaster
- *Verified by:*
  - `tests/test_decision_decide.py::test_thrust_margin_is_the_proposal_equation`
  - `tests/test_decision_decide.py::test_chance_constraint_uses_the_forecast_distribution`
  - `tests/test_decision_decide.py::test_fastest_admissible_route_is_chosen`
  - `tests/test_decision_decide.py::test_no_admissible_route_is_no_go`
  - `tests/test_decision_decide.py::test_thrust_no_go_is_reported_and_never_flown`
  - `tests/test_decision_decide.py::test_independent_confirmation_removes_a_lucky_candidate`
  - ANALYSIS: experiments/decision_closed_loop.py - closed-loop validation on the virtual drone (6.5 g on 0.30 m, identified payload, route uploaded): 9 of 120 runs exceeded 15 deg (7.5 %, 95 % CI 3.5-13.8 %) against the 5 % forecast (docs/decision/trade_study.md)
  - HW: success criterion 6 - every over-limit payload (e.g. 15 g) refused, every in-limit payload accepted (weighed payload set)
- *Derived from:* STK-01
- *Status:* verified (automated)

#### REQ-DEC-02 - Fastest safe route

- *Text:* Among the admissible routes (move duration T_m x shaper in {none, ZV, ZVD}) the twin shall choose pi* = argmin E[t_del(pi)] subject to the constraints of REQ-DEC-01 (proposal Eq. timing), where t_del is the time after which the payload stays within 10 cm of the goal and 2 deg of vertical.
- *Rationale:* Proposal Sec. 2.2, decision (b). The twin's value is the gap between the fixed speed limit and pi* at equal safety.
- *Verification method:* Test
- *Satisfied by:* RouteOptimizer, ScoringMetrics
- *Verified by:*
  - `tests/test_decision_contract.py::test_peak_swing_and_delivery_time`
  - `tests/test_decision_simulate.py::test_route_is_flown_safely_and_scored`
  - `tests/test_decision_decide.py::test_fastest_admissible_route_is_chosen`
  - `tests/test_decision_decide.py::test_chance_constraint_uses_the_forecast_distribution`
  - `tests/test_decision_decide.py::test_screened_search_finds_the_same_route_with_fewer_forecasts`
- *Derived from:* STK-01
- *Status:* verified (automated)

#### REQ-DEC-03 - In-flight swing guard

- *Text:* During a move, the twin shall act when the live swing estimate exceeds the limit with its uncertainty (|theta_hat| + 2 sigma > theta_lim, default 15 deg) or the estimator consistency test fails: by default it re-plans the move to the same target with a longer duration (slow-down); a hold (a go_to to the current position estimate, REQ-SAF-04) is an option. It shall not act on the ground, during take-off or landing, in hover, or in the 5 s after a move, and it shall refuse or disable a limit that is not above the measured ambient hover swing. Actions are rate-limited (at most 2 per move, one per 3 s) and logged.
- *Rationale:* Proposal Sec. 2.2, decision (c). Changed on 2026-10-19 from 'hold whenever over the limit while flying': a 5 deg limit, below the ambient hover swing, froze the drone (13 holds in 42 s); in a 20-seed study a hold raised the peak swing of a 1 m / 1.5 s move by 16 deg (median) and stopped the drone short of its target, while a slow-down lowered it by 2.4 deg with no cost in arrival time.
- *Verification method:* Test; Demonstration
- *Satisfied by:* SwingGuard, LiveSwingEstimator
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_stop_cuts_motors_but_hold_hovers_in_place`
  - `tests/test_live_swingsim.py::test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing`
  - `tests/test_live_swingsim.py::test_websocket_live_twin_guard_and_pacing_at_1x`
  - ANALYSIS: experiments/guard_policy_study.py (data/sim/guard_policy_study/summary.json) - no guard vs hold vs slow-down, 20 seeds x 2 move times, paired
  - PLANNED: act on an NIS consistency failure (the flag is computed, but it does not trigger the guard in swingsim/live.py::SwingGuard)
- *Derived from:* STK-01
- *Status:* partly verified (automated)

#### REQ-DEC-04 - Input shaping from the identified mode

- *Text:* The decision layer shall shape a route with a ZV or ZVD shaper designed from the identified swing mode (omega_n, zeta). The shaped reference shall start and end at rest, leave zero residual vibration at the design mode, and follow V_ZV(r) = |cos(pi r / 2)| off design.
- *Rationale:* Proposal Eqs. zv and residual. A shaper works only if its design frequency is right, which is why L_eff is identified (REQ-FID-01).
- *Verification method:* Test
- *Satisfied by:* InputShaper
- *Verified by:*
  - `tests/test_decision_contract.py::test_shaper_cancels_residual_vibration_of_its_design_mode`
  - `tests/test_decision_contract.py::test_zv_residual_follows_the_textbook_robustness_curve`
  - `tests/test_decision_contract.py::test_shaped_route_starts_and_ends_at_rest`
  - `tests/test_decision_simulate.py::test_shaping_with_the_right_frequency_reduces_swing`
- *Derived from:* STK-01
- *Status:* verified (automated)

#### REQ-DEC-05 - Uploadable route

- *Text:* Every route the twin chooses shall be expressible as a high-level-commander uploaded trajectory: piecewise 7th-degree Poly4D pieces, at most 31 pieces (4096 B trajectory memory, 132 B per piece), continuous up to acceleration and reproducing the planned reference.
- *Rationale:* Proposal asset table (trajectory memory): the return arrow must fit what the firmware can store.
- *Verification method:* Test
- *Satisfied by:* TrajectoryUploader, InputShaper
- *Verified by:*
  - `tests/test_decision_contract.py::test_poly4d_pieces_reproduce_the_reference`
  - `tests/test_decision_contract.py::test_pieces_are_continuous_up_to_acceleration`
  - `tests/test_decision_return_arrow.py::test_31_pieces_fit_and_32_fail_at_the_packet_that_crosses_the_end`
  - `tests/test_decision_return_arrow.py::test_cflib_trajectory_memory_api`
  - `tests/test_decision_return_arrow.py::test_uploaded_route_setpoint_equals_the_route_reference`
  - `tests/test_decision_return_arrow.py::test_cflib_script_uploads_and_flies_a_route_on_the_virtual_crazyflie`
  - HW: upload to the real drone
- *Derived from:* REQ-TWN-04
- *Status:* verified (automated)

#### REQ-DEC-06 - Decision value (trade study)

- *Text:* The twin-chosen route shall cut the residual swing at the drop point by >= 50 % at equal or shorter delivery time than the naive route, or deliver >= 15 % sooner at the same 15 deg limit. This shall be shown in the final trade study (10-12 g; strings 20, 30, 40 cm; fixed speed limit, naive, ZV/ZVD) and in paired hardware flights.
- *Rationale:* Proposal success criterion 4 and the course Final deliverable (a trade study the twin's output demonstrably changes). Preliminary simulation: ZV and ZVD delivered 22 % and 24 % sooner at equal safety.
- *Verification method:* Test; Analysis
- *Satisfied by:* DecisionLayer
- *Verified by:*
  - `tests/test_decision_simulate.py::test_shaping_with_the_right_frequency_reduces_swing`
  - `tests/test_decision_trade_tables.py::test_case_verdict_separates_thrust_from_no_admissible_route`
  - ANALYSIS: docs/decision/trade_study.md (simulation only) - the criterion is met in 2 of 6 GO cases at the assumed noise (6.5 g on 0.4 m: ZVD 84 % less residual swing and 0.8 % sooner, 0.5 m move: ZVD 15.8 % sooner) and in 2 of 3 cases at half the position noise. 12 g is NO-GO on thrust, so the GO cases use 4 g and 6.5 g payloads
  - HW: paired flights with camera ground truth (P7)
- *Derived from:* STK-01, STK-06
- *Status:* partly verified (automated)

#### REQ-DEC-07 - Decision and command log

- *Text:* Every GO/NO-GO decision, chosen route and in-flight action shall be logged with its Crazyflie time stamp, its result, its source (user, autopilot or twin) and its reason, and shown to the operator.
- *Rationale:* Proposal interface table (GO/NO-GO to the operator log). Module 01b: a human action is still an interface and needs a row.
- *Verification method:* Test
- *Satisfied by:* FlightStorage, SwingSimGroundStation, DecisionLayer
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_recorded_logs_have_the_real_format`
  - `tests/test_swingsim.py::test_firmware_rejections_reach_the_operator`
  - `tests/test_live_swingsim.py::test_commands_carry_their_source`
  - `tests/test_live_swingsim.py::test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing`
  - `tests/test_decision_decide.py::test_thrust_no_go_is_reported_and_never_flown`
  - `tests/test_decision_decide.py::test_flight_plan_is_the_route_as_poly4d_pieces`
  - PLANNED: GO/NO-GO decisions and chosen routes logged and shown in SwingSim (the decision layer is not yet integrated in the app)
- *Derived from:* STK-01
- *Status:* partly verified (automated)

### 2.6 Latency budget

#### REQ-LAT-01 - In-flight latency <= 100 ms

- *Text:* The in-flight guard decision shall take <= 100 ms end to end (95th percentile), from the time stamp of the log sample to the command leaving the ground station.
- *Rationale:* <= 1/10 of the swing period (T = 2 pi sqrt(L/g) = 1.0 s at L = 0.25 m; 0.87 s for the closed-loop mode of the preliminary simulation), so a hold arrives within a tenth of a swing (proposal budgets table).
- *Verification method:* Test
- *Satisfied by:* LiveSwingEstimator, SwingGuard, CflibBridge
- *Verified by:*
  - `tests/test_live_swingsim.py::test_websocket_live_twin_guard_and_pacing_at_1x`
  - `tests/test_live_swingsim.py::test_live_twin_compute_cost_is_small_against_real_time`
  - ANALYSIS: docs/live/live_twin.md - log sample to guard command applied p95 15.1 ms (40 holds of the first design, and a slow-down takes the same path), radio not modelled (projected 25-45 ms on the real drone, UNVERIFIED)
  - HW: success criterion 5 - time stamps from log to command (radio latency is not modelled)
- *Derived from:* STK-01, STK-02
- *Status:* partly verified (automated)

#### REQ-LAT-02 - Pre-flight decision <= 1-2 s

- *Text:* The pre-flight route decision (forecast of every candidate route under the current belief, and GO/NO-GO) shall complete in <= 2 s, target 1 s, on the ground-station PC.
- *Rationale:* The operator waits at pick-up. One coupled-ODE flight took 1.4 s in the Python prototype, so a 1000-sample Monte Carlo (about 24 min) is impossible and a surrogate is required (proposal budgets table).
- *Verification method:* Test
- *Satisfied by:* Surrogate, DecisionLayer
- *Verified by:*
  - `tests/test_surrogate_trained.py::test_deployed_forecaster_is_a_forecaster_and_fast_enough`
  - `tests/test_decision_decide.py::test_fast_forecaster_is_rechecked_by_the_exact_one`
  - ANALYSIS: docs/surrogate/surrogate_report.md and docs/decision/trade_study.md - the surrogate alone decides in 0.33 s, but with the exact re-check of the candidates it would choose (needed because the surrogate is optimistic near the swing limit) the decision took 816 s
- *Derived from:* STK-01
- *Status:* partly verified (automated)

### 2.7 Fidelity budget

#### REQ-FID-01 - Effective length within +/-10 %

- *Text:* The identified effective cable length L_eff shall be within +/-10 % of the true value, and its 95 % interval shall contain the true value.
- *Rationale:* +/-10 % in L is a 4.7-5.4 % frequency error; it leaves at most about 8 % residual swing with ZV and < 1 % with ZVD (proposal Eq. residual).
- *Verification method:* Test
- *Satisfied by:* SwingIdentifier
- *Verified by:*
  - `tests/test_identification.py::test_length_and_hidden_swing_from_a_noisy_flight`
  - `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session`
  - `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage`
  - HW: success criterion 1 - within +/-10 % of ruler and bench swing on >= 8 of 10 payload configurations
- *Derived from:* STK-03, REQ-TWN-01
- *Status:* verified (automated)

#### REQ-FID-02 - Payload mass within +/-10 % (about +/-1 g)

- *Text:* The identified payload mass m_p shall be within +/-10 % (about +/-1 g for a 10-12 g payload) of the weighed value, with an honest 1-sigma uncertainty.
- *Rationale:* m_p sets the mass ratio mu (swing frequency) and the thrust margin of the GO/NO-GO test (proposal budgets table).
- *Verification method:* Test
- *Satisfied by:* MassIdentifier
- *Verified by:*
  - `tests/test_identification.py::test_payload_mass_within_one_gram`
  - `tests/test_identification.py::test_calibration_cancels_a_thrust_curve_error`
  - `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage`
  - HW: success criterion 1 - against a 0.01 g scale on >= 8 of 10 configurations
- *Derived from:* STK-03, REQ-TWN-01
- *Status:* verified (automated)

#### REQ-FID-03 - Swing angle RMS error <= 3 deg

- *Text:* The twin's swing-angle estimate shall have an RMS error <= 3 deg on held-out flights, for both the offline smoother and the live filter.
- *Rationale:* One fifth of the 15 deg limit, so a hold triggers with margin (proposal budgets table).
- *Verification method:* Test
- *Satisfied by:* OfflineSwingSmoother, LiveSwingEstimator
- *Verified by:*
  - `tests/test_identification.py::test_length_and_hidden_swing_from_a_noisy_flight`
  - `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage`
  - `tests/test_live_estimator.py::test_live_tracking_of_the_hidden_swing_on_a_new_flight`
  - HW: success criterion 2 - 240 fps camera, time-synchronised
- *Derived from:* STK-03
- *Status:* verified (automated)

#### REQ-FID-04 - Calibrated prediction intervals

- *Text:* The 90 % prediction interval of the peak swing shall contain the true peak swing in >= 17 of 20 held-out runs (pass threshold; 18/20 nominal), and the mean interval width shall be reported.
- *Rationale:* A GO at 95 % confidence needs calibrated intervals, not point predictions. With 20 runs even a perfect 90 % interval reaches >= 17/20 only with probability 0.87 (proposal Sec. 6).
- *Verification method:* Test
- *Satisfied by:* Forecaster, Surrogate
- *Verified by:*
  - `tests/test_surrogate.py::test_end_to_end_gp_forecaster_recovers_quantiles_of_a_known_response`
  - `tests/test_surrogate.py::test_quantile_noise_recovers_known_conditional_quantiles`
  - `tests/test_surrogate_trained.py::test_surrogate_matches_a_fresh_exact_simulation`
  - ANALYSIS: docs/surrogate/surrogate_report.md - the chosen noise term's 90 % interval covers 0.94 of 168 held-out runs, and P(peak > 15 deg) has a mean error of 0.011 against 520 exact runs (13 scenarios) but is under-predicted near the limit
  - PLANNED: the 20-run held-out coverage check of the 90 % peak-swing interval (not run in this form)
  - HW: success criterion 3 - 20 held-out runs
- *Derived from:* STK-03
- *Status:* partly verified (automated)

### 2.8 Synchronisation budget

#### REQ-SYN-01 - 100 Hz telemetry without hidden gaps

- *Text:* The four log blocks shall be streamed at 100 Hz (10 ms period) on the Crazyflie clock, and every row shall reach the twin in order; gaps stay visible (detected from time-stamp gaps) and are never filled silently.
- *Rationale:* About 85 samples per swing period, Nyquist-safe for the 1.1-1.2 Hz swing mode and its harmonics. An undetected drop looks like real dynamics (proposal interface table).
- *Verification method:* Test
- *Satisfied by:* LogSubsystem, CflibBridge, SwingSimGroundStation
- *Verified by:*
  - `tests/test_simulator.py::test_logs_have_the_real_format_and_merge_cleanly`
  - `tests/test_crazyflie_sim.py::test_recorded_logs_have_the_real_format`
  - `tests/test_swingsim.py::test_telemetry_schema_and_json`
  - `tests/test_log_schema.py::test_merge_aligns_offset_blocks_and_keeps_gaps`
  - `tests/test_identification_gaps.py::test_filter_survives_dropped_packets`
  - `tests/test_identification_gaps.py::test_identification_with_two_percent_packet_loss_matches_the_clean_result`
  - HW: radio drop rate with 4 blocks at 100 Hz
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

#### REQ-SYN-02 - Live estimator at 100 Hz

- *Text:* The live swing estimator shall update at the 100 Hz log rate and predict through gaps with a growing covariance.
- *Rationale:* Synchronisation budget: telemetry and estimator at 100 Hz (proposal budgets table).
- *Verification method:* Test
- *Satisfied by:* LiveSwingEstimator
- *Verified by:*
  - `tests/test_live_estimator.py::test_live_estimator_tracks_a_noise_free_swing`
  - `tests/test_live_estimator.py::test_gaps_are_predicted_through_with_growing_uncertainty`
  - `tests/test_live_estimator.py::test_late_out_of_order_long_gaps_and_reboots`
  - `tests/test_live_swingsim.py::test_live_twin_tracks_and_its_estimates_are_recorded`
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

#### REQ-SYN-03 - Re-identification at every pick-up

- *Text:* The payload parameters shall be re-identified at every pick-up (each payload is a new individual) and whenever the estimator consistency (NIS) test fails.
- *Rationale:* Proposal budgets table: an inconsistent filter means the model no longer describes the asset.
- *Verification method:* Test
- *Satisfied by:* Identification, WindowDetector, LiveSwingEstimator
- *Verified by:*
  - `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session`
  - `tests/test_twin_hookup.py::test_hover_window_follows_the_settling_rule_and_avoids_moves`
  - `tests/test_live_estimator.py::test_gate_follows_the_height_and_new_parameters_wait_for_the_next_flight`
  - `tests/test_identify_flight_script.py::test_identification_json_carries_live_params`
  - PLANNED: identification at pick-up while hovering, and NIS-triggered re-identification (today the payload is identified after landing)
- *Derived from:* REQ-TWN-02
- *Status:* partly verified (automated)

### 2.9 Safety

#### REQ-SAF-01 - Thrust margin

- *Text:* GO shall require (m_q + m_p + 2 sigma_mp) g / F_max <= 1 / n_min, with the estimated masses, F_max = 4 x 0.20 N = 0.80 N (the default firmware cap, never raised) and n_min = 1.5 (to be confirmed in P0).
- *Rationale:* 0.80 N is 81.6 g-force. With the config vehicle mass of 47 g, a 12 g bead gives n = 1.368 with sigma_mp = 0.3 g (1.38 without the 2-sigma term) < 1.5, so either the real vehicle is lighter or the payload must be at most 6.77 g (decision layer, sigma_mp = 0.3 g; docs/decision/trade_study.md, Handbook Sec. 6).
- *Verification method:* Test; Analysis
- *Satisfied by:* GoNoGoEvaluator, PowerDistribution
- *Verified by:*
  - `tests/test_firmware_controller.py::test_cap_reduces_all_motors_equally_on_a_low_battery`
  - `tests/test_decision_decide.py::test_thrust_margin_is_the_proposal_equation`
  - `tests/test_decision_decide.py::test_thrust_no_go_is_reported_and_never_flown`
  - `tests/test_decision_fly_route.py::test_no_go_plan_is_refused`
  - HW: weigh the vehicle in P0, then success criterion 6
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-02 - Commanded acceleration <= 2 m/s^2

- *Text:* Every commanded manoeuvre (identification nudges and delivery routes) shall have a peak commanded acceleration |a_cmd| <= 2 m/s^2.
- *Rationale:* The thrust margin is thin; the limit keeps tilt and thrust saturation away (proposal Sec. 2.1).
- *Verification method:* Test
- *Satisfied by:* ManoeuvreDesigner, RouteOptimizer
- *Verified by:*
  - `tests/test_protocol.py::test_validation_enforces_settling_and_acceleration_limits`
  - `tests/test_virtual_lab.py::test_choose_design_respects_every_limit`
  - `tests/test_virtual_lab.py::test_virtual_identification_flight_is_safe_and_informative`
  - `tests/test_decision_decide.py::test_fastest_admissible_route_is_chosen`
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-03 - Swing <= 15 deg for planned manoeuvres

- *Text:* Planned manoeuvres shall keep the peak swing <= 15 deg at the 95 % level under sensor noise, with a taut cable (minimum tension >= 0.3 m_p g) and no motor saturation.
- *Rationale:* 15 deg is the swing limit theta_lim. A slack cable invalidates the model (REQ-INT-02). A design on the noise-free swing chose an unsafe nudge (Handbook Sec. 6).
- *Verification method:* Test
- *Satisfied by:* ManoeuvreDesigner
- *Verified by:*
  - `tests/test_virtual_lab.py::test_robust_selection_uses_the_noise_quantile_not_the_nominal_swing`
  - `tests/test_virtual_lab.py::test_choose_design_respects_every_limit`
  - `tests/test_virtual_lab.py::test_virtual_identification_flight_is_safe_and_informative`
  - `tests/test_decision_decide.py::test_chance_constraint_uses_the_forecast_distribution`
  - `tests/test_decision_forecast.py::test_noise_free_forecast_is_simulate_outcome`
  - PLANNED: cable tension and thrust saturation as admissibility conditions for delivery routes in twin_core/decision/decide.py::decide (today they are forecast and reported, not enforced)
- *Derived from:* STK-02
- *Status:* partly verified (automated)

#### REQ-SAF-04 - Hold is a go_to, never stop()

- *Text:* A hold shall be a go_to to the current position estimate and yaw, planned from the current setpoint so that a moving drone brakes smoothly. stop() shall never be used as a hold: it sets the planner idle, the motors drop to idle thrust and the drone falls.
- *Rationale:* Firmware 2026.08 high-level commander (hl_commander_facts S2, 'Why hold must be a go_to').
- *Verification method:* Test
- *Satisfied by:* SwingSimGroundStation, SwingGuard
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_stop_cuts_motors_but_hold_hovers_in_place`
  - `tests/test_hl_commander.py::test_stop_cuts_the_motors_and_go_to_from_idle_starts_at_the_estimate`
  - HW: hold on the real drone (P0)
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-05 - Slow landing

- *Text:* A landing shall last at least max(3 s, 4 s per metre of height), so that the drone is less than 2 cm above the floor when the firmware cuts to idle and the landing does not trip the tumble detector.
- *Rationale:* The firmware cuts to idle when the land plan ends; with the bead the PID lags the plan. A 2.5 s landing from 1 m ended CRASHED in simulation (WORKLOG Step 5B).
- *Verification method:* Test
- *Satisfied by:* SwingSimGroundStation
- *Verified by:*
  - `tests/test_swingsim.py::test_default_landing_is_slow_enough_not_to_drop_the_drone`
  - `tests/test_crazyflie_sim.py::test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms`
  - HW: check on the real drone (the impact ringing of the contact model is UNVERIFIED)
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-06 - Emergency stop

- *Text:* An emergency stop shall be available to the operator at all times (ground-station button and Esc key). It cuts the motors and latches the supervisor in LOCKED until a reboot.
- *Rationale:* Proposal risks table: emergency stop at hand.
- *Verification method:* Test
- *Satisfied by:* Supervisor, SwingSimGroundStation
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_emergency_stop_drops_the_drone_and_locks`
  - `tests/test_supervisor.py::test_emergency_stop_locks_until_reboot`
  - `tests/test_cflib_facade.py::test_supervisor_status_bits_follow_the_flight`
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-07 - Payload changed only on the ground

- *Text:* The payload may be changed only while the vehicle is on the ground and disarmed.
- *Rationale:* A payload change silently invalidates the identification (Module 01b interface table: configuration ID).
- *Verification method:* Test
- *Satisfied by:* SwingSimGroundStation
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_payload_changes_only_on_the_ground_disarmed`
  - `tests/test_swingsim.py::test_payload_only_on_the_ground_disarmed`
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-08 - Flight-volume limit

- *Text:* Every go_to target shall lie inside the flight volume (default 4 m x 4 m centred on the origin, height 0.05-2.5 m); a target outside is refused with a reason.
- *Rationale:* Keeps the vehicle inside the net and the Loco anchor volume.
- *Verification method:* Test
- *Satisfied by:* SwingSimGroundStation
- *Verified by:*
  - `tests/test_swingsim.py::test_go_to_is_kept_inside_the_flight_volume`
  - HW: set the volume to the measured net and anchor positions
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-09 - Arming before flight

- *Text:* No take-off shall be accepted before arming. Arming is accepted only in the supervisor state 'pre-flight checks passed' and completes only when all four rotor speeds are in [1000, 3500] rpm for 200 ms.
- *Rationale:* The cf21bl build sets CONFIG_MOTORS_REQUIRE_ARMING=y (firmware_facts Q1.2; hl_commander_facts S4).
- *Verification method:* Test
- *Satisfied by:* Supervisor
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_commands_need_arming_and_arming_spins_motors_to_idle`
  - `tests/test_supervisor.py::test_boots_into_preflight_checks_passed_and_arms_only_from_there`
  - `tests/test_supervisor.py::test_rpm_check_passes_after_200_ms_in_range`
  - HW: measure the real idle rpm in P0 (UNVERIFIED)
- *Derived from:* STK-02
- *Status:* verified (automated)

#### REQ-SAF-10 - Lab safety measures

- *Text:* Flights shall use a net or cage and low altitude; the payload is lifted from a stand at cable length so that the string is taut before the bead leaves the ground; the string (20-40 cm) hangs from a bottom-centre hook.
- *Rationale:* Proposal risks table: string tangling in the rotors, take-off jerk on the cable, crashes.
- *Verification method:* Inspection
- *Satisfied by:* LabEnvironment, Hook, CableString
- *Verified by:*
  - HW: P0 set-up checklist, inspected before each session
- *Derived from:* STK-02
- *Status:* hardware only

### 2.10 Observability

#### REQ-OBS-01 - Mass observable from rotor speed

- *Text:* The payload mass shall be identified from the logged rotor speeds (motor.m1_rpm to m4_rpm, bidirectional DShot, firmware >= 2026.08); all four channels shall report valid values.
- *Rationale:* In hover sum_i F(omega_i) balances (m_q + m_p) g; 12 g raises the hover rpm by about 13 % (14 % in the proposal for a 40 g vehicle). Rotor speed is measured directly, so the estimate does not depend on the battery voltage (proposal Sec. 3).
- *Verification method:* Test
- *Satisfied by:* MassIdentifier, ESC_DShot
- *Verified by:*
  - `tests/test_simulator.py::test_logged_rpm_encodes_the_total_weight`
  - `tests/test_simulator.py::test_payload_raises_hover_rpm_as_predicted`
  - `tests/test_simulator.py::test_hover_rpm_independent_of_battery_and_thrust_model_error`
  - HW: P0 - flash firmware >= 2026.08 and check all four rpm channels
- *Derived from:* STK-04
- *Status:* verified (automated)

#### REQ-OBS-02 - Swing observable from inertial data

- *Text:* The swing frequency, L_eff and the swing angle shall be identified from the logged specific force (acc.x, acc.y) and attitude quaternion through the coupled model.
- *Rationale:* A 12 g load at 10 deg pulls the 47 g vehicle sideways with about 0.43 m/s^2, far above the accelerometer noise floor (proposal Sec. 3).
- *Verification method:* Test
- *Satisfied by:* SwingIdentifier, IMU_BMI088
- *Verified by:*
  - `tests/test_simulator.py::test_swing_frequency_is_visible_in_the_logged_accelerometer`
  - `tests/test_pendulum.py::test_linear_model_driven_by_measured_tilt_reproduces_the_closed_loop_swing`
- *Derived from:* STK-04
- *Status:* verified (automated)

#### REQ-OBS-03 - Loco position for navigation only

- *Text:* Loco UWB position (+/-10 cm class) shall be used for navigation only, never as a swing measurement.
- *Rationale:* A 10 deg swing moves the vehicle by about 1 cm, below the +/-10 cm Loco noise (proposal observability table: swing from position = no).
- *Verification method:* Analysis; Inspection
- *Satisfied by:* SwingIdentifier, LocoDeck
- *Verified by:*
  - ANALYSIS: proposal Sec. 3 observability table
  - INSPECTION: the swing measurement in twin_core/identification/swing.py::prepare_swing_data is the specific force only
- *Derived from:* STK-04
- *Status:* analysis

#### REQ-OBS-04 - Invalid samples dropped

- *Text:* An invalid rotor-speed sample (65535) shall become NaN and be dropped, never averaged.
- *Rationale:* Firmware: UINT16_MAX means invalid or no value (firmware_facts Q6).
- *Verification method:* Test
- *Satisfied by:* MassIdentifier, MotBlock
- *Verified by:*
  - `tests/test_log_schema.py::test_invalid_rpm_becomes_nan_not_a_number`
  - `tests/test_identification.py::test_invalid_rpm_samples_are_ignored`
- *Derived from:* REQ-OBS-01
- *Status:* verified (automated)

#### REQ-OBS-05 - Attitude from the quaternion

- *Text:* Attitude shall be taken from the logged quaternion (stateEstimate.qx to qw, body to world, scalar last); the legacy Euler angle stateEstimate.pitch, whose sign is inverted, shall not be used.
- *Rationale:* Proposal interface table; firmware stabilizer_types.h L178 (firmware_facts Sec. 0).
- *Verification method:* Test; Inspection
- *Satisfied by:* AttBlock, SwingIdentifier
- *Verified by:*
  - `tests/test_rotation.py::test_positive_pitch_tilts_thrust_toward_plus_x`
  - `tests/test_firmware_controller.py::test_position_error_plus_x_tilts_nose_down`
  - INSPECTION: the att block in twin_core/sensors/log_schema.py carries only the quaternion
- *Derived from:* REQ-OBS-02
- *Status:* verified (automated)

#### REQ-OBS-06 - Ground truth withheld from the twin

- *Text:* Ground truth (camera at 120-240 fps, 0.01 g scale, ruler; the simulator's truth table) shall be stored separately and never read by identification or estimation; it is used only for validation.
- *Rationale:* Validation means something only if the twin never saw the answer (proposal Sec. 3, ground truth).
- *Verification method:* Test; Inspection
- *Satisfied by:* GroundTruthRig, FlightStorage
- *Verified by:*
  - `tests/test_virtual_lab.py::test_real_flights_have_no_truth`
  - INSPECTION: identification reads only the four log blocks (twin_core/io_flight.py docstring)
  - HW: camera rig and LED synchronisation event (P3)
- *Derived from:* STK-03
- *Status:* partly verified (automated)

### 2.11 Data and telemetry

#### REQ-DAT-01 - Log blocks

- *Text:* Telemetry shall use four log blocks - imu (acc.x/y/z, gyro.x/y/z), mot (motor.m1_rpm to m4_rpm, pm.vbat), att (stateEstimate.qx to qw) and kin (stateEstimate.x/y/z, vx/vy/vz) - with firmware names and raw units, each <= 26 bytes, at most 16 blocks, at <= 100 Hz. Raw units are converted to SI only at the I/O boundary.
- *Rationale:* Firmware and cflib log-block limits (proposal asset table); one conversion point prevents unit bugs (Module 01b).
- *Verification method:* Test
- *Satisfied by:* LogSubsystem, ImuBlock, MotBlock, AttBlock, KinBlock
- *Verified by:*
  - `tests/test_log_schema.py::test_every_block_fits_the_firmware_limit`
  - `tests/test_log_schema.py::test_block_and_variable_counts_within_firmware_limits`
  - `tests/test_log_schema.py::test_unit_conversions`
  - `tests/test_cflib_facade.py::test_script_blocks_are_the_twin_log_schema`
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

#### REQ-DAT-02 - Crazyflie clock

- *Text:* Every sample shall carry the Crazyflie clock (ms since boot, 24-bit in the radio packet, unwrapped on the ground); blocks are aligned on it, never on PC arrival time.
- *Rationale:* Module 01b: most defects are a unit, a sign convention or a clock.
- *Verification method:* Test
- *Satisfied by:* CflibBridge, FlightStorage
- *Verified by:*
  - `tests/test_log_schema.py::test_unwrap_time_removes_rollover`
  - `tests/test_log_schema.py::test_merge_aligns_offset_blocks_and_keeps_gaps`
  - `tests/test_cflib_facade.py::test_log_callbacks_carry_the_crazyflie_clock_and_radio_types`
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

#### REQ-DAT-03 - Flight storage

- *Text:* Each flight shall be stored as one folder: one Parquet table per log block, meta.json (source, the radio URI of a real flight, configuration, commands, analysis windows) and, in simulation only, truth.parquet. Real and simulated flights are read by the same code.
- *Rationale:* One data path for simulated and real flights; the record is the twin's provenance.
- *Verification method:* Test
- *Satisfied by:* FlightStorage, FlightScript
- *Verified by:*
  - `tests/test_virtual_lab.py::test_flight_round_trip`
  - `tests/test_virtual_lab.py::test_save_rejects_blocks_without_the_raw_columns`
  - `tests/test_cflib_facade.py::test_example_flight_script_flies_and_stores_a_twin_flight`
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

#### REQ-DAT-04 - Time-series store and dashboard (M2)

- *Text:* Telemetry shall land in a time-series database (planned: MQTT broker into InfluxDB) with a monitoring dashboard (planned: Grafana).
- *Rationale:* Course M2. Today flights are stored as Parquet folders and streamed over the SwingSim WebSocket; there is no database or dashboard, and Docker is not installed (Handbook Sec. 10).
- *Verification method:* Test; Demonstration
- *Satisfied by:* TimeSeriesStore, Dashboard
- *Verified by:*
  - PLANNED: M2 pipeline test (not started)
- *Derived from:* STK-06
- *Status:* not started

### 2.12 Reproducibility (M5)

#### REQ-REP-01 - Pinned environment

- *Text:* The twin shall run on Python 3.12 with the exact package versions of requirements/core.lock.txt; a drift between the direct requirements and the lock fails the tests.
- *Rationale:* Module 00: code must run; results must be reproducible from the repository.
- *Verification method:* Test
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - `tests/test_environment.py::test_python_is_3_12`
  - `tests/test_environment.py::test_installed_versions_match_lock_file`
  - `tests/test_environment.py::test_twin_core_is_imported_from_this_repo`
- *Derived from:* STK-05
- *Status:* verified (automated)

#### REQ-REP-02 - One flight script for simulator and drone

- *Text:* The same flight script shall fly the simulator (sim://) and the real drone (radio://) using only cflib 0.1.34 calls, and store the flight in the twin's format.
- *Rationale:* Every lab flight is rehearsed in simulation first; one code path removes sim-to-real script bugs.
- *Verification method:* Test; Demonstration
- *Satisfied by:* FlightScript, CflibFacade
- *Verified by:*
  - `tests/test_cflib_facade.py::test_example_flight_script_flies_and_stores_a_twin_flight`
  - `tests/test_cflib_facade.py::test_log_config_is_validated_like_cflib`
  - `tests/test_cflib_facade.py::test_sync_logger_advances_the_simulation`
  - HW: first radio flight (P0)
- *Derived from:* STK-05
- *Status:* verified (automated)

#### REQ-REP-03 - Documentation checked against the code

- *Text:* Documents that cite repository files and tests (the developer handbook and this SysML model) shall be checked automatically so they cannot silently go stale.
- *Rationale:* M5 asks for model documentation somebody else can use.
- *Verification method:* Test
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - `tests/test_handbook.py::test_every_referenced_path_exists`
  - `tests/test_sysml_docs.py::test_every_cited_test_exists`
  - `tests/test_sysml_docs.py::test_every_cited_path_exists`
- *Derived from:* STK-05
- *Status:* verified (automated)

#### REQ-REP-04 - Containerised deployment (M5)

- *Text:* The twin shall be deployable as a container, one instance per vehicle and payload, runnable end to end by someone else from the repository.
- *Rationale:* Course M5 and proposal phase P8. Docker is not installed on the development laptop (Handbook Sec. 2).
- *Verification method:* Demonstration
- *Satisfied by:* SwingTwinSystem
- *Verified by:*
  - PLANNED: container smoke test (M5, not started)
- *Derived from:* STK-05
- *Status:* not started

#### REQ-REP-05 - Sourced parameters

- *Text:* Every model parameter shall come from a config file that cites its source (firmware file and line, paper table, datasheet or our measurement); values still to be measured are marked MEASURE and unconfirmed facts UNVERIFIED.
- *Rationale:* A calibrated drone is just another config file; every number is traceable (Module 01b, digital thread).
- *Verification method:* Inspection; Test
- *Satisfied by:* ModelConfig
- *Verified by:*
  - `tests/test_params.py::test_paper_thrust_curve_values`
  - INSPECTION: configs/cf21bl_swingtwin.yaml, twin_core/firmware/constants.py, docs/firmware_facts.md
- *Derived from:* STK-05, REQ-TWN-01
- *Status:* verified (automated)

### 2.13 Coupled discipline models

#### REQ-INT-01 - Two coupled disciplines with an explicit interface

- *Text:* Flight dynamics and the cable pendulum shall be separate discipline models that exchange only the hook acceleration and velocity (flight dynamics to pendulum) and the cable force T s - F_damp (pendulum to flight dynamics); the partitioned co-simulation shall converge to the monolithic model.
- *Rationale:* Course M3: at least two coupled discipline models, with the interface between them defined explicitly.
- *Verification method:* Test
- *Satisfied by:* FlightDynamicsModel, CablePendulumModel
- *Verified by:*
  - `tests/test_pendulum.py::test_partitioned_pendulum_converges_to_the_monolithic_model`
  - `tests/test_dynamics.py::test_newtons_second_law_for_whole_system`
- *Derived from:* STK-06
- *Status:* verified (automated)

#### REQ-INT-02 - Taut-cable validity

- *Text:* The coupled model shall compute the cable tension T at every step and flag T <= 0. The full-flight simulator shall then switch to a slack-cable model (free bead) and re-tension the string with an inelastic impulse.
- *Rationale:* The taut-cable model is valid only while T > 0 (proposal Sec. 4.1).
- *Verification method:* Test
- *Satisfied by:* FlightDynamicsModel, CablePendulumModel
- *Verified by:*
  - `tests/test_dynamics.py::test_compressed_cable_is_flagged_by_negative_tension`
  - `tests/test_dynamics.py::test_hover_is_an_equilibrium`
  - `tests/test_hybrid.py::test_slack_bead_is_ballistic`
  - `tests/test_hybrid.py::test_retension_conserves_momentum_and_dissipates_energy`
- *Derived from:* REQ-INT-01
- *Status:* verified (automated)

#### REQ-INT-03 - Model verified against physics laws

- *Text:* The coupled model shall satisfy Newton's second law for the whole system, conservation of energy and of horizontal momentum where they apply, the free-support swing frequency omega^2 = g (1 + mu) / L, and the damping ratio predicted for the pivot friction.
- *Rationale:* Code verification comes before validation: the model must do what its equations say (Handbook Sec. 9).
- *Verification method:* Test
- *Satisfied by:* FlightDynamicsModel, CablePendulumModel
- *Verified by:*
  - `tests/test_dynamics.py::test_energy_is_conserved_without_thrust_or_damping`
  - `tests/test_dynamics.py::test_horizontal_momentum_is_conserved_with_level_thrust`
  - `tests/test_dynamics.py::test_free_support_swing_frequency`
  - `tests/test_dynamics.py::test_pivot_damping_gives_predicted_damping_ratio`
  - `tests/test_pendulum.py::test_natural_frequency_is_the_free_support_value`
- *Derived from:* REQ-INT-01
- *Status:* verified (automated)

#### REQ-INT-04 - Calibration and validation on the real drone (M3)

- *Text:* The coupled model shall be calibrated (vehicle mass, hook offset, thrust scale, sensor noise) and validated against real flights (hover rpm, take-off overshoot, step response, swing frequency), with the residual errors and an uncertainty statement documented.
- *Rationale:* Course M3. Every result so far is from simulation (Handbook Sec. 9).
- *Verification method:* Test; Analysis
- *Satisfied by:* FlightDynamicsModel, ModelConfig
- *Verified by:*
  - HW: P0 measurements and P3/P4 validation flights (Handbook Sec. 8 recipe)
- *Derived from:* STK-06
- *Status:* hardware only

### 2.14 Identification

#### REQ-IDN-01 - Per-vehicle thrust calibration

- *Text:* Each vehicle shall be calibrated once by a no-payload hover at its weighed mass (0.01 g scale). The thrust-curve scale kappa = m_q g / mean(sum F) is stored and used by the calibrated-ratio mass method.
- *Rationale:* A 5 % thrust-curve error is about 3 g of payload with the absolute method; the ratio method cancels it (Handbook Sec. 5).
- *Verification method:* Test
- *Satisfied by:* MassIdentifier, TwinHookup
- *Verified by:*
  - `tests/test_identification.py::test_calibration_of_the_nominal_drone_is_unity`
  - `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session`
  - HW: calibration hover of the real vehicle
- *Derived from:* REQ-TWN-01
- *Status:* verified (automated)

#### REQ-IDN-02 - Automatic analysis windows

- *Text:* The hover window for the mass shall be found automatically: >= 4 s long, starting >= 6 s after the take-off plan ends, clear of commanded moves and of the 3 s after each, with a 2 s-smoothed speed < 0.10 m/s and an altitude span <= 0.08 m. A flight without such a window is rejected with a reason.
- *Rationale:* Hand-flown flights have no protocol, and the altitude integrator needs time to settle after a load change (WORKLOG Steps 2 and 5C).
- *Verification method:* Test
- *Satisfied by:* WindowDetector
- *Verified by:*
  - `tests/test_twin_hookup.py::test_hover_window_follows_the_settling_rule_and_avoids_moves`
  - `tests/test_twin_hookup.py::test_window_detection_works_with_sensor_noise`
  - `tests/test_twin_hookup.py::test_short_or_restless_flights_have_no_hover_window`
- *Derived from:* REQ-SYN-03
- *Status:* verified (automated)

#### REQ-IDN-03 - Honest identification uncertainty

- *Text:* Identification shall report 1-sigma values and 95 % intervals that account for autocorrelated samples (moving-block bootstrap for the mass; inverse Hessian with AR(1) inflation for the length) and propagate the mass-ratio uncertainty into L. In a Monte Carlo the 95 % intervals shall contain the truth in at least 5 of 6 cases.
- *Rationale:* Module 01b: the twin must carry an estimate of its own error.
- *Verification method:* Test
- *Satisfied by:* MassIdentifier, SwingIdentifier
- *Verified by:*
  - `tests/test_identification.py::test_block_bootstrap_matches_ar1_theory`
  - `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage`
  - `tests/test_identification.py::test_payload_mass_within_one_gram`
- *Derived from:* STK-03
- *Status:* verified (automated)

### 2.15 State estimation (M4)

#### REQ-EST-01 - Live swing estimator (M4)

- *Text:* During flight a live estimator shall process every 100 Hz row - the incremental form of the identification Kalman filter, with L, mu, damping, biases and noise from the last identification - and give the swing angle and rate per axis with their covariance. On the same data it shall equal the offline filter.
- *Rationale:* Course M4: a state estimator keeping the model synchronised with the live asset. The proposal's UKF is replaced by the linear per-axis filter that the identification already validates.
- *Verification method:* Test
- *Satisfied by:* LiveSwingEstimator
- *Verified by:*
  - `tests/test_live_estimator.py::test_live_filter_reproduces_the_offline_filter_row_by_row`
  - `tests/test_live_estimator.py::test_live_filter_reproduces_the_offline_filter_with_dropped_packets`
  - `tests/test_live_estimator.py::test_online_alignment_reproduces_merge_blocks`
  - `tests/test_live_estimator.py::test_live_tracking_of_the_hidden_swing_on_a_new_flight`
  - `tests/test_live_swingsim.py::test_live_twin_tracks_and_its_estimates_are_recorded`
- *Derived from:* STK-06, REQ-TWN-02
- *Status:* verified (automated)

#### REQ-EST-02 - Consistency monitoring (NIS)

- *Text:* The estimator shall compare the windowed normalised innovation squared with two-sided 95 % chi-square bounds; a failure raises a flag, triggers a hold and requests re-identification.
- *Rationale:* Proposal Eq. nis. Module 01b interface table: when the consistency flag is raised, trust nothing downstream.
- *Verification method:* Test
- *Satisfied by:* LiveSwingEstimator, SwingGuard
- *Verified by:*
  - `tests/test_live_estimator.py::test_nis_bounds_and_consistency_flag`
  - `tests/test_live_estimator.py::test_live_tracking_of_the_hidden_swing_on_a_new_flight`
  - PLANNED: an NIS failure triggering a hold and a re-identification (the flag is computed and shown, not acted on)
- *Derived from:* STK-03
- *Status:* partly verified (automated)

### 2.16 Surrogate (M3, Assignment 2)

#### REQ-SUR-01 - Surrogate for online use (M3, Assignment 2)

- *Text:* A surrogate of the route outcome (peak swing, delivery time) over payload mass, length, damping, distance, move duration, shaper, frequency ratio and design damping ratio shall be fast enough for REQ-LAT-02, with its speed-accuracy trade-off and domain of validity documented. Inputs outside the trained domain are flagged, never extrapolated silently.
- *Rationale:* Course M3 and Assignment 2; the latency budget rules out exact simulation in the decision (REQ-LAT-02).
- *Verification method:* Test; Analysis
- *Satisfied by:* Surrogate
- *Verified by:*
  - `tests/test_surrogate.py::test_forecaster_implements_the_protocol_and_maps_samples_correctly`
  - `tests/test_surrogate.py::test_out_of_domain_samples_are_flagged_or_refused`
  - `tests/test_surrogate.py::test_out_of_domain_samples_can_be_answered_by_exact_simulation`
  - `tests/test_surrogate_trained.py::test_surrogate_matches_a_fresh_exact_simulation`
  - `tests/test_surrogate_trained.py::test_deployed_forecaster_is_a_forecaster_and_fast_enough`
  - `tests/test_surrogate_trained.py::test_trained_forecaster_flags_routes_outside_its_box`
  - ANALYSIS: docs/surrogate/surrogate_report.md - speed-accuracy study (GP chosen at N = 640, 0.33 s per decision), held-out validation against 520 exact runs, domain of validity
- *Derived from:* STK-06
- *Status:* verified (automated)

### 2.17 Virtual asset (simulator and firmware replica)

#### REQ-SIM-01 - Firmware replica

- *Text:* The simulator shall replicate the crazyflie-firmware 2026.08 behaviour (commit 54f31e2) that shapes the swing and the flight phases: the PID cascade and its loop rates, the mixer, battery compensation and thrust cap, the high-level commander and planner, and the supervisor.
- *Rationale:* The twin must predict the swing of this vehicle under its real controller: the closed-loop swing frequency depends on the controller (proposal Sec. 2.3).
- *Verification method:* Test
- *Satisfied by:* FirmwareReplica
- *Verified by:*
  - `tests/test_firmware_controller.py::test_mixer_roll_pitch_yaw_directions`
  - `tests/test_firmware_controller.py::test_position_loop_runs_only_every_10_ticks`
  - `tests/test_hl_commander.py::test_poly7_nojerk_meets_all_eight_boundary_conditions`
  - `tests/test_hl_commander.py::test_go_to_replans_from_the_current_setpoint_smoothly`
  - `tests/test_supervisor.py::test_flying_landed_and_auto_disarm_timeline`
  - HW: compare with real flights (REQ-INT-04)
- *Derived from:* REQ-TWN-03
- *Status:* verified (automated)

#### REQ-SIM-02 - Same data path for simulated flights

- *Text:* Simulated flights shall produce log blocks identical in names, units, types and timing to those recorded through the radio bridge, so that the twin reads both with the same code.
- *Rationale:* With one data path, what is verified in simulation carries over to real data unchanged.
- *Verification method:* Test
- *Satisfied by:* Simulator, CflibFacade
- *Verified by:*
  - `tests/test_crazyflie_sim.py::test_recorded_logs_have_the_real_format`
  - `tests/test_cflib_facade.py::test_log_callbacks_carry_the_crazyflie_clock_and_radio_types`
  - `tests/test_crazyflie_sim.py::test_airborne_flight_matches_the_step2_flight_simulator`
- *Derived from:* REQ-DAT-01
- *Status:* verified (automated)

#### REQ-SIM-03 - Real-time pacing

- *Text:* SwingSim shall pace the virtual drone to the wall clock at 1x and 2x within 5 % and report when the CPU cannot keep up.
- *Rationale:* A live twin and an operator need real time (Module 01b latency budget).
- *Verification method:* Test
- *Satisfied by:* SwingSimGroundStation
- *Verified by:*
  - `tests/test_swingsim.py::test_runner_paces_simulated_time_to_the_wall_clock`
- *Derived from:* REQ-TWN-02
- *Status:* verified (automated)

### 2.18 User entity

#### REQ-USR-01 - Ground station

- *Text:* The operator shall fly the drone from the ground station - arm/disarm, take off, go_to (also by clicking on the floor), hold, land, emergency stop - and see the flight phase, the supervisor and planner states, the swing, the rotor speeds and the twin's estimates. Firmware rejections and invalid commands are reported.
- *Rationale:* ISO 23247 user entity: the operator is the decision-maker (Module 01b).
- *Verification method:* Test; Demonstration
- *Satisfied by:* SwingSimGroundStation
- *Verified by:*
  - `tests/test_swingsim.py::test_websocket_flight_arm_takeoff_goto_land_with_recording`
  - `tests/test_swingsim.py::test_firmware_rejections_reach_the_operator`
  - `tests/test_swingsim.py::test_unknown_and_malformed_commands_are_refused`
  - `tests/test_swingsim.py::test_static_front_end_is_served_offline`
  - `tests/test_swingsim.py::test_front_end_javascript_parses`
- *Derived from:* STK-01
- *Status:* verified (automated)

#### REQ-USR-02 - Decision display

- *Text:* The operator console shall show each GO/NO-GO with its reason and forecast (peak swing with its 90 % interval, delivery time), the live swing estimate +/- 2 sigma, and every guard alert.
- *Rationale:* Module 01a: an uncertainty statement a human is willing to act on, and an organisational path from the twin's output to the action.
- *Verification method:* Demonstration
- *Satisfied by:* OperatorConsole, SwingSimGroundStation
- *Verified by:*
  - `tests/test_live_swingsim.py::test_live_twin_tracks_and_its_estimates_are_recorded`
  - `tests/test_live_swingsim.py::test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing`
  - `tests/test_swingsim.py::test_front_end_javascript_parses`
  - INSPECTION: docs/live/swingsim_live_twin.png (live estimate +/- 2 sigma, guard limit and alert)
  - PLANNED: GO/NO-GO with its reason and forecast in the SwingSim console (the decision layer is not yet integrated in the app)
- *Derived from:* STK-01
- *Status:* partly verified (automated)

### 2.19 Validation on hardware

#### REQ-VAL-01 - Hardware validation campaign

- *Text:* The twin shall be validated on the real vehicle against all six success criteria: 10 payload configurations (1); held-out flights with 240 fps camera ground truth synchronised by an LED event (2, and 3 with 20 held-out runs); paired delivery flights (4); latency logs (5); and a weighed payload set including 13-15 g NO-GO payloads (6).
- *Rationale:* Module 00: a simulation talking to a simulation is not accepted. Proposal Sec. 6.
- *Verification method:* Test
- *Satisfied by:* SwingTwinSystem, GroundTruthRig
- *Verified by:*
  - HW: validation campaign (P7)
- *Derived from:* STK-03, STK-06
- *Status:* hardware only

#### REQ-VAL-02 - Lab measurements (P0)

- *Text:* Before the identification flights the team shall measure and enter in the config: the vehicle mass (with deck, guards and hook), the hook offset, the string length and bead mass and radius (ground truth only), the leg height, the idle rpm, and the sensor noise of a real hover; and flash firmware >= 2026.08 and check the four rpm channels.
- *Rationale:* Every value marked MEASURE in configs/cf21bl_swingtwin.yaml is an estimate (Handbook Secs. 8, 9).
- *Verification method:* Inspection
- *Satisfied by:* ModelConfig
- *Verified by:*
  - HW: P0 checklist (Handbook Sec. 8, 'Use measured lab values')
- *Derived from:* REQ-INT-04
- *Status:* hardware only

### 2.20 Test cases («verify» sources)

138 distinct automated tests verify the requirements. In Cameo, create one «testCase» per row (name = the test node ID) in the `05_Verification` package and draw «verify» from it to each requirement listed (Step 9 of the build guide).

| Test case (pytest node ID) | Verifies |
|---|---|
| `tests/test_cflib_facade.py::test_example_flight_script_flies_and_stores_a_twin_flight` | REQ-DAT-03, REQ-REP-02 |
| `tests/test_cflib_facade.py::test_log_callbacks_carry_the_crazyflie_clock_and_radio_types` | REQ-DAT-02, REQ-SIM-02 |
| `tests/test_cflib_facade.py::test_log_config_is_validated_like_cflib` | REQ-REP-02 |
| `tests/test_cflib_facade.py::test_params_round_trip_and_velocity_limit_is_effective` | REQ-TWN-04 |
| `tests/test_cflib_facade.py::test_script_blocks_are_the_twin_log_schema` | REQ-DAT-01 |
| `tests/test_cflib_facade.py::test_supervisor_status_bits_follow_the_flight` | REQ-SAF-06 |
| `tests/test_cflib_facade.py::test_sync_logger_advances_the_simulation` | REQ-REP-02 |
| `tests/test_crazyflie_sim.py::test_airborne_flight_matches_the_step2_flight_simulator` | REQ-SIM-02 |
| `tests/test_crazyflie_sim.py::test_commands_need_arming_and_arming_spins_motors_to_idle` | REQ-SAF-09 |
| `tests/test_crazyflie_sim.py::test_emergency_stop_drops_the_drone_and_locks` | REQ-SAF-06 |
| `tests/test_crazyflie_sim.py::test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms` | REQ-SAF-05 |
| `tests/test_crazyflie_sim.py::test_payload_changes_only_on_the_ground_disarmed` | REQ-SAF-07 |
| `tests/test_crazyflie_sim.py::test_recorded_logs_have_the_real_format` | REQ-DEC-07, REQ-SYN-01, REQ-SIM-02 |
| `tests/test_crazyflie_sim.py::test_stop_cuts_motors_but_hold_hovers_in_place` | REQ-TWN-04, REQ-DEC-03, REQ-SAF-04 |
| `tests/test_decision_contract.py::test_belief_sampling_and_construction` | REQ-TWN-03, REQ-TWN-04 |
| `tests/test_decision_contract.py::test_peak_swing_and_delivery_time` | REQ-DEC-02 |
| `tests/test_decision_contract.py::test_pieces_are_continuous_up_to_acceleration` | REQ-DEC-05 |
| `tests/test_decision_contract.py::test_poly4d_pieces_reproduce_the_reference` | REQ-TWN-04, REQ-DEC-05 |
| `tests/test_decision_contract.py::test_shaped_route_starts_and_ends_at_rest` | REQ-DEC-04 |
| `tests/test_decision_contract.py::test_shaper_cancels_residual_vibration_of_its_design_mode` | REQ-DEC-04 |
| `tests/test_decision_contract.py::test_zv_residual_follows_the_textbook_robustness_curve` | REQ-DEC-04 |
| `tests/test_decision_decide.py::test_chance_constraint_uses_the_forecast_distribution` | REQ-DEC-01, REQ-DEC-02, REQ-SAF-03 |
| `tests/test_decision_decide.py::test_fast_forecaster_is_rechecked_by_the_exact_one` | REQ-LAT-02 |
| `tests/test_decision_decide.py::test_fastest_admissible_route_is_chosen` | REQ-DEC-01, REQ-DEC-02, REQ-SAF-02 |
| `tests/test_decision_decide.py::test_flight_plan_is_the_route_as_poly4d_pieces` | REQ-DEC-07 |
| `tests/test_decision_decide.py::test_independent_confirmation_removes_a_lucky_candidate` | REQ-DEC-01 |
| `tests/test_decision_decide.py::test_no_admissible_route_is_no_go` | REQ-DEC-01 |
| `tests/test_decision_decide.py::test_screened_search_finds_the_same_route_with_fewer_forecasts` | REQ-DEC-02 |
| `tests/test_decision_decide.py::test_thrust_margin_is_the_proposal_equation` | REQ-DEC-01, REQ-SAF-01 |
| `tests/test_decision_decide.py::test_thrust_no_go_is_reported_and_never_flown` | REQ-DEC-01, REQ-DEC-07, REQ-SAF-01 |
| `tests/test_decision_fly_route.py::test_go_plan_is_uploaded_and_flown` | REQ-TWN-04 |
| `tests/test_decision_fly_route.py::test_no_go_plan_is_refused` | REQ-TWN-04, REQ-SAF-01 |
| `tests/test_decision_forecast.py::test_noise_free_forecast_is_simulate_outcome` | REQ-SAF-03 |
| `tests/test_decision_forecast.py::test_noisy_forecast_common_random_numbers_in_a_process_pool` | REQ-TWN-03 |
| `tests/test_decision_return_arrow.py::test_31_pieces_fit_and_32_fail_at_the_packet_that_crosses_the_end` | REQ-DEC-05 |
| `tests/test_decision_return_arrow.py::test_cflib_script_uploads_and_flies_a_route_on_the_virtual_crazyflie` | REQ-TWN-04, REQ-DEC-05 |
| `tests/test_decision_return_arrow.py::test_cflib_trajectory_memory_api` | REQ-DEC-05 |
| `tests/test_decision_return_arrow.py::test_uploaded_route_in_crazyflie_sim_matches_the_forecast_model` | REQ-TWN-04 |
| `tests/test_decision_return_arrow.py::test_uploaded_route_setpoint_equals_the_route_reference` | REQ-DEC-05 |
| `tests/test_decision_simulate.py::test_route_is_flown_safely_and_scored` | REQ-DEC-02 |
| `tests/test_decision_simulate.py::test_shaping_with_the_right_frequency_reduces_swing` | REQ-DEC-04, REQ-DEC-06 |
| `tests/test_decision_trade_tables.py::test_case_verdict_separates_thrust_from_no_admissible_route` | REQ-DEC-06 |
| `tests/test_dynamics.py::test_compressed_cable_is_flagged_by_negative_tension` | REQ-INT-02 |
| `tests/test_dynamics.py::test_energy_is_conserved_without_thrust_or_damping` | REQ-INT-03 |
| `tests/test_dynamics.py::test_free_support_swing_frequency` | REQ-INT-03 |
| `tests/test_dynamics.py::test_horizontal_momentum_is_conserved_with_level_thrust` | REQ-INT-03 |
| `tests/test_dynamics.py::test_hover_is_an_equilibrium` | REQ-INT-02 |
| `tests/test_dynamics.py::test_newtons_second_law_for_whole_system` | REQ-INT-01 |
| `tests/test_dynamics.py::test_pivot_damping_gives_predicted_damping_ratio` | REQ-INT-03 |
| `tests/test_environment.py::test_installed_versions_match_lock_file` | REQ-REP-01 |
| `tests/test_environment.py::test_python_is_3_12` | REQ-REP-01 |
| `tests/test_environment.py::test_twin_core_is_imported_from_this_repo` | REQ-REP-01 |
| `tests/test_firmware_controller.py::test_cap_reduces_all_motors_equally_on_a_low_battery` | REQ-SAF-01 |
| `tests/test_firmware_controller.py::test_mixer_roll_pitch_yaw_directions` | REQ-SIM-01 |
| `tests/test_firmware_controller.py::test_position_error_plus_x_tilts_nose_down` | REQ-OBS-05 |
| `tests/test_firmware_controller.py::test_position_loop_runs_only_every_10_ticks` | REQ-SIM-01 |
| `tests/test_handbook.py::test_every_referenced_path_exists` | REQ-REP-03 |
| `tests/test_hl_commander.py::test_go_to_replans_from_the_current_setpoint_smoothly` | REQ-SIM-01 |
| `tests/test_hl_commander.py::test_poly7_nojerk_meets_all_eight_boundary_conditions` | REQ-SIM-01 |
| `tests/test_hl_commander.py::test_stop_cuts_the_motors_and_go_to_from_idle_starts_at_the_estimate` | REQ-SAF-04 |
| `tests/test_hybrid.py::test_retension_conserves_momentum_and_dissipates_energy` | REQ-INT-02 |
| `tests/test_hybrid.py::test_slack_bead_is_ballistic` | REQ-INT-02 |
| `tests/test_identification.py::test_block_bootstrap_matches_ar1_theory` | REQ-IDN-03 |
| `tests/test_identification.py::test_calibration_cancels_a_thrust_curve_error` | REQ-TWN-01, REQ-FID-02 |
| `tests/test_identification.py::test_calibration_of_the_nominal_drone_is_unity` | REQ-IDN-01 |
| `tests/test_identification.py::test_invalid_rpm_samples_are_ignored` | REQ-OBS-04 |
| `tests/test_identification.py::test_length_and_hidden_swing_from_a_noisy_flight` | REQ-TWN-03, REQ-FID-01, REQ-FID-03 |
| `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage` | REQ-FID-01, REQ-FID-02, REQ-FID-03, REQ-IDN-03 |
| `tests/test_identification.py::test_payload_mass_within_one_gram` | REQ-FID-02, REQ-IDN-03 |
| `tests/test_identification_gaps.py::test_filter_survives_dropped_packets` | REQ-SYN-01 |
| `tests/test_identification_gaps.py::test_identification_with_two_percent_packet_loss_matches_the_clean_result` | REQ-SYN-01 |
| `tests/test_identify_flight_script.py::test_identification_json_carries_live_params` | REQ-SYN-03 |
| `tests/test_live_estimator.py::test_gaps_are_predicted_through_with_growing_uncertainty` | REQ-SYN-02 |
| `tests/test_live_estimator.py::test_gate_follows_the_height_and_new_parameters_wait_for_the_next_flight` | REQ-SYN-03 |
| `tests/test_live_estimator.py::test_late_out_of_order_long_gaps_and_reboots` | REQ-SYN-02 |
| `tests/test_live_estimator.py::test_live_estimator_tracks_a_noise_free_swing` | REQ-SYN-02 |
| `tests/test_live_estimator.py::test_live_filter_reproduces_the_offline_filter_row_by_row` | REQ-EST-01 |
| `tests/test_live_estimator.py::test_live_filter_reproduces_the_offline_filter_with_dropped_packets` | REQ-EST-01 |
| `tests/test_live_estimator.py::test_live_tracking_of_the_hidden_swing_on_a_new_flight` | REQ-TWN-03, REQ-FID-03, REQ-EST-01, REQ-EST-02 |
| `tests/test_live_estimator.py::test_nis_bounds_and_consistency_flag` | REQ-EST-02 |
| `tests/test_live_estimator.py::test_online_alignment_reproduces_merge_blocks` | REQ-EST-01 |
| `tests/test_live_swingsim.py::test_commands_carry_their_source` | REQ-DEC-07 |
| `tests/test_live_swingsim.py::test_live_twin_compute_cost_is_small_against_real_time` | REQ-LAT-01 |
| `tests/test_live_swingsim.py::test_live_twin_tracks_and_its_estimates_are_recorded` | REQ-TWN-02, REQ-SYN-02, REQ-EST-01, REQ-USR-02 |
| `tests/test_live_swingsim.py::test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing` | REQ-TWN-04, REQ-DEC-03, REQ-DEC-07, REQ-USR-02 |
| `tests/test_live_swingsim.py::test_websocket_live_twin_guard_and_pacing_at_1x` | REQ-TWN-02, REQ-DEC-03, REQ-LAT-01 |
| `tests/test_log_schema.py::test_block_and_variable_counts_within_firmware_limits` | REQ-DAT-01 |
| `tests/test_log_schema.py::test_every_block_fits_the_firmware_limit` | REQ-DAT-01 |
| `tests/test_log_schema.py::test_invalid_rpm_becomes_nan_not_a_number` | REQ-OBS-04 |
| `tests/test_log_schema.py::test_merge_aligns_offset_blocks_and_keeps_gaps` | REQ-SYN-01, REQ-DAT-02 |
| `tests/test_log_schema.py::test_unit_conversions` | REQ-DAT-01 |
| `tests/test_log_schema.py::test_unwrap_time_removes_rollover` | REQ-DAT-02 |
| `tests/test_params.py::test_paper_thrust_curve_values` | REQ-REP-05 |
| `tests/test_pendulum.py::test_linear_model_driven_by_measured_tilt_reproduces_the_closed_loop_swing` | REQ-OBS-02 |
| `tests/test_pendulum.py::test_natural_frequency_is_the_free_support_value` | REQ-INT-03 |
| `tests/test_pendulum.py::test_partitioned_pendulum_converges_to_the_monolithic_model` | REQ-INT-01 |
| `tests/test_protocol.py::test_validation_enforces_settling_and_acceleration_limits` | REQ-SAF-02 |
| `tests/test_rotation.py::test_positive_pitch_tilts_thrust_toward_plus_x` | REQ-OBS-05 |
| `tests/test_simulator.py::test_hover_rpm_independent_of_battery_and_thrust_model_error` | REQ-OBS-01 |
| `tests/test_simulator.py::test_logged_rpm_encodes_the_total_weight` | REQ-OBS-01 |
| `tests/test_simulator.py::test_logs_have_the_real_format_and_merge_cleanly` | REQ-SYN-01 |
| `tests/test_simulator.py::test_payload_raises_hover_rpm_as_predicted` | REQ-OBS-01 |
| `tests/test_simulator.py::test_swing_frequency_is_visible_in_the_logged_accelerometer` | REQ-TWN-01, REQ-OBS-02 |
| `tests/test_supervisor.py::test_boots_into_preflight_checks_passed_and_arms_only_from_there` | REQ-SAF-09 |
| `tests/test_supervisor.py::test_emergency_stop_locks_until_reboot` | REQ-SAF-06 |
| `tests/test_supervisor.py::test_flying_landed_and_auto_disarm_timeline` | REQ-SIM-01 |
| `tests/test_supervisor.py::test_rpm_check_passes_after_200_ms_in_range` | REQ-SAF-09 |
| `tests/test_surrogate.py::test_end_to_end_gp_forecaster_recovers_quantiles_of_a_known_response` | REQ-FID-04 |
| `tests/test_surrogate.py::test_forecaster_implements_the_protocol_and_maps_samples_correctly` | REQ-SUR-01 |
| `tests/test_surrogate.py::test_model_uncertainty_and_noise_term_widen_the_forecast` | REQ-TWN-03 |
| `tests/test_surrogate.py::test_out_of_domain_samples_are_flagged_or_refused` | REQ-SUR-01 |
| `tests/test_surrogate.py::test_out_of_domain_samples_can_be_answered_by_exact_simulation` | REQ-SUR-01 |
| `tests/test_surrogate.py::test_quantile_noise_recovers_known_conditional_quantiles` | REQ-FID-04 |
| `tests/test_surrogate_trained.py::test_deployed_forecaster_is_a_forecaster_and_fast_enough` | REQ-LAT-02, REQ-SUR-01 |
| `tests/test_surrogate_trained.py::test_surrogate_matches_a_fresh_exact_simulation` | REQ-TWN-03, REQ-FID-04, REQ-SUR-01 |
| `tests/test_surrogate_trained.py::test_trained_forecaster_flags_routes_outside_its_box` | REQ-SUR-01 |
| `tests/test_swingsim.py::test_default_landing_is_slow_enough_not_to_drop_the_drone` | REQ-SAF-05 |
| `tests/test_swingsim.py::test_firmware_rejections_reach_the_operator` | REQ-DEC-07, REQ-USR-01 |
| `tests/test_swingsim.py::test_front_end_javascript_parses` | REQ-USR-01, REQ-USR-02 |
| `tests/test_swingsim.py::test_go_to_is_kept_inside_the_flight_volume` | REQ-SAF-08 |
| `tests/test_swingsim.py::test_payload_only_on_the_ground_disarmed` | REQ-SAF-07 |
| `tests/test_swingsim.py::test_runner_paces_simulated_time_to_the_wall_clock` | REQ-SIM-03 |
| `tests/test_swingsim.py::test_static_front_end_is_served_offline` | REQ-USR-01 |
| `tests/test_swingsim.py::test_telemetry_schema_and_json` | REQ-TWN-02, REQ-SYN-01 |
| `tests/test_swingsim.py::test_unknown_and_malformed_commands_are_refused` | REQ-USR-01 |
| `tests/test_swingsim.py::test_websocket_flight_arm_takeoff_goto_land_with_recording` | REQ-TWN-02, REQ-USR-01 |
| `tests/test_sysml_docs.py::test_every_cited_path_exists` | REQ-REP-03 |
| `tests/test_sysml_docs.py::test_every_cited_test_exists` | REQ-REP-03 |
| `tests/test_twin_hookup.py::test_calibration_then_identification_of_a_recorded_session` | REQ-TWN-01, REQ-TWN-02, REQ-FID-01, REQ-SYN-03, REQ-IDN-01 |
| `tests/test_twin_hookup.py::test_hover_window_follows_the_settling_rule_and_avoids_moves` | REQ-SYN-03, REQ-IDN-02 |
| `tests/test_twin_hookup.py::test_short_or_restless_flights_have_no_hover_window` | REQ-IDN-02 |
| `tests/test_twin_hookup.py::test_window_detection_works_with_sensor_noise` | REQ-IDN-02 |
| `tests/test_virtual_lab.py::test_choose_design_respects_every_limit` | REQ-SAF-02, REQ-SAF-03 |
| `tests/test_virtual_lab.py::test_flight_round_trip` | REQ-DAT-03 |
| `tests/test_virtual_lab.py::test_real_flights_have_no_truth` | REQ-OBS-06 |
| `tests/test_virtual_lab.py::test_robust_selection_uses_the_noise_quantile_not_the_nominal_swing` | REQ-SAF-03 |
| `tests/test_virtual_lab.py::test_save_rejects_blocks_without_the_raw_columns` | REQ-DAT-03 |
| `tests/test_virtual_lab.py::test_virtual_identification_flight_is_safe_and_informative` | REQ-SAF-02, REQ-SAF-03 |

### 2.21 «satisfy» summary (block → requirements)

| Block | Satisfies |
|---|---|
| AttBlock | REQ-OBS-05, REQ-DAT-01 |
| CablePendulumModel | REQ-INT-01, REQ-INT-02, REQ-INT-03 |
| CableString | REQ-SAF-10 |
| CflibBridge | REQ-TWN-02, REQ-TWN-04, REQ-LAT-01, REQ-SYN-01, REQ-DAT-02 |
| CflibFacade | REQ-REP-02, REQ-SIM-02 |
| Dashboard | REQ-DAT-04 |
| DecisionLayer | STK-01, REQ-TWN-04, REQ-DEC-06, REQ-DEC-07, REQ-LAT-02 |
| ESC_DShot | REQ-OBS-01 |
| FirmwareReplica | REQ-SIM-01 |
| FlightDynamicsModel | REQ-INT-01, REQ-INT-02, REQ-INT-03, REQ-INT-04 |
| FlightScript | REQ-DAT-03, REQ-REP-02 |
| FlightStorage | REQ-TWN-01, REQ-DEC-07, REQ-OBS-06, REQ-DAT-02, REQ-DAT-03 |
| Forecaster | REQ-TWN-03, REQ-DEC-01, REQ-FID-04 |
| GoNoGoEvaluator | REQ-DEC-01, REQ-SAF-01 |
| GroundTruthRig | REQ-OBS-06, REQ-VAL-01 |
| Hook | REQ-SAF-10 |
| IMU_BMI088 | REQ-OBS-02 |
| Identification | STK-03, REQ-TWN-01, REQ-SYN-03 |
| ImuBlock | REQ-DAT-01 |
| InputShaper | REQ-DEC-04, REQ-DEC-05 |
| KinBlock | REQ-DAT-01 |
| LabEnvironment | REQ-SAF-10 |
| LiveSwingEstimator | STK-03, REQ-TWN-02, REQ-TWN-03, REQ-DEC-03, REQ-LAT-01, REQ-FID-03, REQ-SYN-02, REQ-SYN-03, REQ-EST-01, REQ-EST-02 |
| LocoDeck | REQ-OBS-03 |
| LogSubsystem | REQ-SYN-01, REQ-DAT-01 |
| ManoeuvreDesigner | REQ-SAF-02, REQ-SAF-03 |
| MassIdentifier | REQ-TWN-01, REQ-FID-02, REQ-OBS-01, REQ-OBS-04, REQ-IDN-01, REQ-IDN-03 |
| ModelConfig | REQ-REP-05, REQ-INT-04, REQ-VAL-02 |
| MotBlock | REQ-OBS-04, REQ-DAT-01 |
| OfflineSwingSmoother | REQ-TWN-03, REQ-FID-03 |
| Operator | STK-01 |
| OperatorConsole | REQ-USR-02 |
| PowerDistribution | REQ-SAF-01 |
| RouteOptimizer | REQ-DEC-02, REQ-SAF-02 |
| ScoringMetrics | REQ-DEC-02 |
| Simulator | REQ-SIM-02 |
| Supervisor | REQ-SAF-06, REQ-SAF-09 |
| Surrogate | STK-03, REQ-TWN-03, REQ-LAT-02, REQ-FID-04, REQ-SUR-01 |
| SwingGuard | REQ-TWN-04, REQ-DEC-03, REQ-LAT-01, REQ-SAF-04, REQ-EST-02 |
| SwingIdentifier | REQ-TWN-01, REQ-FID-01, REQ-OBS-02, REQ-OBS-03, REQ-OBS-05, REQ-IDN-03 |
| SwingSimGroundStation | REQ-TWN-02, REQ-DEC-07, REQ-SYN-01, REQ-SAF-04, REQ-SAF-05, REQ-SAF-06, REQ-SAF-07, REQ-SAF-08, REQ-SIM-03, REQ-USR-01, REQ-USR-02 |
| SwingTwinSystem | STK-02, STK-04, STK-05, STK-06, REQ-REP-01, REQ-REP-03, REQ-REP-04, REQ-VAL-01 |
| TimeSeriesStore | REQ-DAT-04 |
| TrajectoryUploader | REQ-TWN-04, REQ-DEC-05 |
| TwinHookup | REQ-IDN-01 |
| WindowDetector | REQ-SYN-03, REQ-IDN-02 |

<!-- END GENERATED: requirements -->

---

## 3. Structure (BDD-1)

Diagram: `docs/sysml/diagrams/02_bdd_structure.puml`. Every block below is a SysML «block» unless marked «interfaceBlock», «valueType» or actor. Composition (filled diamond) is "is made of"; the multiplicity is on the part end.

### 3.1 System context

| Part | Type | Mult. | What it is |
|---|---|---|---|
| system | `SwingTwinSystem` | 1 | the system of interest: the asset plus its twin, in the four ISO 23247 bands |
| operator | `Operator` (actor) | 1 | the delivery operator, the decision-maker (or the autopilot acting for them) |
| environment | `LabEnvironment` | 1 | gravity, air, floor, flight volume with net and Loco anchors |
| groundTruth | `GroundTruthRig` | 0..1 | camera, scale and ruler; validation only, never read by the twin |

`SwingTwinContext` owns these four parts. The context is where SD-1 (one delivery) happens.

### 3.2 The system in four bands (ISO 23247, Module 01b)

`SwingTwinSystem` is composed of one block per band. The band blocks are the parts that IBD-1 connects.

| Band | Block (part : type) | Composed of | The return arrow |
|---|---|---|---|
| OME, the asset | `ome : ObservableElement` | `vehicle : Crazyflie21Brushless`, `string : CableString`, `bead : PayloadBead`, `anchors : LocoAnchors` | receives the commands, as motion |
| DCDC, sense and act | `dcdc : DataCollectionDeviceControl` | `imu : IMU_BMI088`, `esc : ESC_DShot [4]`, `locoDeck : LocoDeck`, `firmware : CrazyflieFirmware`, `radio : Crazyradio`, `bridge : CflibBridge`, `script : FlightScript [0..1]` | the command receiver: high-level commander, supervisor, parameters |
| Core, the twin | `core : TwinCore` | `config : ModelConfig`, `flightDynamics : FlightDynamicsModel`, `pendulum : CablePendulumModel`, `sensors : SensorModels`, `firmwareReplica : FirmwareReplica`, `simulator : Simulator`, `designer : ManoeuvreDesigner`, `storage : FlightStorage`, `identification : Identification`, `liveEstimator : LiveSwingEstimator`, `surrogate : Surrogate`, `decision : DecisionLayer`, `tsdb : TimeSeriesStore [0..1]` | decides the commands |
| User | `user : UserEntity` | `gcs : SwingSimGroundStation`, `console : OperatorConsole`, `dashboard : Dashboard [0..1]` | shows and confirms the decision |

The physical vehicle sits in OME and its on-board electronics (sensors, firmware) sit in DCDC. This follows the lecture's own mapping of the pendulum rig: the observable thing in OME; "everything that senses or actuates", including the microcontroller, in DCDC.

### 3.3 OME blocks and value properties

`Crazyflie21Brushless` is composed of `airframe : Airframe`, `rotor : Rotor [4]`, `battery : Battery` and `hook : Hook`. Its identity is `radioURI : String` (for example `radio://0/80/2M/E7E7E7E7E7`; the lab vehicle's address is MEASURE). The flight script stores the URI in each flight's `meta.json`.

| Block | Value property | Symbol | Value | Unit | Source | Status |
|---|---|---|---|---|---|---|
| Airframe | mass | m_q | 0.047 | kg | config `vehicle.mass`: paper Table II, 44 g with guards, plus Loco deck 3.3 g | MEASURE |
| Airframe | inertia | J | diag(3.3, 3.6, 5.9) e-5 | kg m^2 | config `vehicle.inertia`, paper Table II (with guards) | from paper |
| Airframe | armLength | l | 0.050 (0.0354 per axis) | m | config `vehicle.arm_length`; firmware ARM_LENGTH, cf21bl.h L46 | firmware |
| Airframe | bodyDrag | D | (0.0216, 0.0216, 0.0248) | kg/s | config `vehicle.body_drag`, crazyflow cf21B_500 | assumed |
| Airframe | legHeight | h_leg | 0.025 | m | config `ground.leg_height` | MEASURE |
| Hook | attachOffset | r_a | (0, 0, -0.015), body frame | m | config `vehicle.attach_offset` (estimate) | MEASURE |
| Rotor | thrustCoeffs | c1, c2, c3 | -0.0433191, 0.56176458, -0.23009526 | N | config `vehicle.thrust_coeffs`; paper Eq. 9 (CrazyflieBrushJAX code) | from paper |
| Rotor | omegaRef | omega_ref | 2900 | rad/s | config `vehicle.omega_ref`, paper sigma | from paper |
| Rotor | torqueCoeffs | d1, d2, d3 | 0.0002896, 0.00087032, -0.0003396 | N m | config `vehicle.torque_coeffs`; paper Eq. 10 | from paper; yaw torque 2x lower than firmware (UNVERIFIED) |
| Rotor | motorTimeConstant | T_mot | 0.05 | s | config, paper Table II | from paper |
| Rotor | maxRotorSpeed | Omega_max | 2900 (27,693 rpm) | rad/s | config `vehicle.max_rotor_speed`, paper K | from paper |
| Rotor | rotorInertia | J_m | 0.5e-7 | kg m^2 | config, paper Table II | from paper |
| Rotor | maxThrustModel | F(omega_ref) | 0.288 | N | derived from Eq. 9 (`VehicleParams.max_rotor_thrust`) | derived |
| Rotor | thrustCap | F_cap | 0.20 per motor, 0.80 total | N | firmware THRUST_MAX (Kconfig 200 mN), cf21bl.h L62-63; `twin_core/firmware/constants.py` | firmware |
| Rotor | idleThrust | - | 7000 (of 65535) | PWM ratio | Kconfig MOTORS_DEFAULT_IDLE_THRUST | firmware |
| Rotor | lowSpeedBranch | - | quadratic tangent below about 12,016 rpm | - | config `vehicle.thrust_low_speed`, `twin_core/models/params.py` | idle region UNVERIFIED |
| Rotor | position and spin | - | M1 front-right CCW, M2 back-right CW, M3 back-left CCW, M4 front-left CW | - | config `vehicle.layout`, firmware mixer | UNVERIFIED in text |
| Battery | capacity | - | 350 | mAh | Brushless datasheet | datasheet |
| Battery | vbatLow, vbatCritical | - | 3.35, 3.0 | V | cf21bl.h L37-38 | firmware |
| CableString | length (truth) | L | 0.25 | m | config `payload.cable_length` (ruler; ground truth only) | MEASURE |
| CableString | pivotDamping (truth) | c | 1.0e-4 | N m s | config `payload.pivot_damping` (unknown; the twin identifies b) | assumed |
| PayloadBead | mass (truth) | m_p | 0.012 | kg | config `payload.mass` (0.01 g scale; ground truth only) | MEASURE |
| PayloadBead | radius | r_b | 0.0075 | m | config `payload.radius` (15 mm bead) | MEASURE |
| PayloadBead | dragCoeff | k | 5.0e-5 | kg/m | config `payload.drag_coeff` (0.5 rho C_d A, 15 mm sphere) | assumed |
| LocoAnchors | count, mode | - | 8 anchors, TWR (one vehicle at a time) | - | proposal Sec. 3; SwingSim draws 8 corner anchors | layout MEASURE |
| LocoAnchors | rangingAccuracy | - | +/-0.10 | m | proposal asset table (Bitcraze LPS) | datasheet |

The string (`CableString`) is modelled as massless and inextensible, and the bead as a point mass (observability of cable mass and payload yaw: "faintly/no", proposal observability table).

`LabEnvironment`: g = 9.81 m/s^2 (firmware GRAVITY_MAGNITUDE, `twin_core/models/params.py`), air density 1.2 kg/m^3 (used in the bead drag), floor friction 0.5 for the legs and 0.4 for the bead (config `ground`, assumed), flight volume 4 m x 4 m x 2.5 m (SwingSim default, `swingsim/session.py`).

`GroundTruthRig` (validation only): phone camera at 120-240 fps perpendicular to the plane of motion, OpenCV colour tracking, a reference scale in the plane, an LED event logged by the twin for time synchronisation, a 0.01 g scale and a ruler (proposal Sec. 3). Status: planned (P3).

**Derived nominal values** (computed with `twin_core/models/params.py` from the config; used in PAR-1):

| Quantity | Value |
|---|---|
| mass ratio mu = m_p / m_q | 0.255 |
| free-support swing frequency omega_f (CB-05) | 7.02 rad/s (1.117 Hz, period 0.895 s) |
| fixed-pivot frequency sqrt(g/L) | 6.26 rad/s (period 1.003 s); omega_f is 12 % higher |
| hover rotor speed, bare / with bead (CB-06) | 15,789 / 17,909 rpm (ratio 1.134) |
| thrust-to-weight n, bare / with bead (CB-19) | 1.74 / 1.38 |
| swing damping rate b = c / (m_p L^2) (CB-16) | 0.133 1/s (damping ratio about 0.01) |
| lateral pull of a 10 deg swing, m_p g sin(theta) cos(theta) / m_q | 0.43 m/s^2 |

### 3.4 DCDC blocks and value properties

| Block | Value properties (value, source) | Status |
|---|---|---|
| `IMU_BMI088` | accRange +/-24 g; gyroRange +/-2000 deg/s; readRate 1000 Hz; software low-pass 2nd-order Butterworth, acc 30 Hz, gyro 80 Hz (`sensors_bmi088_bmp3xx.c` L140-141, firmware_facts Q1.6); accNoiseDensity 175 ug/sqrt(Hz) typ. (Bosch datasheet, proposal); assumed logged in-flight noise acc 0.03 g, gyro 1.0 deg/s (`ASSUMED_INFLIGHT_NOISE` in `twin_core/sensors/models.py`) | hardware; noise MEASURE |
| `ESC_DShot` [4] | protocol bidirectional DShot300; motor poles 12; rpm = 1e7 / period[us]; one telemetry exchange per 1 kHz tick; invalid value 65535 (firmware_facts Q6); RPM logging needs firmware >= 2026.08 | hardware |
| `LocoDeck` | mass 3.3 g; ranging accuracy +/-10 cm; feeds the on-board estimator; never used for the swing (REQ-OBS-03) | hardware |
| `CrazyflieFirmware` | version 2026.08, commit 54f31e2 (LGPL-3.0); controller PID (default `CONTROLLER_AUTO_SELECT`); loop rates main 1000 Hz, attitude 500 Hz, position 100 Hz, HL commander 100 Hz, supervisor 25 Hz; tilt limit 20 deg; velocity limits posCtlPid.xVelMax = yVelMax = zVelMax = 1.0 m/s; thrustBase 30000; trajectory memory 4096 B = 31 Poly4D pieces of 132 B (proposal asset table); supervisor timeouts: pre-flight 30 s, landing 3 s, spin-up 2 s, is-flying hysteresis 2 s, commander watchdog 0.5 s / 2 s; tumble: acc.z < 0.5 g for > 1 s or < -0.2 g for > 0.1 s (hl_commander_facts S4) | firmware |
| `CflibBridge` | cflib 0.1.34; four `LogConfig` blocks at `period_in_ms = 10`; `SyncCrazyflie`, `SyncLogger`, `high_level_commander`, `supervisor`, `param`; log time stamps 24-bit ms; parameter values returned as strings. Real cflib 0.1.34 is in the core environment; the sim facade matches its signatures, log types and trajectory bytes (`tests/test_cflib_real_api.py`); `experiments/flight_scripts/fly_protocol.py` flies the identification protocols on either | implemented and rehearsed on sim://; real radio not yet flown |
| `Crazyradio` | Crazyradio PA, 2.4 GHz, URI `radio://0/80/2M/<address>`; latency and packet loss not modelled (UNVERIFIED, MEASURE) | hardware |
| `FlightScript` | `experiments/flight_scripts/fly_hover_goto_land.py`: arm, take off 1.0 m in 2.5 s, hover, go_to, land in 3 s; logs the four blocks at 100 Hz and saves the flight; Ctrl-C lands | implemented |

`CrazyflieFirmware` is composed of `stabilizer : Stabilizer`, `controller : ControllerPID`, `power : PowerDistribution`, `hl : HLCommander`, `planner : Planner`, `supervisor : Supervisor`, `log : LogSubsystem` and `param : ParamSubsystem`. The on-board Kalman estimator (`OnboardEstimator`, part of the firmware) produces `stateEstimate.*`; it is not replicated in the simulator, which uses the truth plus noise (UNVERIFIED real error).

### 3.5 Core blocks

| Block | Role | Code | Status |
|---|---|---|---|
| `ModelConfig` | every parameter with its source; a calibrated drone is another config file | `configs/cf21bl_swingtwin.yaml`, `twin_core/models/params.py` (`load_config`) | implemented |
| `FlightDynamicsModel` | discipline 1: 3-D rigid body with rotors, motor lag, body drag, hook offset; taut / slack cable; floor contact | `twin_core/models/dynamics.py` (`CoupledDynamics`, 23 states, RK4 at 1 kHz), `twin_core/models/hybrid.py` (`HybridDynamics`), `twin_core/models/contact.py`, `twin_core/models/actuators.py` (`EscMotorModel`) | implemented |
| `CablePendulumModel` | discipline 2: the pendulum on a moving pivot (nonlinear, for co-simulation) and its small-angle form used by the twin | `twin_core/models/pendulum.py` (`PivotPendulum`, `SwingModel`) | implemented |
| `SensorModels` | IMU through the firmware filters, DShot rpm quantisation, estimator noise, noise presets | `twin_core/sensors/models.py` | implemented |
| `FirmwareReplica` | Python translation of firmware 2026.08: PID cascade, mixer, battery compensation and cap, HL commander and planner, supervisor, stabilizer order | `twin_core/firmware/` (`controller_pid.py`, `power_distribution.py`, `planner.py`, `hl_commander.py`, `supervisor.py`, `stabilizer.py`, `constants.py`) | implemented; uploaded trajectories in development (decision agent) |
| `Simulator` | the virtual asset: Step 2 simulator (starts in hover) and the full flight from the floor; recorder | `twin_core/sim/simulator.py` (`FlightSimulator`), `twin_core/sim/crazyflie.py` (`CrazyflieSim`), `twin_core/sim/recorder.py` | implemented |
| `CflibFacade` (part of Simulator) | cflib 0.1.34 signatures over the simulator, so one script flies `sim://` and `radio://` | `twin_core/sim/cflib_facade.py` | implemented |
| `ManoeuvreDesigner` | identification protocols and their robust design under noise | `twin_core/protocol.py`, `twin_core/virtual_lab.py` | implemented |
| `FlightStorage` | one folder per flight (Parquet per block, `meta.json`, `truth.parquet` in sim only) | `twin_core/io_flight.py` | implemented |
| `Identification` | composite: `windows : WindowDetector`, `mass : MassIdentifier`, `swing : SwingIdentifier`, `smoother : OfflineSwingSmoother`; `identify_flight` runs them in order | `twin_core/identification/pipeline.py`; Monte Carlo in `twin_core/identification/validation.py` | implemented (after the flight) |
| `WindowDetector` | the steady-hover window and the swing-analysis span of a free flight | `twin_core/identification/windows.py` | implemented |
| `MassIdentifier` | thrust calibration and calibrated-ratio payload mass with block bootstrap (CB-06 to CB-08) | `twin_core/identification/mass.py` | implemented |
| `SwingIdentifier` | prediction-error fit of L, b, biases and noise by maximum likelihood; Hessian with AR(1) inflation (CB-09, CB-10) | `twin_core/identification/swing.py` (`SwingIdentifier`) | implemented |
| `OfflineSwingSmoother` | 2-state Kalman filter per axis and RTS smoother: the hidden swing angle with its sigma | `twin_core/identification/swing.py` (`kalman_filter`, `rts_smoother`) | implemented |
| `LiveSwingEstimator` | M4: the identification's Kalman filter run row by row during flight, with online block alignment, an NIS monitor and latency statistics | `twin_core/estimation/live_swing.py` (`LiveSwingEstimator`, `BlockAligner`, `NisMonitor`, `LatencyStats`) | in development (live-twin agent; tests in `tests/test_live_estimator.py`) |
| `Surrogate` | M3 / Assignment 2: fast forecast of peak swing and delivery time, one surrogate per shaper, out-of-domain samples flagged | `twin_core/surrogate/forecaster.py` (`SurrogateForecaster`), `twin_core/surrogate/domain.py` (`in_domain`) | in development (surrogate agent; tests in `tests/test_surrogate.py`, `tests/test_surrogate_trained.py`) |
| `DecisionLayer` | composite: `metrics : ScoringMetrics`, `shaper : InputShaper`, `forecaster : Forecaster`, `goNoGo : GoNoGoEvaluator`, `optimizer : RouteOptimizer`, `uploader : TrajectoryUploader`, `guard : SwingGuard` | `twin_core/decision/` | contract implemented; the rest in development |
| `ScoringMetrics` | peak swing and delivery time (10 cm, 2 deg) (CB-15) | `twin_core/decision/metrics.py` | implemented |
| `InputShaper` | ZV / ZVD impulses and the shaped reference (CB-11, CB-12); the design mode from the free-support formula, the closed-loop model, or a ruler (baseline) | `twin_core/decision/routes.py` (`shaper_impulses`, `RouteSpec`); `twin_core/decision/shaping.py` (`design_shaper`) | impulses implemented; design modes in development |
| `Forecaster` | protocol: (route, belief) to a forecast; the exact version flies every belief sample on the closed-loop model | `twin_core/decision/api.py` (`Forecaster`, `PayloadBelief`, `SwingForecast`), `twin_core/decision/simulate.py` (`simulate_outcome`), `twin_core/decision/forecast.py` (`SimulationForecaster`) | contract and single-run simulation implemented; forecasters in development |
| `GoNoGoEvaluator` | CB-13: thrust margin and the swing chance constraint | `twin_core/decision/decide.py` (`thrust_margin`, `decide`) | in development (decision agent; tests in `tests/test_decision_decide.py`) |
| `RouteOptimizer` | CB-14 over durations x shapers, common random numbers across candidates | `twin_core/decision/decide.py` (`decide`) | in development (decision agent) |
| `TrajectoryUploader` | the chosen route as Poly4D pieces, written to the 4096 B trajectory memory, defined and started | `twin_core/decision/routes.py` (`RouteSpec.poly4d_pieces`), `twin_core/decision/execute.py` (`fly_route_in_crazyflie`) | pieces implemented; upload in development (decision agent; tests in `tests/test_decision_return_arrow.py`) |
| `SwingGuard` | REQ-DEC-03: acts only during a move when the swing estimate exceeds the limit; default action slows the move (same target, longer duration), hold optional; measures the ambient hover swing and refuses limits below it; at most 2 actions per move, 3 s cooldown | `swingsim/live.py` (`SwingGuard`, `LiveTwin._check_guard`) | implemented; verified in simulation (`tests/test_live_swingsim.py`, `experiments/guard_policy_study.py`); NIS trigger planned |
| `TimeSeriesStore` | M2: MQTT broker into InfluxDB | - | planned, not started |

`Identification` owns the digital state D_t as two value properties: `belief : PayloadBelief` and `calibration : ThrustCalibration` (item types of Sec. 3.7). PAR-1 binds to `belief`.

Value properties of the Core blocks:

| Block | Value property | Value | Source |
|---|---|---|---|
| WindowDetector | settle, minHover, maxHover, afterMove | 6 s, 4 s, 10 s, 3 s | `detect_windows` defaults in `twin_core/identification/windows.py` |
| WindowDetector | vMax, zBand, smoothing | 0.10 m/s, 0.04 m (span 0.08 m), 2 s | same |
| MassIdentifier | bootstrap block, resamples | 100 samples (1 s), 2000 | `twin_core/identification/mass.py` |
| MassIdentifier | scale uncertainty sigma_mq | 1e-5 kg (0.01 g) | `swingsim/twin.py` (`SCALE_STD_KG`) |
| SwingIdentifier | sample rate, initial length grid | 100 Hz; 25 values from 0.08 to 1.0 m | `twin_core/identification/swing.py` |
| TwinHookup (in gcs) | calibration hover | 1.0 m for 18 s, no payload | `swingsim/twin.py` (`CAL_HEIGHT`, `CAL_HOVER_S`) |
| DecisionLayer | theta_lim, a_max, n_min, confidence | 15 deg, 2 m/s^2, 1.5, 0.95 | proposal Eq. gonogo (to confirm in P0) |
| DecisionLayer | prediction interval | 90 % | proposal budgets table |
| ScoringMetrics | position and swing tolerance | 0.10 m, 2 deg | `twin_core/decision/metrics.py` |
| InputShaper | shapers, max pieces, polynomial degree | none / ZV / ZVD; 31; 7 | `twin_core/decision/routes.py` |
| Forecaster (exact) | lead, settle hold | 0.5 s, 6.0 s | `twin_core/decision/simulate.py` |
| Surrogate (domain, in development) | m_p, L, b, distance, T_m; shaped routes also the frequency ratio and the design damping ratio | 5-15 g, 0.15-0.40 m, 0-0.5 1/s, 0.3-1.5 m, 1.0-3.5 s; 0.8-1.2; 0-0.06 | `twin_core/surrogate/domain.py` |
| LiveSwingEstimator (in development) | update rate; alignment latency; guard limit | 100 Hz; 4-6 ms; 15 deg | live-twin agent's plan, WORKLOG Step 6 |

### 3.6 User blocks

| Block | Content | Status |
|---|---|---|
| `SwingSimGroundStation` | `python -m swingsim`, then http://localhost:8765. Composed of `session : SimSession` (`swingsim/session.py`: runner thread paced to the wall clock, command validation, recording, telemetry), `server : SwingSimServer` (`swingsim/server.py`: HTTP and the WebSocket `/ws` on one port), `frontEnd : WebFrontEnd` (`swingsim/static/`, three.js 0.170.0 vendored) and `twinHookup : TwinHookup` (`swingsim/twin.py`: calibration hover, "Identify last flight" in a worker process). Values: telemetry 50 Hz carrying every 100 Hz log row; speeds 0.25, 0.5, 1, 2, 4x; take-off default 1.0 m in 2.5 s; hold 1.0 s; land default max(3 s, 4 s per metre) | implemented |
| `OperatorConsole` | GO/NO-GO with reason and forecast, live swing +/- 2 sigma, guard alerts, decision log | in development (decision and live-twin agents, in the SwingSim UI) |
| `Dashboard` | Grafana on the time-series store: monitoring only, not the twin (Module 01b) | planned (M2) |
| `Operator` (actor) | flies from the ground station; confirms GO; emergency stop | - |

### 3.7 Interface blocks and item types (package `02_Structure/Interfaces`)

| Element | Kind | Contents (flow properties or attributes) | Source |
|---|---|---|---|
| `ImuBlock` | item (signal) | acc.x, acc.y, acc.z : float [g, body, gravity included]; gyro.x, gyro.y, gyro.z : float [deg/s]; 24 B | `twin_core/sensors/log_schema.py` (`BLOCKS`) |
| `MotBlock` | item | motor.m1_rpm..m4_rpm : uint16 [rpm, 65535 invalid]; pm.vbat : float [V]; 12 B | same |
| `AttBlock` | item | stateEstimate.qx, qy, qz, qw : float [-]; 16 B | same |
| `KinBlock` | item | stateEstimate.x, y, z : float [m]; vx, vy, vz : float [m/s]; 24 B | same |
| `LogPort` | «interfaceBlock» | out imu : ImuBlock, out mot : MotBlock, out att : AttBlock, out kin : KinBlock, out t_cf_ms : Integer [ms] | - |
| `HLCommandPort` | «interfaceBlock» | in takeoff2(height m, duration s), in land2(height m, duration s), in go_to2(x, y, z m, yaw rad, duration s, relative, linear), in stop, in upload_trajectory(pieces) [in development], in start_trajectory [in development]; out return code (0 or EBUSY) | `hl_commander_facts.md` S2 |
| `SupervisorPort` | «interfaceBlock» | in arming request (CMD_ARM_SYSTEM), in emergency stop (CMD_EMERGENCY_STOP), in crash recovery; out supervisor.info bitfield | same, S4 |
| `ParamPort` | «interfaceBlock» | in/out (name, value), e.g. posCtlPid.xVelMax [m/s] | `twin_core/sim/cflib_facade.py` |
| `CableAttachment` | «interfaceBlock» (physical) | out hookAcceleration [m/s^2], out hookVelocity [m/s]; in cableForce [N] | `twin_core/models/pendulum.py` |
| `PayloadBelief` | item | mass, mass_std [kg]; length, length_std [m]; damping, damping_std [1/s] | `twin_core/decision/api.py` |
| `ThrustCalibration` | item | thrust_mean, thrust_mean_std [N]; vehicle_mass, vehicle_mass_std [kg]; g_eff [m/s^2]; kappa [-] | `twin_core/identification/mass.py` |
| `SwingEstimate` | item | theta and rate per axis [rad, rad/s] with covariance; NIS flag [bool] | live-twin plan (in development) |
| `SwingForecast` | item | peak_swing_deg [deg] and delivery_time_s [s] per belief sample; peak_accel_mps2 [m/s^2] | `twin_core/decision/api.py` |
| `RouteSpec` | item | start, goal [m]; duration [s]; shaper; omega_n [rad/s]; zeta [-]; yaw [rad] | `twin_core/decision/routes.py` |
| `Poly4dPiece` | item | duration [s]; 8 coefficients each for x, y, z, yaw | `twin_core/decision/routes.py` |
| `GoNoGoDecision` | item | go : Boolean; route : RouteSpec; reason : String | in development |
| `TelemetryMessage` | item | `swingsim.telemetry/1` JSON: phase, supervisor, planner, motors, swing, twin, log_rows, ... | `docs/telemetry_schema.md` |

**Value types** (package `02_Structure/ValueTypes`; in Cameo use the SI/ISO 80000 value types of the model library where they exist): mass [kg], length [m], time [s], frequency [Hz], angle [rad] and [deg], angularVelocity [rad/s], angularRate [deg/s], acceleration [m/s^2], specificForce [g], force [N], torque [N m], inertia [kg m^2], voltage [V], rotorSpeed [rpm] and [rad/s], dampingRate [1/s], pivotDamping [N m s], linearDrag [kg/s], quadraticDrag [kg/m], pwmRatio [0-65535], probability [0-1].

---

## 4. Internal structure (IBD-1)

Diagram: `docs/sysml/diagrams/03_ibd_swingtwin.puml`. Context: `SwingTwinSystem`. Parts: `ome`, `dcdc`, `core`, `user` and their nested parts, plus `operator` from the context.

### 4.1 Ports

| Owner | Port | Type | Direction | Conveys |
|---|---|---|---|---|
| vehicle (Crazyflie21Brushless) | pHook | CableAttachment | inout | physical: hook motion out, cable force in |
| string (CableString) | pTop, pBottom | CableAttachment (conjugated at pTop) | inout | the cable force along the string |
| bead | pString | CableAttachment | inout | physical |
| vehicle | pBody | (physical) | out | specific force and body rates sensed by the IMU; rotor speed sensed by the ESCs |
| firmware | pLog | LogPort | out | the four log blocks, 100 Hz |
| firmware | pHL | HLCommandPort | in | high-level commands |
| firmware | pSup | SupervisorPort | in | arming, emergency stop |
| firmware | pParam | ParamPort | in | run-time parameters |
| radio | pRF | (radio link) | inout | CRTP packets, 2.4 GHz |
| bridge | pLogOut | LogPort | out | rows with t_cf_ms to the core |
| bridge | pCmdIn | ~HLCommandPort, ~SupervisorPort, ~ParamPort | in | commands from the core and the user |
| core | pRows | ~LogPort | in | log rows |
| core | pCmd | HLCommandPort | out | the return arrow |
| core | pUser | TelemetryMessage, GoNoGoDecision | out | telemetry and decisions to the user |
| user (gcs) | pOperator | (UI) | inout | operator commands and displays |

### 4.2 Item flows (the interface table)

Direction: phys -> virt (teal, data up), internal (inside the core), virt -> phys (orange, the return arrow). Rates are the rates implemented today unless marked.

| ID | Item | From -> To | Dir. | Units | Rate | Firmware name / API | Notes | Status |
|---|---|---|---|---|---|---|---|---|
| IF-01 | specific force | imu -> firmware -> bridge -> core | phys -> virt | g (body, gravity included) | 100 Hz (1 kHz sensor, 30 Hz low-pass) | `acc.x`, `acc.y`, `acc.z` (imu block) | the main swing signature, about 0.43 m/s^2 at 10 deg | implemented (sim) |
| IF-02 | body rates | imu -> ... -> core | phys -> virt | deg/s | 100 Hz (80 Hz low-pass) | `gyro.x`, `gyro.y`, `gyro.z` (imu) | pitch/roll response to the cable force | implemented (sim) |
| IF-03 | rotor speeds | esc -> firmware -> ... -> core | phys -> virt | rpm (mechanical) | 100 Hz (about 1 kHz at the ESC) | `motor.m1_rpm` .. `motor.m4_rpm` (mot) | firmware >= 2026.08; 65535 = invalid, dropped, never averaged | implemented (sim) |
| IF-04 | battery voltage | firmware -> ... -> core | phys -> virt | V | 100 Hz (in the mot block; the proposal planned 10 Hz) | `pm.vbat` (mot) | thrust margin shrinks as it sags; constant in sim | implemented (sim) |
| IF-05 | attitude | on-board estimator -> ... -> core | phys -> virt | - (unit quaternion, body to world) | 100 Hz | `stateEstimate.qx` .. `qw` (att) | never the legacy Euler pitch | implemented (sim) |
| IF-06 | position | on-board estimator -> ... -> core | phys -> virt | m | 100 Hz | `stateEstimate.x`, `y`, `z` (kin) | Loco + IMU, +/-10 cm class: navigation only | implemented (sim) |
| IF-07 | velocity | on-board estimator -> ... -> core | phys -> virt | m/s | 100 Hz | `stateEstimate.vx`, `vy`, `vz` (kin) | input of the swing model (drag term) | implemented (sim) |
| IF-08 | Crazyflie time stamp | firmware -> core | phys -> virt | ms since boot (24-bit in the packet) | per packet | log packet header, `t_cf_ms` | unwrapped on the ground; gaps mark dropped packets | implemented (sim) |
| IF-09 | supervisor status | firmware -> bridge -> user | phys -> virt | bitfield | on request / 50 Hz in SwingSim | `supervisor.info` | can-arm, armed, can-fly, is-flying, tumbled, locked, crashed, HL active | implemented (sim) |
| IF-10 | command reply | firmware -> bridge -> user | phys -> virt | return code | per command | packet reply data[3] | EBUSY before arming; shown to the operator | implemented (sim) |
| IF-11 | flight record | bridge / gcs -> storage | internal | Parquet + JSON | per flight | `twin_core/io_flight.py` | blocks, URI, config, commands with t_cf_ms, windows | implemented |
| IF-12 | thrust calibration | identification -> identification | internal | N, kg, - | per vehicle | `calibration.json` (`ThrustCalibration`) | the vehicle's individualisation | implemented |
| IF-13 | payload belief | identification -> decision, surrogate, liveEstimator | internal | kg, m, 1/s (with sigma) | per pick-up | `identification.json` -> `PayloadBelief` | m_p, L_eff, b with 1-sigma | implemented (after the flight) |
| IF-14 | live swing estimate | liveEstimator -> guard, gcs | internal | rad, rad/s, covariance | 100 Hz | telemetry `twin_live` | the covariance is not optional | in development |
| IF-15 | NIS flag | liveEstimator -> guard, gcs | internal | bool | windowed (proposal: 1 Hz) | - | outside chi-square bounds: trust nothing downstream | in development |
| IF-16 | swing forecast | forecaster / surrogate -> goNoGo, optimizer | internal | deg, s | per decision (proposal: 1 Hz in flight) | `SwingForecast` | samples over the belief: 90 % PI | contract implemented |
| IF-17 | chosen route | optimizer -> uploader | internal | m, s, rad/s | per delivery | `RouteSpec` | duration, shaper, design mode | contract implemented |
| IF-18 | telemetry | gcs server -> front end and live consumers | internal | JSON | 50 Hz, every 100 Hz row included | `swingsim.telemetry/1` | truth fields exist only in simulation | implemented |
| IF-19 | arming / disarming | core or gcs -> firmware | virt -> phys | - | event | `supervisor.send_arming_request` (CMD_ARM_SYSTEM) | accepted only in "pre-flight checks passed" | implemented (sim) |
| IF-20 | take-off | gcs -> firmware | virt -> phys | m, s | event | `high_level_commander.takeoff` (takeoff2) | only from planner IDLE | implemented (sim) |
| IF-21 | go_to set-point | decision or gcs -> firmware | virt -> phys | m, rad, s | on demand | `high_level_commander.go_to` (go_to2) | inside the flight volume; logged | implemented (sim) |
| IF-22 | uploaded trajectory | uploader -> firmware | virt -> phys | m, s (Poly4D, degree 7) | per delivery | upload + start trajectory | <= 31 pieces in 4096 B | pieces implemented; upload in development |
| IF-23 | speed-limit parameter | decision -> firmware | virt -> phys | m/s | on change | `posCtlPid.xVelMax`, `yVelMax` | the conservative baseline of the trade study | implemented (sim param) |
| IF-24 | hold | guard or gcs -> firmware | virt -> phys | - | event | go_to(current position estimate, current yaw, 1 s) | never `stop()`, which cuts the motors | implemented (manual); automatic in development |
| IF-25 | land | gcs or decision -> firmware | virt -> phys | m, s | event | `high_level_commander.land` (land2) | duration >= max(3 s, 4 s per metre) | implemented (sim) |
| IF-26 | emergency stop | operator -> gcs -> firmware | virt -> phys | - | event | `supervisor.send_emergency_stop` | latched: LOCKED until reboot | implemented (sim) |
| IF-27 | GO/NO-GO and reason | decision -> console | virt -> user | - | per delivery | `GoNoGoDecision` | thrust margin or swing risk; logged | in development |
| IF-28 | re-calibrate / re-identify request | operator -> twin | user -> virt | - | event | SwingSim `calibration_hover`, `identify` | a human action, still an interface (Module 01b) | implemented |

### 4.3 Discipline interface: flight dynamics and the cable pendulum

The two discipline models of the course requirement (M3) meet at the hook. This is a connector between `flightDynamics.pHook` and `pendulum.pHook`, typed by `CableAttachment`.

| ID | Item | Direction | Units | Equation / code |
|---|---|---|---|---|
| IF-30 | hook acceleration a_a (world frame, 3-vector) | flight dynamics -> pendulum | m/s^2 | a_a = a_q + R (w_dot x r_a + w x (w x r_a)) for a hook at r_a below the CoM; `PivotPendulum.derivatives(state, a_pivot, v_pivot)` |
| IF-31 | hook velocity v_a | flight dynamics -> pendulum | m/s | needed for the bead's aerodynamic drag |
| IF-32 | cable force on the vehicle F = T s - F_damp | pendulum -> flight dynamics | N (world) | enters m_q a_q and, through r_a x R^T F, the attitude (CB-03) |
| IF-33 | tension T | pendulum -> both | N | validity flag: the taut-cable model holds only while T > 0 (REQ-INT-02) |

Exchange rate: every solver step (1 kHz RK4). In the monolithic model `CoupledDynamics` the tension is solved in closed form from the length constraint; the partitioned co-simulation (`PivotPendulum` fed with the hook acceleration) converges to it at first order in the exchange step (`tests/test_pendulum.py::test_partitioned_pendulum_converges_to_the_monolithic_model`).

### 4.4 Differences from the proposal's interface table (accuracy notes)

1. `pm.vbat` is logged at 100 Hz inside the `mot` block, not at 10 Hz (`twin_core/sensors/log_schema.py`).
2. The proposal's "controller mass parameter" row (`ctrlMel.mass` / `ctrlLee.mass`) does not apply: the default PID controller does not use the mass (firmware_facts Q1.2), and the simulator accepts only the PID controller (`tests/test_cflib_facade.py::test_params_round_trip_and_velocity_limit_is_effective`). It is kept out of IBD-1.
3. The broker, database and dashboard rows (MQTT, InfluxDB, Grafana) are not built (REQ-DAT-04). Telemetry flows over the SwingSim WebSocket and flights are stored as Parquet folders.
4. A payload configuration ID does not exist yet. Each flight's `meta.json` records the configuration file and, for the flight script, the radio URI (open item, Sec. 9).
5. The live estimator is the linear per-axis Kalman filter of the identification, not the UKF of the proposal's Eq. (ukfstate).
6. SwingSim's ground station flies the virtual drone only. On the real drone the path today is the flight script (cflib) writing a flight folder; there is no live link yet from the radio bridge into the ground station or the live estimator (open item, Sec. 9).

---

## 5. Behaviour

### 5.1 SM-1: flight phases and the supervisor

Diagram: `docs/sysml/diagrams/04_stm_flight_phases.puml`. Owner: the vehicle's `Supervisor` together with the `Planner`. The phases are the ones the code reports (`CrazyflieSim.phase()` in `twin_core/sim/crazyflie.py`); each combines a firmware supervisor state with the planner state. Sources: `docs/hl_commander_facts.md` (S1, S2, S4) and `twin_core/firmware/supervisor.py` (`TRANSITIONS`, a replica of the firmware's tables).

| Phase | Supervisor state(s) | Planner | Motors |
|---|---|---|---|
| DISARMED | not initialised, pre-flight checks not passed / passed, reset | IDLE | stopped (ratio 0) |
| ARMING | arming | IDLE | spinning up to idle |
| ARMED | ready to fly | IDLE | idle thrust 7000 (1000-3500 rpm) |
| FLYING | flying | FLYING (take-off, go_to, hold, trajectory) | controlled |
| LANDING | flying | LANDING | controlled |
| MOTORS IDLE | flying (2 s is-flying hysteresis) | IDLE (land finished, or stop) | idle thrust; an airborne drone falls |
| LANDED | landed | IDLE | idle thrust; can take off again |
| LEVEL OUT | warning, level out | any | levelled, altitude held |
| LOCKED | exception free fall, locked | - | stopped; reboot required |
| CRASHED | crashed | - | stopped |

| # | From -> To | Trigger [guard] / effect | Source | Test |
|---|---|---|---|---|
| T1 | initial -> DISARMED | boot / pre-flight checks pass after two 25 Hz updates | supervisor.c, SM tables | `tests/test_supervisor.py::test_boots_into_preflight_checks_passed_and_arms_only_from_there` |
| T2 | DISARMED -> ARMING | arming request (CMD_ARM_SYSTEM) [pre-flight checks passed and not tumbled] | crtp_supervisor.c L158-169 | same |
| T3 | ARMING -> ARMED | [all four rpm in 1000-3500 for 200 ms] | supervisor.c L208-229 | `tests/test_supervisor.py::test_rpm_check_passes_after_200_ms_in_range` |
| T4 | ARMING -> DISARMED | [tumbled or spin-up timeout > 2 s] or disarm | supervisor.c L531-535 | `tests/test_supervisor.py::test_spinup_timeout_disarms_when_rpm_out_of_range` |
| T5 | ARMED -> DISARMED | [ready to fly for 30 s without flying] or disarm or tumbled | supervisor.c L174-181 | `tests/test_supervisor.py::test_preflight_timeout_disarms_an_idle_armed_drone` |
| T6 | ARMED -> FLYING | takeoff2(h, T) [planner IDLE] / plan a 7th-order vertical move; any motor above idle -> is-flying | planner.c L154-167; supervisor.c L278-301 | `tests/test_crazyflie_sim.py::test_takeoff_and_go_to_reach_their_targets` |
| T7 | FLYING -> FLYING | go_to2, hold = go_to(current estimate), uploaded trajectory [in development] / replan from the current setpoint (position, velocity, acceleration) | planner.c L184-223 | `tests/test_hl_commander.py::test_go_to_replans_from_the_current_setpoint_smoothly` |
| T8 | FLYING -> LANDING | land2(h, T) [planner not LANDING] | planner.c L169-182 | `tests/test_hl_commander.py::test_land_goes_idle_when_finished_and_is_not_restartable_while_landing` |
| T9 | LANDING -> MOTORS IDLE | [land plan finished] / planner IDLE, null setpoint, motors to idle thrust 7000 | planner.c L114-117; HL L363-369 | `tests/test_crazyflie_sim.py::test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms` |
| T10 | FLYING -> MOTORS IDLE | stop() / null setpoint: the drone falls (never used as a hold) | HL L630-639 | `tests/test_crazyflie_sim.py::test_stop_cuts_motors_but_hold_hovers_in_place` |
| T11 | MOTORS IDLE -> LANDED | [no motor above idle for 2 s] | supervisor.c L56, L278-301 | `tests/test_supervisor.py::test_flying_landed_and_auto_disarm_timeline` |
| T12 | MOTORS IDLE -> FLYING | takeoff2 or go_to [planner IDLE] | planner.c L154-167; HL L641-701 | - |
| T13 | LANDED -> FLYING | takeoff2 [within the 3 s landing timeout] | SM L246-274 | `tests/test_supervisor.py::test_flying_landed_and_auto_disarm_timeline` |
| T14 | LANDED -> DISARMED | [3 s landing timeout] or disarm / reset: disarm, motors stop | supervisor.c L183-190, L443-449 | same, and the 2 s + 3 s timeline in `tests/test_crazyflie_sim.py::test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms` |
| T15 | FLYING -> LEVEL OUT | [setpoint older than 0.5 s] (commander watchdog) | supervisor.c L481-487 | `tests/test_supervisor.py::test_commander_watchdog_levels_out_then_cuts_the_motors` |
| T16 | LEVEL OUT -> FLYING | [fresh setpoint] | SM tables | - |
| T17 | LEVEL OUT -> LOCKED | [setpoint older than 2 s, tumbled or emergency stop] / free fall, then locked | supervisor.c L625-635 | `tests/test_supervisor.py::test_commander_watchdog_levels_out_then_cuts_the_motors` |
| T18 | ARMED, FLYING, LANDING, MOTORS IDLE -> LOCKED | emergency stop (latched), or motors not responding (rpm non-zero and < 500 for 200 ms) / motors off | crtp_supervisor.c L150-152; supervisor.c L231-259 | `tests/test_crazyflie_sim.py::test_emergency_stop_drops_the_drone_and_locks`, `tests/test_supervisor.py::test_emergency_stop_locks_until_reboot` |
| T19 | FLYING -> CRASHED | [tumbled: acc.z < 0.5 g for > 1 s, or < -0.2 g for > 0.1 s; free fall below 0.1 g resets the timer] / motors off | supervisor.c L311-359 | `tests/test_supervisor.py::test_tumble_in_flight_crashes_and_recovery_needs_level`, `tests/test_supervisor.py::test_free_fall_is_not_a_tumble` |
| T20 | CRASHED -> DISARMED | crash recovery (CMD_RECOVER_SYSTEM) [not tumbled] | SM L316-334 | `tests/test_supervisor.py::test_tumble_in_flight_crashes_and_recovery_needs_level` |
| T21 | CRASHED -> LOCKED | emergency stop | SM L316-334 | - |
| T22 | FLYING -> DISARMED | disarm in flight / reset, motors stop | SM L217-225 | `tests/test_supervisor.py::test_disarm_in_flight_stops_the_motors` |
| T23 | LOCKED -> DISARMED | reboot (power cycle; SwingSim `reset`) | - | `tests/test_swingsim.py::test_reset_reboots_on_the_floor` |

Notes:
- While the supervisor does not allow flight, the high-level commander is blocked and every command returns EBUSY (`tests/test_hl_commander.py::test_blocked_commander_rejects_commands_and_stops_a_running_plan`, `tests/test_crazyflie_sim.py::test_commands_need_arming_and_arming_spins_motors_to_idle`).
- In LANDED the firmware's transition table has no emergency-stop row, so an emergency stop takes effect after the reset (hl_commander_facts S4).
- Timeline after a landing (hl_commander_facts S2): planner idle immediately, LANDED 2 s later, DISARMED 3 s after that.

### 5.2 SM-2: twin lifecycle

Diagram: `docs/sysml/diagrams/05_stm_twin_lifecycle.puml`. Owner: `TwinCore`. It realises the synchronisation budget "re-identified at every pick-up and on NIS alarm".

| State | Do-activity | Code | Status |
|---|---|---|---|
| Configured | vehicle config loaded (MEASURE values from P0) | `twin_core/models/params.py` (`load_config`) | implemented |
| Calibrating | no-payload hover at 1.0 m for 18 s, detect the window, compute kappa | `swingsim/twin.py` (calibration hover), `twin_core/identification/mass.py` (`calibrate_thrust`) | implemented |
| Calibrated / AwaitingPayload | thrust calibration stored (`calibration.json`); payload attached on the ground, disarmed | `swingsim/twin.py` | implemented |
| Identifying | pick-up hover: settle >= 6 s, a >= 4 s window, optional nudge; then mass, L, b and the swing with uncertainty | `twin_core/identification/windows.py`, `twin_core/identification/pipeline.py` | implemented after the flight ("Identify last flight"); in-flight identification planned |
| Identified | belief D_t = PayloadBelief | `twin_core/decision/api.py` (`PayloadBelief.from_identification`) | implemented |
| Deciding | forecast candidate routes; GO/NO-GO; pi* | decision agent | in development |
| NoGo | refuse, report the reason, land | decision agent | in development |
| Delivering | follow the route with live monitoring at 100 Hz | live-twin and decision agents | in development |
| Delivering::FollowingRoute | uploaded (shaped) trajectory or go_to | decision agent | in development |
| Delivering::Holding | hold = go_to(current estimate) | `twin_core/sim/crazyflie.py` (`CrazyflieSim.hold`) | manual hold implemented; automatic guard in development |
| Landing / Delivered | land2(0, max(3 s, 4 s/m)); the flight is recorded | `swingsim/session.py` | implemented |

| From -> To | Trigger [guard] / effect | Status |
|---|---|---|
| initial -> Configured | load the config | implemented |
| Configured -> Calibrating | operator: "Calibration hover" [on the ground, disarmed] | implemented |
| Calibrating -> Calibrated | [hover window found] / kappa = m_q g / mean(sum F); store `calibration.json` | implemented |
| Calibrating -> Configured | [no hover window] / report the reason | implemented |
| Calibrated -> AwaitingPayload | payload attached [on the ground, disarmed] | implemented |
| AwaitingPayload -> Identifying | take-off with the payload | implemented |
| Identifying -> Identified | [window found and the fit converged] / PayloadBelief | implemented (after the flight) |
| Identifying -> AwaitingPayload | [no hover window, or the fit failed] / report the reason | implemented |
| Identified -> Deciding | delivery requested (goal) | in development |
| Deciding -> NoGo | [thrust margin fails, or no admissible route] / log the reason | in development |
| Deciding -> Delivering | [GO] / upload pi* (or a go_to sequence) | in development |
| FollowingRoute -> Holding | [abs(theta_hat) + 2 sigma > theta_lim] or [NIS test fails] / hold, alert | in development |
| Holding -> FollowingRoute | [swing back below the limit] / resume (operator or decision) | in development |
| Delivering -> Identifying | [NIS test fails] / re-identify | planned |
| Delivering -> Landing | [at the goal and settled] / land | implemented (manual land) |
| NoGo -> AwaitingPayload | payload changed on the ground | in development |
| Landing -> AwaitingPayload | [LANDED] / next pick-up: re-identify (each payload is a new individual) | implemented (manual) |

### 5.3 ACT-1: the twin loop (assimilate -> predict -> decide -> act)

Diagram: `docs/sysml/diagrams/06_act_twin_loop.puml`. The loop of Module 01a, with the actions mapped to the code. Swimlanes (partitions): DCDC, Core (Assimilate, Predict, Decide, Act), User.

| # | Action | Partition | Code | Status |
|---|---|---|---|---|
| A1 | sample the sensors (1 kHz), filter, estimate the state | DCDC | firmware (replica: `twin_core/sensors/models.py`, `twin_core/firmware/`) | implemented (sim) |
| A2 | send the four log blocks at 100 Hz | DCDC | `LogConfig` in the flight script; `swingsim/session.py` log tap | implemented |
| A3 | convert to SI | Assimilate | `twin_core/sensors/log_schema.py` (`to_si`) | implemented |
| A4 | align the blocks on the Crazyflie clock | Assimilate | `twin_core/sensors/log_schema.py` (`merge_blocks`); live alignment in development | implemented offline |
| A5 | find the hover window [pick-up] | Assimilate | `twin_core/identification/windows.py` (`detect_windows`) | implemented |
| A6 | identify the payload mass | Assimilate | `twin_core/identification/mass.py` (`estimate_payload_mass`) | implemented |
| A7 | identify L, b; reconstruct the swing | Assimilate | `twin_core/identification/swing.py` (`SwingIdentifier`), `twin_core/identification/pipeline.py` (`identify_flight`) | implemented |
| A8 | update the live swing estimate and the NIS [in flight] | Assimilate | `twin_core/estimation/live_swing.py` (`LiveSwingEstimator`) | in development |
| A9 | sample the belief | Predict | `twin_core/decision/api.py` (`PayloadBelief.sample`) | implemented |
| A10 | forecast each candidate route | Predict | exact: `twin_core/decision/forecast.py` (`SimulationForecaster`); fast: `twin_core/surrogate/forecaster.py` (`SurrogateForecaster`) | in development (`simulate_outcome` implemented) |
| A11 | peak-swing interval and delivery time | Predict | `twin_core/decision/api.py` (`SwingForecast`) | implemented |
| A12 | thrust-margin check (CB-13 first part) | Decide | `twin_core/decision/decide.py` (`thrust_margin`) | in development |
| A13 | admissible routes: Pr(theta_max <= 15 deg) >= 0.95 and abs(a_cmd) <= 2 m/s^2 | Decide | `twin_core/decision/decide.py` (`decide`) | in development |
| A14 | choose pi* = argmin E[t_del] (CB-14) | Decide | `twin_core/decision/decide.py` (`decide`) | in development |
| A15 | swing guard during a move: abs(theta_hat) + 2 sigma > theta_lim (NIS trigger planned) -> slow the move down | Decide | `swingsim/live.py` | implemented (simulation) |
| A16 | upload and start the trajectory, or send go_to | Act | `twin_core/decision/routes.py` (`RouteSpec.poly4d_pieces`); `twin_core/decision/execute.py` (`fly_route_in_crazyflie`) | pieces implemented; upload in development |
| A17 | hold (go_to the current estimate) | Act | `twin_core/sim/crazyflie.py` (`CrazyflieSim.hold`) | implemented |
| A18 | land, or refuse a NO-GO payload | Act | land implemented; refusal in development | partly |
| A19 | log the decision and the command | Act | `twin_core/sim/recorder.py`, `twin_core/io_flight.py` | implemented (reason in development) |
| A20 | show the decision; confirm GO; emergency stop at any time | User | `swingsim/static/` | implemented (decision display in development) |

Object flows: `LogRows` (A2 -> A3), `PayloadBelief` (A7 -> A9), `SwingEstimate` (A8 -> A15), `SwingForecast` (A11 -> A13), `RouteSpec` (A14 -> A16), commands (A16-A18 -> DCDC). The digital state D_t is carried from one iteration to the next. An interruptible region around the loop is left by the operator's emergency stop (-> SM-1 LOCKED).

### 5.4 SD-1: one delivery

Diagram: `docs/sysml/diagrams/07_sd_delivery.puml`. Lifelines: `Operator`, `gcs : SwingSimGroundStation`, `twin : TwinCore`, `bridge : CflibBridge`, `cf : Crazyflie21Brushless` (firmware). Messages, in order:

1. Operator attaches the payload (on the ground, disarmed). In SwingSim: `set_payload`.
2. Operator -> gcs: arm. gcs -> bridge -> cf: `send_arming_request(True)`. cf: ARMING -> ARMED once the four rpm are in range for 200 ms.
3. Operator -> gcs: take-off 1.0 m in 2.5 s. gcs -> cf: `takeoff(1.0, 2.5)`.
4. Loop, every 10 ms until the end: cf -> bridge -> twin: the imu, mot, att and kin rows with `t_cf_ms`.
5. Pick-up hover: settle >= 6 s, then a >= 4 s steady window; optional nudge `go_to` 0.25 m in 1.2 s and back.
6. twin: `detect_windows` -> `estimate_payload_mass` -> `SwingIdentifier.fit` -> `PayloadBelief`. *Today:* run on the recorded flight after landing ("Identify last flight", a worker process). *Planned:* in the air, from the streamed rows.
7. Operator -> gcs -> twin: deliver to the goal.
8. twin: forecast the candidate routes (surrogate, <= 1-2 s) and decide GO/NO-GO [in development].
9. alt NO-GO: twin -> gcs: NO-GO and the reason; gcs -> cf: `land(0, max(3 s, 4 s/m))`; the decision is logged.
10. else GO: twin -> gcs: GO, pi* and the forecast (peak swing with its 90 % interval, delivery time); the operator confirms; twin -> cf: upload the Poly4D trajectory (<= 31 pieces) and start it [in development], or a `go_to` sequence.
11. Loop in flight at 100 Hz: rows -> live estimator -> theta_hat +/- sigma and NIS [in development]. Opt [a move is in progress and abs(theta_hat) + 2 sigma > 15 deg]: guard -> cf: `go_to(same target, longer duration)` = slow-down (or `go_to(current estimate)` = hold, an option); alert the operator [implemented in simulation; NIS trigger planned].
12. At the goal the payload settles (this is t_del). gcs -> cf: `land(0, max(3 s, 4 s/m))`. cf: LANDING -> MOTORS IDLE -> LANDED (+2 s) -> DISARMED (+3 s).
13. gcs: stop the recording -> flight folder (`io_flight`), `identification.json`, decision log.

Emergency stop is possible at any step (a `break` fragment: operator -> gcs -> cf `send_emergency_stop`, cf -> LOCKED).

---

## 6. Parametrics (PAR-1)

Diagram: `docs/sysml/diagrams/08_par_constraints.puml`. Each constraint block has its parameters (with units) and is bound to value properties of Sec. 3. Two groups:
- **physics** (CB-01 to CB-05, CB-19), bound to the *true* values of the OME (what the simulator uses);
- **twin** (CB-06 to CB-18), bound to the twin's *estimates* (belief), which is what the decision may use.

The "Cameo" line is an ASCII form to paste as the constraint expression.

#### CB-01 MovingPivotPendulum (discipline 2)
- Planar (proposal Eq. pend): L theta_dd = -g sin(theta) - x_dd_a cos(theta) - z_dd_a sin(theta) - (c / (m_p L)) theta_d
- 3-D (code): m_p a_p = -m_p g e3 - T s + F_damp + F_aero; s_dd = (a_p - a_a) / L; F_damp = -(c / L) s_d; F_aero = -k abs(v_p) v_p
- Parameters: L [m], g [m/s^2], c [N m s], m_p [kg], k [kg/m]; a_a [m/s^2] from IF-30
- Bound to: string.length, pivotDamping; bead.mass, dragCoeff; environment.g
- Source: proposal Eq. (pend); `twin_core/models/pendulum.py::PivotPendulum`
- Verified by: `tests/test_pendulum.py::test_partitioned_pendulum_converges_to_the_monolithic_model`
- Cameo: `L*theta_dd = -g*sin(theta) - xa_dd*cos(theta) - za_dd*sin(theta) - c/(m_p*L)*theta_d`

#### CB-02 CableTension (the interface variable)
- Planar (proposal Eq. tension): T = m_p (g cos(theta) - x_dd_a sin(theta) + z_dd_a cos(theta) + L theta_d^2)
- 3-D (code): T = m_p (s . (-g e3 - a_a) + L abs(s_d)^2) + s . (F_damp + F_aero); force on the vehicle F = T s - F_damp
- Validity: T > 0 (taut cable). Hover check: T = m_p g.
- Source: proposal Eq. (tension); `twin_core/models/pendulum.py::PivotPendulum`; closed form in `twin_core/models/dynamics.py::CoupledDynamics`
- Verified by: `tests/test_dynamics.py::test_hover_is_an_equilibrium`, `tests/test_dynamics.py::test_spinning_cable_in_free_fall_has_centripetal_tension`, `tests/test_dynamics.py::test_compressed_cable_is_flagged_by_negative_tension`
- Cameo: `T = m_p*(g*cos(theta) - xa_dd*sin(theta) + za_dd*cos(theta) + L*theta_d^2)`

#### CB-03 VehicleDynamics (discipline 1)
- Planar (proposal Eqs. quadx-quadphi): m_q x_dd_q = f sin(phi) + T sin(theta); m_q z_dd_q = f cos(phi) - m_q g - T cos(theta); J phi_dd = tau; f = sum F_i
- 3-D (code): m_q a_q = R f e3 - m_q g e3 + T s - F_damp + F_drag; J w_d = tau - w x J w + r_a x R^T (T s - F_damp)
- Parameters: m_q [kg], J [kg m^2], r_a [m], D [kg/s]
- Bound to: airframe.mass, inertia, bodyDrag; hook.attachOffset
- Source: proposal Eqs. (quadx)-(quadphi); `twin_core/models/dynamics.py` (module docstring, `CoupledDynamics.derivatives`)
- Verified by: `tests/test_dynamics.py::test_newtons_second_law_for_whole_system`, `tests/test_dynamics.py::test_attachment_below_cg_pitches_vehicle_toward_swing`
- Cameo: `m_q*xq_dd = f*sin(phi) + T*sin(theta)` and `m_q*zq_dd = f*cos(phi) - m_q*g - T*cos(theta)`

#### CB-04 RotorThrust
- F_i = c1 x + c2 x^2 + c3 x^3, x = Omega_i / omega_ref; f = sum F_i; motor lag Omega_d = (Omega_cmd - Omega) / T_mot; the firmware caps each motor at 0.20 N
- Bound to: rotor.thrustCoeffs, omegaRef, motorTimeConstant, thrustCap
- Source: paper Eq. 9 and Eq. 5; `twin_core/models/params.py::VehicleParams` (`rotor_thrust`); cap in `twin_core/firmware/power_distribution.py`
- Verified by: `tests/test_params.py::test_paper_thrust_curve_values`, `tests/test_dynamics.py::test_motor_first_order_lag`
- Cameo: `F_i = c1*(Omega_i/omega_ref) + c2*(Omega_i/omega_ref)^2 + c3*(Omega_i/omega_ref)^3`

#### CB-05 FreeSupportFrequency
- omega_f^2 = g (1 + mu) / L, mu = m_p / m_q; fixed pivot omega_0^2 = g / L
- Nominal: omega_f = 7.02 rad/s against omega_0 = 6.26 rad/s (+12 %). The closed-loop mode differs again with the controller (proposal: -6 % to +16 %), which is why L_eff is identified.
- Source: proposal Eq. (freq); `twin_core/models/pendulum.py::SwingModel` (`natural_frequency`)
- Verified by: `tests/test_dynamics.py::test_free_support_swing_frequency`, `tests/test_pendulum.py::test_natural_frequency_is_the_free_support_value`
- Cameo: `omega_f = sqrt(g*(1 + m_p/m_q)/L)`

#### CB-06 HoverThrustBalance
- sum_i F(Omega_i) = (m_q + m_p) (g + a_z)
- Nominal: hover 15,789 rpm bare, 17,909 rpm with the 12 g bead
- Source: `twin_core/identification/mass.py` (module docstring); `twin_core/models/params.py::VehicleParams` (`hover_rotor_speed`)
- Verified by: `tests/test_simulator.py::test_logged_rpm_encodes_the_total_weight`, `tests/test_params.py::test_hover_speed_balances_weight`
- Cameo: `F_sum = (m_q + m_p)*(g + a_z)`

#### CB-07 ThrustCalibration
- kappa = m_q g_eff / F0_mean, from a no-payload hover at the weighed mass
- Source: `twin_core/identification/mass.py::ThrustCalibration` (`kappa`), `calibrate_thrust`
- Verified by: `tests/test_identification.py::test_calibration_of_the_nominal_drone_is_unity`, `tests/test_identification.py::test_calibration_cancels_a_thrust_curve_error`
- Cameo: `kappa = m_q*g_eff/F0_mean`

#### CB-08 CalibratedRatioMass
- r = (Fp_mean / F0_mean) (g + a_z0) / (g + a_zp); m_p = m_q (r - 1)
- sigma_r = r hypot(sigma_Fp / Fp_mean, sigma_F0 / F0_mean); sigma_mp = hypot((r - 1) sigma_mq, m_q sigma_r); the window means' sigmas come from a moving-block bootstrap
- A common scale error of the thrust curve cancels in r.
- Source: `twin_core/identification/mass.py::estimate_payload_mass`
- Verified by: `tests/test_identification.py::test_payload_mass_within_one_gram`, `tests/test_identification.py::test_block_bootstrap_matches_ar1_theory`
- Cameo: `m_p_hat = m_q*((Fp_mean/F0_mean)*(g + az0)/(g + azp) - 1)`

#### CB-09 SwingMeasurementModel (identification and estimation)
- State per axis: theta_dd = -omega_f^2 (theta + tilt) - b theta_d + (D / (m_q L)) v
- Output: y = mu g (theta + tilt) - (D / m_q) v + bias (y = acc.x or acc.y in m/s^2)
- Tilt from the quaternion: tilt_x = atan2(2 (qx qz + qw qy), 1 - 2 (qx^2 + qy^2)); tilt_y = atan2(2 (qy qz - qw qx), 1 - 2 (qx^2 + qy^2))
- Inputs: tilt (IF-05), v (IF-07); output: y (IF-01); parameters L, b, bias, process and measurement noise (fitted), mu (from CB-08)
- Source: `twin_core/models/pendulum.py::SwingModel` (`state_space`); `twin_core/identification/swing.py::tilt_from_quaternion`
- Verified by: `tests/test_pendulum.py::test_constant_tilt_payload_trails_along_the_thrust_axis`, `tests/test_pendulum.py::test_linear_model_driven_by_measured_tilt_reproduces_the_closed_loop_swing`, `tests/test_identification.py::test_length_and_hidden_swing_from_a_noisy_flight`
- Cameo: `y = mu*g*(theta + tilt) - D/m_q*v + bias`

#### CB-10 LengthUncertainty
- sigma_L_tot = hypot(sigma_L, L sigma_mu / (1 + mu)); sigma_mu = mu hypot(sigma_mp / m_p, sigma_mq / m_q)
- 95 % interval: [L exp(-1.96 sigma_L_tot / L), L exp(+1.96 sigma_L_tot / L)]
- At a fixed observed frequency L scales with (1 + mu), so the mass uncertainty propagates into L.
- Source: `twin_core/identification/pipeline.py::identify_flight`, `IdentificationResult` (`length_interval`)
- Verified by: `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage`
- Cameo: `sigma_L_tot = sqrt(sigma_L^2 + (L*sigma_mu/(1 + mu))^2)`

#### CB-11 InputShaper (ZV / ZVD)
- K = exp(-zeta pi / sqrt(1 - zeta^2)); T_d = 2 pi / (omega_n sqrt(1 - zeta^2))
- ZV: A = [1, K] / (1 + K) at t = [0, T_d / 2]; ZVD: A = [1, 2K, K^2] / (1 + K)^2 at t = [0, T_d / 2, T_d]
- Shaped reference: p(t) = start + sum_i A_i (goal - start) s7((t - t_i) / T_m), with s7(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7 (the firmware's rest-to-rest `poly7_nojerk`)
- Nominal (omega_n = 7.02 rad/s, zeta = 0): ZV = 0.5 / 0.5 at 0 / 0.448 s; ZVD = 0.25 / 0.5 / 0.25 at 0 / 0.448 / 0.895 s
- Source: proposal Eq. (zv); `twin_core/decision/routes.py::shaper_impulses`, `RouteSpec` (`reference`); `twin_core/models/trajectory.py::smoothstep7`
- Design mode (omega_n, zeta): the free-support formula (CB-05 with the belief, zeta = b / (2 omega_n)), the closed-loop mode of the twin's model, or a ruler value for the baseline: `twin_core/decision/shaping.py` (`design_shaper`), in development. The decision agent found the closed-loop mode better damped (zeta about 0.05-0.16) and, for 0.4 m strings, 3-7 % below the free-support frequency.
- Verified by: `tests/test_decision_contract.py::test_impulses_sum_to_one_and_start_at_zero`, `tests/test_decision_contract.py::test_shaper_cancels_residual_vibration_of_its_design_mode`, `tests/test_hl_commander.py::test_rest_to_rest_plan_is_the_step2_trajectory`
- Cameo: `K = exp(-zeta*pi/sqrt(1 - zeta^2))`, `t2 = pi/(omega_n*sqrt(1 - zeta^2))`, `A1 = 1/(1 + K)`, `A2 = K/(1 + K)`

#### CB-12 ShaperRobustness
- r = omega_true / omega_design; V_ZV(r) = abs(cos(pi r / 2)); V_ZVD(r) = cos(pi r / 2)^2 (undamped)
- A relative error e in L gives r = sqrt(1 + e): +/-10 % in L leaves V_ZV <= 8.1 % and V_ZVD <= 0.7 % (proposal Sec. 2.3)
- Source: proposal Eq. (residual)
- Verified by: `tests/test_decision_contract.py::test_zv_residual_follows_the_textbook_robustness_curve` (ZV; the ZVD curve has no test yet)
- Cameo: `V_ZV = abs(cos(pi*r/2))`

#### CB-13 GoNoGo
- (m_q_hat + m_p_hat + 2 sigma_mp) g / F_max <= 1 / n_min, and there is a route pi with Pr(theta_max(pi) <= theta_lim | D_t) >= 0.95 and abs(a_cmd(pi)) <= a_max
- Pr is estimated from the forecast samples as 1 - `SwingForecast.p_exceed(theta_lim)`
- Bound to: belief mass and std (IF-13), airframe.mass (weighed), rotor.thrustCap x 4, environment.g, decision thresholds (n_min 1.5, theta_lim 15 deg, a_max 2 m/s^2)
- Nominal: F_max = 0.80 N and n_min = 1.5 allow 54.4 g in total. With m_q = 47 g (config) this leaves m_p + 2 sigma <= 7.4 g: **the planned 12 g bead is NO-GO**. With the proposal's 40 g vehicle the limit is 14.4 g.
- Source: proposal Eq. (gonogo); `twin_core/decision/api.py::SwingForecast` (`p_exceed`)
- Verified by: in development (decision agent); hardware success criterion 6
- Cameo: `margin_ok = (m_q + m_p_hat + 2*sigma_mp)*g/F_max <= 1/n_min`

#### CB-14 RouteTiming
- pi* = argmin over admissible pi of E[t_del(pi)] (subject to CB-13)
- Source: proposal Eq. (timing). Status: in development (decision agent).

#### CB-15 DeliveryMetrics
- theta_tot = atan(hypot(tan(theta_x), tan(theta_y))); theta_max = max theta_tot from the route start
- t_del = the time after which the payload stays within 0.10 m of the goal (horizontal) and within 2 deg of vertical
- Source: `twin_core/decision/metrics.py` (`total_swing_deg`, `peak_swing_deg`, `delivery_time`)
- Note (decision agent, WORKLOG Step 6): under the assumed in-flight noise the bead swings 3-5 deg in hover, so the 2 deg tolerance is never met on a noisy run. The swing limit is therefore forecast with noise, and the delivery time on noise-free runs of the same belief samples.
- Verified by: `tests/test_decision_contract.py::test_total_swing_combines_axes`, `tests/test_decision_contract.py::test_peak_swing_and_delivery_time`

#### CB-16 DampingMapping
- c = b m_p L^2 (the twin's damping rate b to the simulator's pivot damping c); nominal c = 1e-4 N m s gives b = 0.133 1/s
- Source: `twin_core/decision/simulate.py::pivot_damping_from_rate`
- Verified by: `tests/test_decision_simulate.py::test_damping_mapping`
- Cameo: `c = b*m_p*L^2`

#### CB-17 LatencyBudget
- In flight: t_e2e = dt_sample + dt_radio_up + dt_align + dt_estimate + dt_decide + dt_radio_down <= t_lat = T_swing / 10, with T_swing = 2 pi sqrt(L / g) = 1.0 s at L = 0.25 m, so t_lat = 100 ms
- Known terms: dt_sample <= 10 ms (100 Hz log period); dt_align about 4-6 ms (live-twin finding: the kin row at grid time T waits for the imu row at T + 4 ms). Radio terms: UNVERIFIED (MEASURE in P0).
- Pre-flight: N_routes x N_samples x t_eval + t_overhead <= 2 s (target 1 s)
- Source: proposal budgets table. Verified by: in development (live-twin agent, surrogate agent); hardware success criterion 5.
- Cameo: `t_e2e = dt_sample + dt_up + dt_align + dt_est + dt_dec + dt_down` and `t_e2e <= 2*pi*sqrt(L/g)/10`

#### CB-18 NISConsistency
- eps_k = nu_k^T S_k^-1 nu_k; the windowed mean of eps over N samples must lie inside the two-sided 95 % chi-square bounds (N m degrees of freedom, m measurements per sample)
- Source: proposal Eq. (nis). Status: in development (live-twin agent).

#### CB-19 ThrustToWeight
- n = F_max / ((m_q + m_p) g); nominal 1.74 bare and 1.38 with the 12 g bead (config masses)
- Source: proposal Sec. 2.1; Handbook Sec. 6

**PAR-1 bindings (summary).** `environment.g` -> CB-01, 02, 03, 05, 06, 13, 17, 19. `airframe.mass` -> CB-03, 05, 06, 07, 08, 13, 19. `bead.mass` (truth) -> CB-01, 02, 05, 19. `string.length` (truth) -> CB-01, 02, 05, 17. `belief.mass`, `belief.length`, `belief.damping` (estimates) -> CB-09, 10, 11 (through omega_n), 13. `rotor.thrustCap` x 4 -> CB-13, 19. Decision thresholds -> CB-13, 14. CB-08 output `m_p_hat` -> belief.mass; CB-09 output `L_hat` -> belief.length; CB-05 with belief values -> CB-11 omega_n.

---

## 7. Mappings for the defence

### 7.1 The probabilistic graphical model (Module 01b, Kapteyn et al. 2021)

| Node | In SwingTwin | Model element |
|---|---|---|
| phi_t, physical state (never observed) | vehicle state, true swing theta, true m_p, L, c | OME blocks; the simulator's truth table (sim only) |
| o_t, observations | the four log blocks at 100 Hz | IF-01 to IF-08; ImuBlock, MotBlock, AttBlock, KinBlock |
| D_t, digital state | PayloadBelief and the live estimate theta_hat +/- P | Identification, LiveSwingEstimator; IF-13, IF-14 |
| q_t, quantities of interest | live swing; forecast peak swing (90 % PI) and delivery time | SwingEstimate, SwingForecast; CB-15 |
| u_t, actions | GO/NO-GO, pi* (upload), speed limit, hold, land | DecisionLayer; IF-21 to IF-27 (the return arrow) |
| r_t, reward | minus the delivery time, penalised for violating the swing limit | ScoringMetrics; CB-14, CB-15 |

### 7.2 The four twin properties

| Property | Where in the model | Requirement |
|---|---|---|
| Individualised | ModelConfig, ThrustCalibration (per vehicle), Identification (per payload), radio URI | REQ-TWN-01 |
| Synchronised | IF-01 to IF-08 at 100 Hz, LiveSwingEstimator, SM-2 re-identification | REQ-TWN-02, REQ-SYN-01 to 03 |
| Predictive | OfflineSwingSmoother, LiveSwingEstimator, Forecaster, Surrogate | REQ-TWN-03 |
| Actionable | DecisionLayer, IF-21 to IF-27, SM-1 hold = go_to | REQ-TWN-04 |

### 7.3 The three budgets

| Budget | Value | Requirement | Constraint |
|---|---|---|---|
| Latency | <= 100 ms in flight; <= 1-2 s pre-flight | REQ-LAT-01, REQ-LAT-02 | CB-17 |
| Fidelity | L_eff +/-10 %; m_p +/-10 % (+/-1 g); theta RMS <= 3 deg; 90 % PI covers >= 17/20 | REQ-FID-01 to 04 | CB-08, CB-09, CB-10, CB-12 |
| Synchronisation | telemetry and estimator 100 Hz; re-identification per pick-up and on NIS alarm | REQ-SYN-01 to 03 | CB-18 |

---

## 8. Allocation of logical blocks to code

The «allocate» relations from blocks to code are given in the "Code" column of Secs. 3.4-3.6. In Cameo, either model the code modules as blocks with the stereotype «software» in a `06_Implementation` package and draw «allocate», or keep the code path as a `codeRef` comment on each block (recommended: it is faster and the paths are already checked by `tests/test_sysml_docs.py`).

---

## 9. What the team must still decide or measure

1. **Vehicle mass and the GO threshold (decides whether the 12 g plan is GO at all).** With the config mass of 47 g (paper 44 g with guards + 3.3 g deck), the 12 g bead gives n = 1.38 < n_min = 1.5, so CB-13 refuses it; the proposal assumed a 40 g vehicle. Weigh the real vehicle with deck, guards and hook (P0), then choose: a lighter bead (about 7 g minus 2 sigma), a lower n_min, or no guards.
2. **The thresholds** n_min = 1.5, theta_lim = 15 deg, a_max = 2 m/s^2 and the 95 % confidence ("to be confirmed in P0", proposal Eq. gonogo).
3. **Hover-window start after take-off.** `twin_core/identification/windows.py` starts the window 6 s after the take-off plan ends, but the Step 5A finding is that the take-off overshoot settles only about 15 s after take-off. Decide: 15 s, or pre-load the altitude integrator (Handbook Sec. 6).
4. **P0 measurements (MEASURE):** idle rpm (arming window), hook offset, leg height, bead radius, sensor noise from a real hover (acc and gyro std), Loco position noise, radio latency and packet loss, battery sag, the ESC throttle-to-voltage map, and the yaw-torque coefficient (paper and firmware differ by 2x).
5. **In-flight identification at pick-up.** Today the payload is identified after landing, from the recorded flight. For a delivery the belief is needed before the route is chosen; decide whether the pick-up hover is a separate short flight or the identification runs in the air.
6. **Course deliverables not started:** the M2 time-series store and dashboard (REQ-DAT-04) and the M5 container (REQ-REP-04). Docker is not installed.
7. **RL policy.** The proposal lists a reinforcement-learning policy as the AI layer; it is not part of Step 6. Keep it as future work or remove it from the claims.
8. **Identity:** add a payload-configuration ID to `meta.json`, and key `calibration.json` by the radio URI before several vehicles share the twin (M5 asks for more than one instance).
9. **Speed-limit baseline** for the trade study: the value of `posCtlPid.xVelMax` that represents "today's fixed conservative limit".
10. **Live path from the real drone.** Decide how real telemetry reaches the live estimator and the ground station during flight (a cflib-to-WebSocket bridge in the SwingSim format, or the proposal's MQTT broker), since SwingSim today drives only the virtual drone.
11. **Delivery tolerance against the real hover swing.** With the assumed in-flight noise the bead never settles within 2 deg (it swings 3-5 deg in hover), so the decision agent forecasts the delivery time noise-free. Measure the real hover swing in P0 and confirm or change the 2 deg tolerance of CB-15.
12. **Shaper design for the trade study.** The free-support formula, the twin's closed-loop mode, or the ruler baseline (`twin_core/decision/shaping.py`): decide which ones the final trade study compares.
13. **Dropped packets in the offline filter.** The live-twin agent found that the offline `kalman_filter` predicts with the previous tilt and velocity, so a dropped att or kin packet (NaN on the merged grid) would spoil the state for the rest of the flight; the live filter holds the last valid input. The offline identification needs the same fix before real (lossy) radio data.
14. **Cameo version in the lab:** it decides how the CSV import works and whether the parametric diagram can be evaluated (Cameo Simulation Toolkit licence); see the build guide.

---

## 10. Sources

- Proposal: `../proposal/202510630_Bahaa_Karawia_Project_Proposal.tex` (equation labels used above).
- AE 541 lectures: Module 00 (course introduction, deliverables), Module 01a (definition, four properties, the loop), Module 01b (ISO 23247 bands, interface table, three budgets, graphical model).
- `docs/HANDBOOK.md`, `docs/firmware_facts.md`, `docs/hl_commander_facts.md`, `docs/telemetry_schema.md`, `configs/cf21bl_swingtwin.yaml`.
- crazyflie-firmware 2026.08, commit 54f31e243a0b28b67efef5ba20dbb6d9890a5478 (LGPL-3.0); cflib 0.1.34.
- Graefe et al., *How to Model Your Crazyflie Brushless*, arXiv 2603.05944v1 (thrust and torque curves, inertia, motor time constant).
- ISO 23247-1:2021; Kapteyn, Pretorius and Willcox, Nature Computational Science 1 (2021) 337-347; Kritzinger et al., IFAC-PapersOnLine 51(11) (2018); Singer and Seering (1990) for input shaping; Sreenath, Lee and Kumar (2013) for the cable-suspended load.
- WORKLOG (`../WORKLOG.md`), Step 6 entries of the decision, surrogate and live-twin agents, for the parts in development.
