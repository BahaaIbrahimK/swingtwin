# Building the SwingTwin SysML model in Cameo Systems Modeler

This guide turns `docs/sysml/SwingTwin_SysML_model.md` (the model content) into a Cameo project, and says what to show in the defence. The content is complete; the work in the lab is entering it.

**About menu paths.** Cameo menus change between versions (19.0, 2021x, 2022x, 2024x...). Steps marked **[version-dependent]** say what to achieve and where to look. If the lab version differs, use Cameo's help (F1) for that feature name. No menu path below is guaranteed.

---

## 0. Before the lab (about 30 min, at home)

1. Read Secs. 0-2 of the model file. Note the ID scheme (STK, REQ-group-nn, IF-nn, CB-nn) and the status tags (implemented, in development, planned, MEASURE, UNVERIFIED).
2. Preview the eight diagrams in `docs/sysml/diagrams/`:
   - VS Code with a PlantUML extension (it needs a local Java runtime), or
   - the PlantUML web server. The diagram text is then sent to that server; the files contain no personal data.
   The previews show the content and the layout intent. They are not SysML-conformant drawings: the IBD is drawn as a component diagram and the parametric diagram as a class diagram.
3. Check which Cameo version the lab has, and whether the **Cameo Simulation Toolkit** is licensed. That decides Step 8 (evaluating the parametrics).
4. Split the work for two people. One suggestion, matching the proposal's roles:
   - Member A (models, estimator): requirements import, parametrics (Step 8), SM-1 and SM-2.
   - Member B (pipeline, decision): structure (BDD, IBD), ACT-1, SD-1, traceability matrices.

Plan about 5-6 hours in total, or 3 hours each in parallel.

---

## 1. Create the project

1. Create a new **SysML project** named `SwingTwin`. Recent versions offer a "SysML Project" template in the New Project dialog. **[version-dependent]**
2. Check that the SysML profile and the standard model libraries are loaded (they are by default in a SysML project). You need the ISO 80000 / SI value types if available (Step 3).
3. Save it in the repository next to these files (for example `SwingTwin.mdzip` in the `sysml` folder), so it is versioned with the code. A binary model file cannot be diffed, so commit it only at stable points.

## 2. Package structure

Create the packages exactly as in Sec. 1.1 of the model file:

```
SwingTwin
  00_Context, 01_Requirements (with one sub-package per requirement group),
  02_Structure (OME, DCDC, Core, User, Interfaces, ValueTypes),
  03_Behaviour, 04_Parametrics, 05_Verification
```

The requirement sub-packages are Stakeholder, Twin properties, Decision, Latency, Fidelity, Synchronisation, Safety, Observability, Data, Reproducibility, Coupled models, Identification, Estimation, Surrogate, Virtual asset, User and Validation. They follow the group code in each ID (STK, TWN, DEC, LAT, FID, SYN, SAF, OBS, DAT, REP, INT, IDN, EST, SUR, SIM, USR, VAL).

## 3. Value types and units

1. If the project has the ISO 80000 / SI value-type library **[version-dependent: in some versions it must be added as a used project or module]**, reuse its types, e.g. mass in kilogram, length in metre, time in second.
2. Otherwise create the «valueType» elements of Sec. 3.7 in `02_Structure/ValueTypes`, each with its unit: mass [kg], length [m], time [s], frequency [Hz], angle [rad] and [deg], angularVelocity [rad/s], angularRate [deg/s], acceleration [m/s^2], specificForce [g], force [N], torque [N m], inertia [kg m^2], voltage [V], rotorSpeed [rpm], dampingRate [1/s], pivotDamping [N m s], linearDrag [kg/s], quadraticDrag [kg/m], pwmRatio, probability.

Do this before the blocks: value properties need their types.

## 4. Requirements (import `requirements.csv`)

The file has one row per requirement (68 rows: 6 stakeholder, 62 system). Its columns are `id, name, text, rationale, verification_method, satisfied_by, verified_by, derived_from, status`. It is plain ASCII, comma-separated, and every field is quoted.

**4.1 Prepare the requirement type (optional, recommended).** Create a stereotype, for example «swingTwinRequirement», extending Requirement, with the tag definitions `rationale`, `verificationMethod`, `verifiedByText`, `satisfiedByText`, `derivedFromText` and `status` (all String). The imported text columns then have somewhere to go, and the requirement table can show them. Without it, put the rationale in a «rationale» comment and skip the other text columns.

**4.2 Import.** Pick the first option your version supports.

- **Option A: CSV/Excel import into a Requirement Table [version-dependent].** Recent versions can import (or "sync") rows of an Excel or CSV file into a table, through an import function on the table's toolbar or by dragging the file onto the table. Create a Requirement Table in `01_Requirements`, import `requirements.csv`, and map the columns:

  | CSV column | Cameo property |
  |---|---|
  | id | Id |
  | name | Name |
  | text | Text |
  | rationale, verification_method, status | the tags of 4.1 |
  | satisfied_by, verified_by, derived_from | the `...Text` tags of 4.1 (for reference only; the real relations are made in Step 9) |

  If the importer wants .xlsx, open the CSV in Excel and save it as .xlsx first.
- **Option B: paste from Excel [version-dependent].** Open the CSV in Excel, copy the `id`, `name` and `text` columns, and paste them into an empty Requirement Table. Recent versions create one requirement per pasted row.
- **Option C: by hand.** About an hour for two people. Enter the 6 STK rows first, then the system requirements group by group.

**4.3 Tidy up.** Move each requirement into its group package (by the ID prefix). Then check that the table shows 68 requirements and that the IDs match the CSV exactly; the IDs are the link to every other file.

## 5. Structure: BDD-1 (Sec. 3 of the model)

Content: Secs. 3.1-3.7. Preview: `docs/sysml/diagrams/02_bdd_structure.puml`.

1. In `00_Context`, create `SwingTwinContext`, `SwingTwinSystem`, `LabEnvironment`, `GroundTruthRig`, and the actor `Operator`. Give the context its parts by composition (Sec. 3.1).
2. In `02_Structure/OME`, `DCDC`, `Core` and `User`, create the band blocks (`ObservableElement`, `DataCollectionDeviceControl`, `TwinCore`, `UserEntity`) and their part blocks (Sec. 3.2), with composition and the multiplicities shown (`rotor : Rotor [4]`, `esc : ESC_DShot [4]`, `script : FlightScript [0..1]`, ...).
3. Add the value properties with type, default value and unit from the tables of Secs. 3.3-3.5. Put the source and the tag (MEASURE, UNVERIFIED, assumed) in the property's documentation.
4. Mark the status of each block: documentation text "in development (decision agent)" etc., and a fill colour if you like (orange = in development, grey = planned, as in the preview).
5. In `02_Structure/Interfaces`, create the interface blocks and item types of Sec. 3.7: `LogPort`, `HLCommandPort`, `SupervisorPort`, `ParamPort` and `CableAttachment` with flow properties (direction in/out/inout); `ImuBlock`, `MotBlock`, `AttBlock`, `KinBlock`, `PayloadBelief`, `ThrustCalibration`, `SwingEstimate`, `SwingForecast`, `RouteSpec`, `Poly4dPiece`, `GoNoGoDecision` and `TelemetryMessage` as blocks (or signals) with value properties.
6. Add the two value properties `belief : PayloadBelief` and `calibration : ThrustCalibration` to `Identification` (needed by the parametrics).
7. Draw the BDD. One diagram with everything is too dense for slides; draw three views:
   - BDD-1a: context and the four bands;
   - BDD-1b: OME and DCDC with their value properties;
   - BDD-1c: Core and User.

   Blocks dragged from the containment tree keep their relations. **[version-dependent:** a "Display Related Elements" or "Display Paths" command shows existing relations automatically.**]**

## 6. Internal structure: IBD-1 (Sec. 4)

Content: Secs. 4.1-4.3. Preview: `docs/sysml/diagrams/03_ibd_swingtwin.puml`.

1. Create an Internal Block Diagram for `SwingTwinSystem`. Show its parts (`ome`, `dcdc`, `core`, `user`) and their nested parts. **[version-dependent:** the IBD's context menu usually has a command to display all parts and ports at once.**]**
2. Create the proxy ports of Sec. 4.1 on the part blocks, typed by the interface blocks (use the conjugated type at the receiving end, e.g. `~LogPort` at the core).
3. Draw connectors between ports. On each connector add the **item flows** of Sec. 4.2: the conveyed item (e.g. `ImuBlock`), the direction, and the name `IF-nn ...` so the interface table can be cited in the defence.
4. Colour the return-arrow connectors (IF-19 to IF-27) orange. That arrow is what the lectures call the twin.
5. Draw a second, small IBD for `TwinCore` showing only `flightDynamics` and `pendulum` joined at `pHook` (typed `CableAttachment`), with the flows IF-30 to IF-33 (Sec. 4.3). This is the explicit discipline interface asked for in M3.

## 7. Behaviour (Sec. 5)

**SM-1, flight phases** (Sec. 5.1; preview `04_stm_flight_phases.puml`). Create the state machine owned by `Supervisor` (or by `Crazyflie21Brushless`). Add the 10 states and the transitions T1-T23 from the table. Write the triggers as signal or call events (`ArmRequest`, `takeoff2`, `land2`, `go_to2`, `stop`, `EmergencyStop`), the guards in brackets (e.g. `[all four rpm in 1000-3500 for 200 ms]`) and the effects after a slash. Put the two notes (hold = go_to; the landing timeline) on the diagram.

**SM-2, twin lifecycle** (Sec. 5.2; preview `05_stm_twin_lifecycle.puml`). Create the state machine owned by `TwinCore`. `Delivering` is a composite state with the sub-states `FollowingRoute` and `Holding`, and the do-activity "live estimate at 100 Hz, NIS check". Mark the in-development states (colour or documentation).

**ACT-1, twin loop** (Sec. 5.3; preview `06_act_twin_loop.puml`).
1. Create the activity owned by `TwinCore`, with partitions DCDC, Core-Assimilate, Core-Predict, Core-Decide, Core-Act and User. **[version-dependent:** partitions may be added from the diagram palette as "swimlanes".**]**
2. Add the actions A1-A20 (opaque actions, or call-behaviour actions if you model the sub-behaviours), the decision nodes (pick-up hover or in flight; GO or NO-GO; guard), the loop back to A1, and the object nodes `LogRows`, `PayloadBelief`, `SwingEstimate`, `SwingForecast` and `RouteSpec`.
3. Put an interruptible region around the loop, with an accept-event action "emergency stop" leaving it.
4. Allocate the actions to the blocks of Sec. 3.5. **[version-dependent:** the allocation can be made through the partitions, or with an allocation matrix.**]**

**SD-1, one delivery** (Sec. 5.4; preview `07_sd_delivery.puml`). Create the sequence diagram in `SwingTwinContext`, with lifelines for `Operator`, `gcs`, `twin`, `bridge` and `cf`. Add the 13 messages and the combined fragments: `loop` (log streaming), `opt` (nudge; hold), `alt` (NO-GO / GO) and `break` (emergency stop).

## 8. Parametrics (Sec. 6)

Preview: `docs/sysml/diagrams/08_par_constraints.puml`.

1. In `04_Parametrics`, create the constraint blocks CB-01 to CB-19. For each, paste the ASCII "Cameo:" expression of Sec. 6 as its constraint, and create the parameters with their value types.
2. Create a Parametric Diagram owned by `SwingTwinSystem`. Add one constraint property per constraint block, and bind its parameters with binding connectors to the value properties listed in "PAR-1 bindings" (Sec. 6). Physics constraints bind to the asset's true values (`ome.vehicle.airframe.mass`, `ome.bead.mass`, `ome.string.length`); twin constraints bind to the estimates (`core.identification.belief.*`).
3. A readable split for slides:
   - PAR-1a, physics: CB-01 to CB-05 and CB-19;
   - PAR-1b, identification: CB-06 to CB-10;
   - PAR-1c, decision: CB-11 to CB-18.
4. **Evaluation (optional) [version- and licence-dependent].** If Cameo Simulation Toolkit is available, an instance of `SwingTwinSystem` with the default values can be evaluated, and it should reproduce:

   | Result | Expected |
   |---|---|
   | CB-05 free-support frequency | 7.02 rad/s, against 6.26 rad/s for the ruler formula |
   | CB-19 thrust-to-weight with the bead | 1.38 |
   | CB-13 GO/NO-GO margin | fails for the 12 g bead with the 47 g config mass (NO-GO) |

   Without the toolkit, show the same numbers from the table in Sec. 3.3 of the model.

## 9. Verification and traceability

1. **Test cases.** In `05_Verification`, create one «testCase» per automated test listed in the test-case table of Sec. 2 of the model. Name each one by its pytest node ID (e.g. `tests/test_identification.py::test_payload_mass_within_one_gram`). Add one «testCase» per hardware success criterion (`HW criterion 1` ... `HW criterion 6`) and per P0 checklist.
   - If time is short, make one «testCase» per test *file* instead (about 25) and list the test functions in its documentation. The function-level detail stays in the imported `verifiedByText`.
2. **«verify».** Use a verify matrix (rows: test cases; columns: requirements) and click the cells listed in the test-case table. **[version-dependent:** recent versions have predefined "Verify Requirement Matrix", "Satisfy Requirement Matrix" and "Derive Requirement Matrix" diagrams; otherwise use a Dependency Matrix filtered on the relation type.**]**
3. **«satisfy».** Satisfy matrix (rows: blocks; columns: requirements), following the «satisfy» summary table at the end of Sec. 2.
4. **«deriveReqt».** Derive matrix, from each system requirement to its `derived_from` parents. The preview `01_requirements.puml` shows the same tree.
5. **Check.** Every system requirement should have at least one «satisfy» and at least one «verify» (an HW or DEV test case counts). A requirement table with "Satisfied By" and "Verified By" columns shows the gaps. **[version-dependent:** these columns are offered by the requirement table in recent versions.**]** Run Cameo's model validation to catch untyped ports or parameters. **[version-dependent]**

## 10. Export for the report

Export each diagram as PNG or SVG **[version-dependent:** usually from the diagram's File / Export command, or "Save as image"**]**, into a `figures` folder next to these files (for example), and use them in the KFUPM-style LaTeX report. Keep the requirement IDs in the captions.

## 11. Keeping the model and the code consistent

- IDs are never renumbered. Add new requirements at the end of their group.
- `requirements.csv` is the single source of the requirements. When the code changes (for example when the Step 6 agents finish), edit the CSV (status, new test node IDs), then regenerate Sec. 2 of the model file and the requirements diagram, and run the check:

  ```bash
  .venv/Scripts/python docs/sysml/build_requirements.py
  .venv/Scripts/python -m pytest tests/test_sysml_docs.py -q
  ```

  The test fails if a cited test, file or code symbol no longer exists, if the generated parts are stale, or if the CSV and the model file disagree. Re-import the changed rows into Cameo (Step 4).

---

## 12. The defence: what to show (about 10 minutes)

Open the Cameo project with these views ready, in this order.

1. **Requirements table: the decision and the three budgets.** Show STK-01 (the decision and its owner), then REQ-LAT-01/02, REQ-FID-01 to 04 and REQ-SYN-01 to 03 with their numbers and their verifying tests. State the coverage from Sec. 2.2 of the model (how many requirements are verified by an existing test, how many wait for hardware) and that everything so far is simulation.
2. **BDD-1a: four bands.** OME, DCDC, Core and User. Name what is implemented, in development and planned. Do not hide the planned M2 database and M5 container.
3. **IBD-1: the return arrow and the discipline interface.** The orange flows IF-19 to IF-27 ("the return arrow is the twin", Module 01b), and the TwinCore IBD with IF-30 to IF-33: hook acceleration in, cable force T s out (M3).
4. **SM-1: why hold is a go_to.** T7 against T10, and the landing timeline T9-T14 (slow landing, REQ-SAF-05). These are firmware facts, with tests.
5. **SM-2 and ACT-1: the loop.** Assimilate, predict, decide, act, and re-identify at every pick-up; point at the code behind each action.
6. **PAR-1: three equations that change the decision.**
   - CB-05: the swing frequency is not the ruler formula, which is why L is identified.
   - CB-08: the payload mass from the hover rpm ratio.
   - CB-13: with the 47 g config mass, the 12 g bead is NO-GO. That is the twin changing a decision.
7. **One traceability walk.** REQ-FID-01 -> `SwingIdentifier` -> CB-09 and CB-10 -> `tests/test_identification.py::test_monte_carlo_accuracy_and_coverage` -> status "verified (automated)", hardware criterion 1 still open.

**Questions to expect, and where the answer is in the model:**

| Question | Answer and element |
|---|---|
| Is it a twin or a shadow? | The automatic return arrow (IF-21 to IF-27, SM-2 Delivering/Holding, REQ-TWN-04). Be honest that the automatic GO/NO-GO and the guard are in development; manual hold, land and go_to already run. |
| Which budget binds? | In flight, latency: 100 ms against an unmeasured radio link (CB-17). Before flight, fidelity of L for shaping (CB-12). |
| How do you know the identification is right? | Hidden truth in simulation, a Monte Carlo with 95 % coverage (REQ-IDN-03), and hardware criterion 1 still to run (REQ-VAL-01). |
| Why not the UKF of the proposal? | The linear per-axis filter on the small-angle model (CB-09) is what the identification validates; the live estimator reuses it (REQ-EST-01). |
| Why not measure L with a ruler? | CB-05 and the proposal: the closed-loop frequency is -6 % to +16 % off the ruler value. |
| What is not verified yet? | Sec. 9 of the model, and every `HW:` entry in the CSV. |
