# Task: Roban Motion Reference Validation in Isaac Lab 3.0 + Newton

## 0. Project Objective

We have completed M0–M2 of an independent Roban humanoid Motion Reference Generator based on cuRobo V2.

The current generator can produce continuous full-body motion references for:

- Standing.
- Forward walking.
- Backward walking.
- In-place turning.
- Walking while turning.

The generated references contain:

- Root position and orientation.
- Joint positions and velocities.
- Left/right foot trajectories.
- Contact schedules.
- Support weights.
- CoM trajectories.

The next objective is to validate these references in:

**Isaac Lab 3.0 + Newton physics engine (existing Newton/MJWarp configuration).**

We do not currently have a trained Motion Tracking Policy or a Whole-body Controller.

Therefore, this task must NOT assume that the robot can autonomously maintain balance.

We will implement two initial validation methods:

1. Kinematic State Playback.
2. Gravity-on PD Tracking.

The purpose is to establish a reliable baseline and identify the limitations of the current M2 references.

Do not modify the cuRobo Motion Generator during this task.

---

# 1. Existing Project Resources

Inspect the existing workspace and locate:

### 1.1 cuRobo Motion Generator

The new cuRobo development repository:

`/mnt/sage_data/workspace/Toolbox/curobo_humanoid`

Version:

`v0.9.0`

Locate the completed M2 implementation, exported NPZ references, and:

`docs/M2_REPORT.md`

Read the report and inspect the actual NPZ files before implementation.

### 1.2 Isaac Lab

Existing Isaac Lab installation:

`/mnt/sage_data/workspace/Toolbox/IsaacLab_3_0`

Use the existing Isaac Lab 3.0 environment.

The physics backend must use the already validated Newton/MJWarp configuration.

Inspect the existing configuration and use the appropriate Newton backend, such as:

`physics=newton_mjwarp`

Do not silently fall back to PhysX or MuJoCo.

### 1.3 Roban Assets

Locate the original Roban robot assets in the existing PMT/TCRS workspace.

Reuse the same Roban model used in M0–M2.

Do not substitute S54, G1, or another robot.

### 1.4 Existing Environment

Before implementation:

1. Inspect the Python environment.
2. Verify Isaac Lab 3.0 installation.
3. Verify Newton/MJWarp availability.
4. Run a minimal existing Newton simulation.
5. Verify the Roban model can be loaded.
6. Verify joint and root state interfaces.

Do not overwrite existing environments or reinstall the entire Isaac Lab stack unnecessarily.

---

# 2. Important Experimental Distinction

The two validation methods have different purposes.

## Experiment A: Kinematic State Playback

Directly write the reference robot state into Isaac Lab.

At each reference frame:

\[
q(t)=q^{ref}(t)
\]

\[
T_{\mathrm{root}}(t)=T_{\mathrm{root}}^{ref}(t)
\]

This experiment validates:

- Robot model migration.
- Coordinate conventions.
- Joint ordering.
- Root pose mapping.
- Foot frame mapping.
- Reference data loading.
- Visualization consistency.

It does NOT establish dynamic feasibility.

Even if gravity is enabled, continuously overwriting the robot state means that the simulation is not performing autonomous dynamic tracking.

Do not use contact forces or apparent balance from this experiment as evidence of physical feasibility.

## Experiment B: Gravity-on PD Tracking

Enable real gravity:

\[
g=9.81\ \mathrm{m/s^2}
\]

Use joint PD control:

\[
\tau =
K_p(q^{ref}-q)
+
K_d(\dot q^{ref}-\dot q)
\]

The robot should be driven by actuator commands rather than directly overwriting its joint states.

Implement two submodes:

### B1. Root-trajectory-constrained PD

At each control step:

- Prescribe the Root pose and velocity from the reference.
- Allow the 21 actuated joints to evolve through physics.
- Use PD control to track the reference joint positions and velocities.
- Keep gravity enabled.
- Enable ground contact and collision processing.

The Root is externally prescribed, so this is not a fully free-floating physical walking experiment.

Its purpose is to isolate joint tracking and contact-related problems while avoiding uncontrolled Root drift.

### B2. Free-floating PD

At initialization:

- Set the Root pose to the first reference frame.
- Set the initial joint configuration.
- Set initial velocities consistently.

After initialization:

- Do NOT overwrite Root pose.
- Do NOT overwrite Root velocity.
- Keep gravity enabled.
- Keep the floating base free.
- Use only joint PD commands for the actuated joints.

There is no trained balance policy and no WBC.

The robot may fall.

This is an expected possible outcome, not an implementation failure.

The purpose is to observe how the M2 reference behaves under unassisted floating-base dynamics.

Do not introduce artificial Root forces or hidden balance controllers to make the experiment succeed.

---

# 3. M3 Experimental Comparison Framework

We will eventually compare three Motion Reference variants.

Establish a reusable evaluation framework for all three.

| Experiment ID | Reference | Description |
|---|---|---|
| Baseline | M2 Original | Current M2 reference |
| CoM-aware | M3 CoM Optimization | CoM Planner integrated into whole-body optimization |
| CoM + Root Smooth | M3 Improved | CoM optimization plus Root trajectory smoothing |

For the current task:

**Only implement and evaluate the Baseline group.**

Do not invent or generate the other two reference variants.

Prepare the experiment configuration and result schema so that the future references can be evaluated using exactly the same procedure.

All three groups must eventually use:

- Identical robot assets.
- Identical initial conditions.
- Identical gravity.
- Identical physics timestep.
- Identical actuator limits.
- Identical PD gains.
- Identical reference sampling frequency.
- Identical evaluation metrics.

This is important for fair comparisons.

---

# 4. M2 Reference Import and Coordinate Validation

Before implementing the simulation task, inspect the actual M2 NPZ structure.

Verify:

- Root position.
- Root quaternion.
- Joint position.
- Joint velocity.
- Foot positions.
- Foot orientations.
- CoM.
- Contact states.
- Support weights.
- Sampling frequency.
- Joint names and ordering.
- Quaternion convention.

The M2 generator uses:

- 21 actuated joints.
- A virtual 27 DoF floating-base IK representation.
- Six virtual floating-base coordinates.
- A separately exported Root pose.

The six virtual floating-base coordinates must NOT be mistakenly mapped to Isaac Lab actuated joints.

The Root pose must be mapped to the correct Isaac Lab articulation root.

Explicitly verify:

1. Root coordinate frame.
2. World coordinate frame.
3. Joint ordering.
4. Joint sign conventions.
5. Quaternion ordering.
6. Foot sole/contact frame offsets.
7. Robot initial height.

Do not assume that the cuRobo Root frame and Isaac Lab articulation root frame are identical.

If a conversion is required, implement it as a dedicated adapter.

Do not modify the original M2 NPZ files.

---

# 5. Isaac Lab Roban Environment

Create a dedicated Roban validation task/configuration.

Requirements:

- Use the original Roban model.
- Use Isaac Lab 3.0.
- Use Newton/MJWarp.
- Use a flat ground plane.
- Enable gravity.
- Configure the correct articulation root.
- Configure actuated joints.
- Configure collision geometry.
- Configure joint limits.
- Configure actuator effort limits.
- Enable visualization.

Inspect the robot's inertial parameters and actuator definitions.

Do not invent masses, inertias, or joint limits.

If the original robot asset lacks reliable actuator parameters, document the missing information and use clearly identified provisional values only for diagnostic experiments.

Do not claim hardware-level validity based on provisional actuator parameters.

## 5.1 Simulation Timing

M2 references are generated at:

\[
f_{\mathrm{ref}}=50\ \mathrm{Hz}
\]

The physics simulation may use a smaller timestep.

Do not assume that the physics timestep must equal the reference timestep.

Implement proper reference interpolation.

For joint positions and velocities:

- Interpolate consistently.
- Avoid discontinuities at reference sample boundaries.

For Root orientation:

- Use quaternion SLERP.
- Do not interpolate Euler angles independently.

Document:

- Physics timestep.
- Control timestep.
- Reference timestep.
- Decimation factor.

Ensure the simulation does not skip reference frames.

---

# 6. Experiment A — Kinematic State Playback

Implement a standalone playback mode.

Suggested entry point:

`play_roban_reference.py`

The playback loop should:

1. Load an M2 NPZ reference.
2. Initialize the Isaac Lab environment.
3. Set Root pose.
4. Set joint positions and velocities.
5. Advance simulation/visualization.
6. Repeat for the complete reference.

Use the actual Isaac Lab state-writing APIs.

For example, inspect the installed implementation of:

- `write_root_pose_to_sim`
- `write_root_velocity_to_sim`
- `write_joint_state_to_sim`

Do not assume API signatures without inspecting the installed version.

The playback must support:

- Reset.
- Pause.
- Resume.
- Playback speed adjustment.
- Scenario selection.

At minimum, test:

- S0 Standing.
- S1 Single-step.
- S2 Forward walking.
- S4 Backward walking.
- S5 In-place turning.
- S7 Walking while turning.

Run additional available M2 scenarios when practical.

## 6.1 Playback Validation

Compare the Isaac Lab robot state with the original NPZ reference.

Record:

- Root position error.
- Root orientation error.
- Joint position error.
- Left/right foot position error.
- Left/right foot orientation error.

Verify that the robot visually reproduces the M2 motion.

Pay particular attention to:

- Foot sole alignment.
- Robot heading.
- Root height.
- Joint ordering.
- Left/right leg mapping.

Produce videos or screenshots for each representative scenario.

This experiment should establish that M2 references can be faithfully imported and visualized in Isaac Lab.

---

# 7. Experiment B1 — Root-trajectory-constrained PD Tracking

Implement a gravity-on PD tracking mode.

Suggested entry point:

`track_roban_reference_root_constrained.py`

The control loop:

```text
       M2 Motion Reference
                |
                v
       Reference Interpolation
                |
          +-----+------+
          |            |
          v            v
      Root Target   Joint Target
          |            |
          v            v
     Prescribed     Joint PD
     Root State     Controller
          |            |
          +-----+------+
                |
                v
         Newton Physics
                |
                v
        State Measurement
                |
                v
           Evaluation
```

Root pose is prescribed at the reference rate.

The actuated joints are controlled through PD.

Do not directly write joint positions after initialization.

## 7.1 PD Controller

Use:

\[
e_q=q^{ref}-q
\]

\[
e_{\dot q}=\dot q^{ref}-\dot q
\]

\[
\tau_{\mathrm{cmd}}
=
K_pe_q+K_de_{\dot q}
\]

Inspect the existing Isaac Lab actuator implementation and Newton support.

Choose one valid control implementation:

- Explicit torque PD.
- Isaac Lab actuator PD with configured stiffness and damping.

Do not combine both in a way that applies PD twice.

Respect:

- Joint effort limits.
- Joint velocity limits where applicable.
- Actuator saturation.

Record the exact gains and actuator configuration.

Start from conservative, physically reasonable gains.

A small, documented gain sweep is acceptable if the initial gains are clearly unsuitable.

Do not increase gains arbitrarily to force successful tracking.

Do not add unrequested gravity compensation or inverse dynamics.

If additional compensation is later tested, treat it as a separate experiment.

## 7.2 Root Constraint

The Root is externally prescribed from the reference.

Document this explicitly.

Do not claim that this mode proves free-floating dynamic stability.

## 7.3 Evaluation

Record:

- Joint position RMSE.
- Joint velocity error.
- Root tracking error.
- Foot position error.
- Foot orientation error.
- Stance-foot displacement.
- Actual foot contact state.
- Ground penetration.
- Joint torque.
- Torque saturation ratio.
- Tracking error over time.

Separate tracking errors during:

- Swing.
- Stance.
- Double support.

This helps identify whether the reference conflicts with physical contact constraints.

---

# 8. Experiment B2 — Free-floating PD Tracking

Implement a separate free-floating experiment.

Suggested entry point:

`track_roban_reference_floating.py`

The robot is initialized from the first reference frame.

After initialization:

- Root state is never overwritten.
- Gravity remains enabled.
- Foot-ground contact is simulated.
- Joint PD tracks the reference joint trajectory.
- Root motion is determined by physics.

The control law is the same as B1.

Do not use:

- RL balance policy.
- WBC.
- MPC.
- Artificial Root stabilization.
- Direct Root pose corrections.
- Hidden external forces.

## 8.1 Expected Behavior

The robot may:

- Drift away from the reference.
- Lose balance.
- Slip.
- Fall.
- Fail during single support.
- Fail during turning.

These outcomes must be recorded rather than hidden.

Do not automatically terminate the entire experiment after one failure.

Implement a configurable fall detector and preserve the time of failure.

## 8.2 Evaluation

Record:

### Joint Tracking

- Joint position RMSE.
- Joint velocity RMSE.
- Joint tracking error over time.
- Joint torque.
- Torque saturation.

### Floating-base Motion

- Root position error.
- Root orientation error.
- Root linear velocity.
- Root angular velocity.

### Foot Contact

- Left/right actual contact state.
- Stance-foot slip.
- Foot penetration.
- Swing-foot clearance.
- Unexpected contact events.

### Stability

- Fall time.
- Root height.
- Root tilt angle.
- CoM position.
- CoM velocity.
- CoM projection relative to the actual support region.

Do not interpret CoM projection alone as a complete dynamic stability criterion.

Use actual simulator contact information where available.

If Newton/MJWarp does not expose the required contact measurements through the current interface, document the limitation and use clearly labeled geometric approximations.

---

# 9. Experiment Scenarios

Use the existing M2 exported NPZ references.

Do not regenerate the references.

Minimum required experiments:

| Scenario | Motion | Purpose |
|---|---|---|
| S0 | Standing | Verify gravity and standing configuration |
| S1 | Single step | Examine lift-off and touchdown |
| S2 | Forward walking | Examine alternating support |
| S4 | Backward walking | Examine backward tracking |
| S5 | In-place turning | Examine rotational motion |
| S7 | Walking while turning | Examine combined motion |

Run all available scenarios in Kinematic Playback.

For PD experiments, prioritize S0, S1, S2 and S7.

If a scenario is unstable, preserve its complete failure logs.

Do not report a scenario as passed simply because the simulation launched successfully.

---

# 10. Initial Conditions and Reproducibility

All PD experiments must start from consistent initial conditions.

For each reference:

1. Reset the simulator.
2. Load the same robot configuration.
3. Set the initial Root pose.
4. Set the initial joint positions.
5. Set the initial velocities consistently.
6. Reset actuator state.
7. Reset contact state if supported.
8. Start simulation.

Use the same initial conditions for B1 and B2.

Record random seeds where applicable.

Do not use different PD gains between scenarios unless explicitly documented.

Keep the simulation configuration identical across experiments.

---

# 11. Evaluation and Visualization

Implement a reusable evaluation module.

Generate the following plots:

1. Reference versus actual joint positions.
2. Joint tracking error.
3. Reference versus actual Root position.
4. Root orientation error.
5. Left/right foot trajectories.
6. Actual contact state versus reference contact state.
7. Foot slip.
8. Ground penetration.
9. Joint torque.
10. Torque saturation.
11. CoM trajectory.
12. Root height and tilt over time.

Generate simulation videos for representative scenarios.

The evaluation should distinguish:

- Kinematic state playback.
- Root-constrained PD.
- Free-floating PD.

Never combine their metrics into a single success score.

---

# 12. Three-Group Comparison Compatibility

Create a unified experiment configuration that supports future reference variants.

Suggested structure:

```python
ReferenceVariant:
    name: str
    npz_path: str

    # baseline_m2
    # com_aware
    # com_aware_root_smooth
```

For the current task, only register:

`baseline_m2`

The other two variants remain pending.

The evaluation code must be able to load future references without changing the simulation or metric implementation.

Eventually, we will compare:

| Metric | Baseline M2 | CoM-aware | CoM + Root Smooth |
|---|---|---|---|
| Joint Tracking RMSE | | | |
| Root Position Error | | | |
| Root Orientation Error | | | |
| Foot Slip | | | |
| Ground Penetration | | | |
| CoM Support Margin | | | |
| Torque Saturation | | | |
| Fall Rate | | | |

Do not fabricate missing results.

---

# 13. Performance and Runtime

Record:

- Environment initialization time.
- Physics simulation throughput.
- Rendering overhead.
- Control-loop execution time.
- Reference interpolation time.
- PD computation time.

Distinguish simulation time from wall-clock time.

Rendering should be optional.

Provide headless mode for reproducible performance tests.

If experiments are long-running, use tmux or another persistent execution method and save complete logs.

Do not terminate or overwrite existing experiments.

---

# 14. Suggested Code Organization

Adapt to the existing Isaac Lab project structure.

Suggested modules:

```text
roban_newton_validation/
├── assets/
│   └── roban_config.py
│
├── envs/
│   ├── roban_playback_env.py
│   └── roban_pd_tracking_env.py
│
├── reference/
│   ├── npz_loader.py
│   ├── coordinate_adapter.py
│   └── interpolation.py
│
├── controllers/
│   └── joint_pd.py
│
├── experiments/
│   ├── kinematic_playback.py
│   ├── root_constrained_pd.py
│   └── floating_base_pd.py
│
├── evaluation/
│   ├── metrics.py
│   ├── contact_analysis.py
│   └── visualization.py
│
├── configs/
│   └── experiment_configs/
│
└── scripts/
```

Do not duplicate the original M2 generator.

Keep the Isaac Lab validation project independent from the cuRobo source.

---

# 15. Development Workflow

Proceed in the following order.

## Step 1 — Inspect

Inspect:

- Existing M2 implementation.
- M2 report.
- NPZ outputs.
- Roban assets.
- Isaac Lab 3.0.
- Newton/MJWarp configuration.

Create:

`docs/ISAAC_NEWTON_VALIDATION_PLAN.md`

Include the actual model paths, state mapping and actuator configuration.

## Step 2 — Minimal Newton Smoke Test

Before implementing the complete task:

1. Launch Isaac Lab.
2. Load Roban.
3. Enable Newton.
4. Enable gravity.
5. Verify joint state access.
6. Verify Root state access.
7. Verify ground collision.
8. Run a short simulation.

Save the smoke-test logs.

## Step 3 — Implement Kinematic Playback

Implement the NPZ loader and coordinate adapter.

Run S0 first.

Verify the standing pose.

Then run S1, S2, S4, S5 and S7.

Resolve coordinate and joint mapping errors before proceeding.

## Step 4 — Implement Root-constrained PD

Start with S0.

Validate the PD controller and torque limits.

Then test S1 and S2.

Proceed to turning scenarios.

## Step 5 — Implement Free-floating PD

Start with S0.

Then test S1 and S2.

Observe whether the robot can maintain balance without Root intervention.

Preserve failures and diagnostics.

## Step 6 — Generate Evaluation Results

Generate plots, videos and metrics.

Compare kinematic playback, Root-constrained PD and free-floating PD.

## Step 7 — Final Report

Create:

`docs/ISAAC_NEWTON_VALIDATION_REPORT.md`

Include:

1. Isaac Lab and Newton configuration.
2. Roban asset and articulation mapping.
3. NPZ coordinate conversion.
4. Kinematic Playback results.
5. Root-constrained PD results.
6. Free-floating PD results.
7. Actuator configuration and PD gains.
8. Contact analysis.
9. Joint tracking metrics.
10. Root tracking metrics.
11. Torque and saturation analysis.
12. Failure cases.
13. Limitations.
14. Recommendations for CoM-aware M3 development.

---

# 16. Strict Implementation Constraints

1. Do not modify cuRobo source code.
2. Do not modify the M2 generator.
3. Do not regenerate M2 references.
4. Do not overwrite M2 NPZ files.
5. Do not use another robot model.
6. Do not disable gravity in PD experiments.
7. Do not overwrite joint states during PD tracking after initialization.
8. Do not overwrite Root state during free-floating PD after initialization.
9. Do not introduce an RL policy.
10. Do not introduce WBC or MPC.
11. Do not add hidden Root stabilization.
12. Respect actuator effort limits.
13. Do not silently change the Newton backend.
14. Do not silently substitute invalid model parameters.
15. Do not report kinematic playback as dynamic feasibility.
16. Do not report Root-constrained PD as free-floating walking.
17. Preserve all failed experiment logs.
18. Keep the three-group comparison framework ready for future M3 experiments.

---

# 17. Completion Criteria

The task is complete when:

### Environment

- Roban loads successfully in Isaac Lab 3.0.
- Newton/MJWarp runs successfully.
- Gravity and ground collision are verified.
- Joint and Root state interfaces are validated.

### Kinematic Playback

- M2 NPZ references load correctly.
- Root and joint mappings are validated.
- S0, S1, S2, S4, S5 and S7 can be visualized.
- State reconstruction errors are measured.
- Videos are generated.

### Root-constrained PD

- Gravity-on simulation works.
- Joint PD controller is functional.
- Torque limits are enforced.
- Tracking metrics are recorded.
- Representative scenarios are evaluated.

### Free-floating PD

- Root is not overwritten after initialization.
- Gravity remains enabled.
- Joint PD operates correctly.
- Root drift and fall behavior are recorded.
- Failure cases are preserved.

### Documentation

- Experiment configurations are reproducible.
- Results are stored separately from source code.
- Three-group comparison schema is prepared.
- `ISAAC_NEWTON_VALIDATION_REPORT.md` is complete.

A failed free-floating tracking experiment does not mean the implementation failed.

The objective is to establish an honest baseline, not to force the robot to walk successfully without a balance controller.

---

# Final Instruction

Prioritize correctness and experimental validity over making the robot appear successful.

The most important result is to understand the difference between:

1. Whether the M2 reference can be correctly imported.
2. Whether the joints can track it under gravity with a prescribed Root.
3. Whether the robot can execute it with a genuinely free-floating base.

Complete the implementation, run the experiments, preserve all logs, and produce the final report.

Do not begin CoM Planner development in this task.

CoM-aware Whole-body Optimization and Root Trajectory Smoothing will be the next development milestone after this validation baseline is established.