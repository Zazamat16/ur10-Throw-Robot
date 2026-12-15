# Throwing robot — ROS 2 workspace (KIT International Project, WS 2026/27)

UR10e arm + Robotiq Hand-E gripper that picks a ball and throws it at a target.
I (Azamat) am learning ROS 2 while building this: explain *why*, not only *what*, and keep steps small.

## Fixed versions — never use other distros
- Ubuntu 24.04, ROS 2 **Jazzy** (not Humble/Iron/Rolling; the Hand-E README still says humble in places, ignore that)
- Gripper driver: `robotiq_hande_driver`, `jazzy` branch; description `robotiq_hande_description` (tag v0.2.0-jazzy, pulled via vcs)
- This laptop = development + simulation only. Real hardware runs on the lab Intel NUC (same versions; we git pull + colcon build there).

## Workspace
```
~/ros2_ws/src/
  throw_robot/                 <- OUR package (ament_python) = git repo root (GitHub, see below)
    README.md, team.repos      <- team.repos: third-party sources for `vcs import`
    CLAUDE.md                  <- COPY of ~/ros2_ws/CLAUDE.md (keep both in sync when editing)
    test/test_throw_logic.py   <- offline pytest: grasp check, spline maths, release predictor (no sim needed)
    throw_robot/move_arm.py    <- action client, moves arm through poses from YAML
    throw_robot/throw_node.py  <- the "brain": pick -> close -> wind-up -> swing -> open mid-swing -> loop
    config/poses.yaml          <- poses for move_arm (top key must be the node name)
    config/throw_sim.yaml      <- throw_node params for the mock (fast, gripper under /gripper/)
    config/throw_lab.yaml      <- throw_node params for the real UR10e (slow: >=3 s moves, 2 s swing, 0.8 rad/s)
    config/sim.rviz            <- RViz config: arm model (/robot_description) + gripper model (/gripper/robot_description)
    launch/sim.launch.py       <- starts UR10e mock + Hand-E fake hardware + our RViz together
                                  (arg gripper_frequency_hz, default 10)
    tools/measure_gripper_latency.py <- open/close N times, prints command -> motion delay (sim + real)
  robotiq_hande_driver/        <- third-party, don't edit
  robotiq_hande_description/   <- third-party, don't edit
  test_pkg/                    <- old learning package
```

## Architecture
We reuse existing drivers; only the task logic is ours. `throw_node` is an action client for two actions:

| Job | Action | Type |
|---|---|---|
| Arm | `/scaled_joint_trajectory_controller/follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` |
| Gripper (sim, namespaced) | `/gripper/gripper_action_controller/gripper_cmd` | `control_msgs/action/ParallelGripperCommand` |

- Arm joints: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 (`_joint` suffix), radians. All waypoints go in ONE trajectory; `time_from_start` is cumulative.
- Gripper joint: `robotiq_hande_left_finger_joint`, range 0.0 (closed) – 0.025 m (open). Goal = `sensor_msgs/JointState` (name + position). Result has `stalled` / `reached_goal` (stalled=true on close = ball grasped).
- throw_node has NO built-in poses/timings: everything is a ROS parameter (`arm.*`, `gripper.*`, `poses.*`,
  `swing.release_velocity.*`, `timing.*`, `cycles`); poses/timings/velocities have no defaults -> always `--params-file`.
- Swing = ONE trajectory: windup (v=0, after `windup_hold`) -> release (v = `swing.release_velocity`) -> follow (v=0).
  Points with positions+velocities -> controller uses cubic splines. Only shoulder_lift/elbow/wrist_1 may move.
  Normal moves send one point with zero velocity -> smooth rest-to-rest, peak speed = 1.5 * distance / time.
- Startup checks simulate the splines: abort if the arm would overshoot windup/follow (need |v|*T <= 3*distance),
  if any planned speed > `arm.max_joint_velocity`, or if pan/wrist_2/wrist_3 differ between swing poses.
  Warns if |v|*T < 1.5*distance (speed peaks before release).
- Release trigger, `release.trigger` (both YAMLs, default `joint_states`):
  - `joint_states`: helper node `throw_node_release` with its OWN SingleThreadedExecutor in a background thread
    subscribes `/joint_states` (500 Hz) during the swing. `ReleasePredictor` (pure Python, unit-tested) takes
    shoulder_lift position + measured velocity; open point = release - v_measured * gripper.latency. If that is
    reached before the next message will be processed (period + processing delay), a one-shot timer fires at the
    predicted time and sends "open". Gap over the crossing -> send immediately (logged "no prediction").
  - `feedback` (old): FollowJointTrajectory feedback (20 Hz), open when past release - v_config * latency.
  - Both: only arm after seeing shoulder_lift on the windup side; both swing directions.
  - After every swing: `RELEASE ERROR` = send time - (time the arm REALLY passed the release pose, interpolated
    from /joint_states, - latency), in ms and mrad -> same yardstick for both triggers.
  - Mock, 2.5 rad/s (2026-12-15): joint_states +0.6..+2.8 ms (2-7 mrad), feedback +51..+52 ms (~130 mrad).
    Prediction itself is ~0.1 ms accurate; the rest is Python timer wake-up. Lab config: +0.6 ms at 0.78 rad/s.
- Abort (stop, leave robot where it is) on: rejected goal, arm status != SUCCEEDED or error_code != 0,
  gripper not opening, no gripper result within `gripper.timeout`. Ctrl+C cancels the running arm goal (arm holds).
- Grasp check: `stalled=true` = ball (controller reports this as ABORTED because `allow_stalling: false` -> handled as OK);
  closed without stall -> warning "NO BALL?" (always in sim). Gripper `goal_tolerance` is 10 mm: balls < ~20 mm
  would look like "no ball".

## How to run (simulation)
`~/.bashrc` sources `/opt/ros/jazzy` and `~/ros2_ws/install/setup.bash` automatically, so new terminals are ready.
```bash
# Terminal 1 (keep running) — RViz opens with arm + gripper on tool0
ros2 launch throw_robot sim.launch.py            # gripper loop 10 Hz like the real default
ros2 launch throw_robot sim.launch.py gripper_frequency_hz:=100   # or faster gripper loop

# Terminal 2
ros2 action list            # both actions above must be listed
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_sim.yaml
# single params can be overridden after it, e.g.  -p cycles:=1 -p gripper.latency:=0.05
```
Real robot (NUC): same command with `throw_lab.yaml` (first check its poses + gripper action name there!).
Only rebuild after changing launch/config files, setup.py, package.xml or adding files:
`cd ~/ros2_ws && colcon build --symlink-install --packages-select throw_robot` (then `source install/setup.bash` in already-open terminals, or open new ones).
Useful: `ros2 control list_controllers` (arm), `ros2 control list_controllers -c /gripper/controller_manager` (gripper).
Gripper delay: `python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20` (sim running; arm doesn't move).
On the NUC add `--action <gripper action> --joint-states <topic>` (default `/gripper/...` names are the sim ones).

## Git / GitHub
- Repo: `github.com/Zazamat16/ur10-Throw-Robot` (public), root = `~/ros2_ws/src/throw_robot`, branch `main`.
- Laptop pushes over SSH (`git@github.com:Zazamat16/ur10-Throw-Robot.git`, key `~/.ssh/id_ed25519`).
- NUC only clones/pulls over HTTPS (shared machine: no personal SSH key there; public repo needs no login).
- `~/ros2_ws/CLAUDE.md` = full private version (NOT in the repo). The repo copy is REDACTED (public repo):
  no supervisor name/email (-> "lab supervisor (IMI)"), no private email, no laptop/personal history.
  After editing, refresh the copy and check before committing (from ~/ros2_ws/src/throw_robot):
  `sed -e 's/M[o]ritz/lab supervisor (IMI)/g' -e 's/ (The old .l[e]robot. env[^)]*)//' ~/ros2_ws/CLAUDE.md > CLAUDE.md`
  `git grep -niE 'b[a]rten|m[o]ritz|kit[.]edu|[@]' -- . ':!test/test_*.py'` -> allowed hits only:
  git@github.com URLs, the noreply address (package.xml, setup.py) and this check line itself.
- Git identity (global): Azamat Katymgali <GitHub noreply address>, never the private email.
- Tests: `python3 -m pytest src/throw_robot/test/test_throw_logic.py` (from ~/ros2_ws, sourced).
  `test_flake8`/`test_pep257` (ament style) fail on existing code (docstring/import style only) -> TODO cleanup.

## Lab NUC setup (exact commands)
```bash
# once: ROS 2 Jazzy installed, ~/.bashrc has: source /opt/ros/jazzy/setup.bash
#                                            source ~/ros2_ws/install/setup.bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Zazamat16/ur10-Throw-Robot.git throw_robot   # HTTPS, folder name throw_robot
vcs import < throw_robot/team.repos           # robotiq_hande_driver (jazzy) + robotiq_hande_description (v0.2.0-jazzy)
cd ~/ros2_ws
# Shared lab PC: first only CHECK (no sudo), install nothing without the lab supervisor's OK.
rosdep update                                 # no sudo (user cache in ~/.ros/rosdep)
rosdep check --from-paths src --ignore-src --rosdistro jazzy   # no sudo: lists missing system packages
#   "All system dependencies have been satisfied" -> skip to colcon build
#   rosdep update fails with "no sources" -> rosdep was never initialised on this PC
# ASK FIRST (lab supervisor approves, then run):
#   sudo rosdep init                                                    # ASK FIRST, only if never initialised
#   rosdep install --from-paths src --ignore-src -y --rosdistro jazzy   # ASK FIRST, runs sudo apt install
colcon build --symlink-install
source install/setup.bash

# update later
cd ~/ros2_ws/src/throw_robot && git pull
cd ~/ros2_ws/src && vcs import < throw_robot/team.repos   # only if team.repos changed
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

# run (real robot)
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ROBOT_IP>   # TODO: IP + launch_rviz from lab supervisor (IMI)
# TODO gripper launch on the NUC: robotiq_hande_driver only ships a *preview* (fake hw) launch -> ask lab supervisor (IMI)
ros2 action list   # check arm + gripper action names; fix gripper.action in throw_lab.yaml if needed
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml
```

## Gotchas we already hit
- Packages "not found" -> the terminal wasn't sourced after a build; `source ~/ros2_ws/install/setup.bash` or open a new terminal (auto-sourced via `~/.bashrc`; on a fresh machine like the NUC add that line yourself).
- Miniforge/conda is still installed (only `base`, not auto-activated). Never build with any conda env active -> `conda deactivate` first.
- RViz only draws one URDF per RobotModel display; the gripper has its own description topic, so `config/sim.rviz` has a second RobotModel. TF is shared: the gripper URDF's root link is `tool0`.
- `ros2 control` needs `ros-jazzy-ros2controlcli`; gripper controller needs `ros-jazzy-parallel-gripper-controller` (the Hand-E driver does not declare it; our package.xml now lists both, so rosdep finds them).
- Running the UR launch and the gripper preview launch separately clashes (both use `/controller_manager` and `/robot_description`, hard-coded absolute in the gripper launch). That's why `sim.launch.py` puts the gripper under `/gripper/`.
- Gripper runs at 10 Hz by default: `update_rate: 10` in the driver's `hande_controller.yaml` + `frequency_hz` 10 in
  the URDF. `sim.launch.py gripper_frequency_hz:=N` sets both (update_rate via a parameter dict AFTER the yaml).
  `frequency_hz` is only used by the REAL driver (Modbus polling thread sleeps 1000/N ms); the fake hardware
  (`mock_components/GenericSystem`) ignores it -> in sim only update_rate matters.
- Gripper delay "open" sent -> /gripper/joint_states position changes (mock, 20 pairs each, 2026-12-15):
  10 Hz: mean 149 ms (102-198, std 30) | 50 Hz: 30 ms (21-40, std 6) | 100 Hz: 16 ms (11-21, std 3).
  = uniformly 1..2 control cycles (controller takes the goal in its next update, the mock shows the new position
  one read later): mean 1.5 cycles, std cycle/sqrt(12). At 10 Hz this dwarfs the 1-3 ms arm-side trigger error.
  Spread can't be compensated with gripper.latency (only the mean) -> higher rate is the real fix.
- Measuring delays: don't send right after spin_once() returns -> it returns just after a message arrived, so the
  command is always sent at the same phase of the other node's cycle (we got std 0.1 ms = fake precision).
  The tool sleeps a random 0-100 ms without spinning right before sending.
- `--symlink-install`: Python edits need no rebuild; new files / setup.py / package.xml changes do.
- package.xml deps use ROS package names (`parallel_gripper_controller`), not apt names.
- New executable = new `.py` file in `throw_robot/throw_robot/` + entry in `setup.py` `console_scripts` + rebuild.
- YAML floats need a dot: `timing.swing: 1` is an INTEGER and the node refuses it -> write `1.0`.
- Arm controller feedback is only 20 Hz (`action_monitor_rate: 20.0` in the UR driver's `ur_controllers.yaml`):
  a feedback-based release fires up to ~50 ms late -> that's why the default trigger is `/joint_states`.
- Mock `/joint_states`: 498 Hz (median 2.0 ms, gaps up to ~14 ms), velocities ARE filled in, ~0.5 ms after stamp.
- rclpy `MultiThreadedExecutor` + MutuallyExclusive callback group starved the /joint_states callback to ~3-50 Hz
  (group busy -> removed from wait set, executor only woke at our 0.1 s spin timeout). Fix: separate node +
  own SingleThreadedExecutor spinning in a thread. Join that thread before rclpy shutdown, else
  "terminate called without an active exception" (exit 250).
- An INACTIVE gripper controller still ACCEPTS goals but never answers -> without a timeout the node hangs forever.
- The scaled_joint_trajectory_controller slows/pauses with the pendant speed slider -> no timeout on arm results.
  At reduced speed the real release velocity is lower than the YAML value (latency compensation then too large).
- rclpy's default Ctrl+C handler shuts ROS down at once, so the arm goal could not be cancelled; throw_node uses
  `SignalHandlerOptions.NO` + its own KeyboardInterrupt handling and spins in 0.1 s steps.

## Rules for you (Claude Code)
- Don't edit third-party packages; change our package instead.
- Don't run `sudo` or install packages without asking me first.
- Long-running launches (`ros2 launch ...`) block the terminal: tell me to run them in my own terminal, you run the checks.
- Never commit `build/`, `install/`, `log/`.
- Before running anything on the real robot: slow trajectories (2–3 s) and low pendant speed first.

## Next steps
- [x] throw_node runs full cycle in sim with gripper visible (tested 2026-12-15, throw_sim + throw_lab in mock)
- [x] Move throw_node poses/timings/action names into YAML parameters
- [x] Feedback-based release instead of sleep
- [ ] First real test with throw_lab.yaml: replace placeholder poses with measured ones, verify gripper action name
- [x] Release precision on the arm side: /joint_states trigger with prediction (~1-3 ms instead of ~50 ms)
- [x] Gripper rate configurable in sim (`gripper_frequency_hz`) + `tools/measure_gripper_latency.py`
- [ ] Real gripper: ask lab supervisor which update_rate/frequency_hz the Hand-E Modbus link (115200 baud via
      tool flange /tmp/ttyUR) can sustain; run measure_gripper_latency.py on the NUC at 10 and the higher rate;
      put the mean into throw_lab.yaml gripper.latency (+ finger mechanics: slow-motion video)
- [x] GitHub SSH key + push `throw_robot` (pushed 2026-12-15, commit 46e97f5)
- [ ] Open questions for lab supervisor (IMI): NUC driver setup, gripper wiring (/tmp/ttyUR vs USB), gripper action name on NUC, gripper opening speed + controller rate
