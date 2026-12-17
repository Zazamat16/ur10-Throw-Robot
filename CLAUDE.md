# Throwing robot — ROS 2 workspace (KIT International Project, WS 2026/27)

UR10e arm + Robotiq Hand-E gripper that picks a ball and throws it at a target.
I (Azamat) am learning ROS 2 while building this: explain *why*, not only *what*, and keep steps small.

## Fixed versions — never use other distros
- Ubuntu 24.04, ROS 2 **Jazzy** (not Humble/Iron/Rolling; the Hand-E README still says humble in places, ignore that)
- Gripper driver: `robotiq_hande_driver`, `jazzy` branch; description `robotiq_hande_description` (tag v0.2.0-jazzy, pulled via vcs)
- This laptop = development + simulation. Real hardware is meant to run on the lab Intel NUC (same versions; we git pull + colcon build there).
  Exception so far: on 2026-12-16 the UR driver was started from this laptop (connection test only, see "Real robot status").

## Workspace
```
~/ros2_ws/src/
  throw_robot/                 <- OUR package (ament_python) = git repo root (GitHub, see below)
    README.md, team.repos      <- team.repos: third-party sources for `vcs import`
    CLAUDE.md                  <- COPY of ~/ros2_ws/CLAUDE.md (keep both in sync when editing)
    test/test_throw_logic.py   <- offline pytest: grasp check, spline maths, release predictor (no sim needed)
    throw_robot/move_arm.py    <- action client, moves arm through poses from YAML
    throw_robot/throw_node.py  <- the "brain": pick -> close -> wind-up -> swing -> open mid-swing -> loop
                                  (ThrowConfig = params + checks, shared with check_throw; ThrowNode = motion)
    throw_robot/check_throw.py <- validates a config WITHOUT moving (no action clients at all); run before throw_node
    config/poses.yaml          <- poses for move_arm (top key must be the node name)
    config/throw_sim.yaml      <- throw_node params for the mock (fast, gripper under /gripper/)
    config/throw_lab.yaml      <- throw_node params for the real UR10e (slow: >=3 s moves, 2 s swing, 0.8 rad/s)
    config/sim.rviz            <- RViz config: arm model (/robot_description) + gripper model (/gripper/robot_description)
    launch/sim.launch.py       <- starts UR10e mock + Hand-E fake hardware + our RViz together
                                  (args gripper_frequency_hz (default 10), start_at_lab_pose (default false))
    launch/lab.launch.py       <- REAL UR10e (ur_control + RViz) + REAL Hand-E (includes gripper.launch.py) in ONE
                                  launch; default = the tested 2-launch start (External Control + Play, generic
                                  calibration); gripper starts gripper_delay (10 s) AFTER the arm; optional args
                                  kinematics_params_file, headless_mode, robot_ip, gripper_frequency_hz, gripper_delay
    launch/gripper.launch.py   <- REAL Hand-E ONLY under /gripper (args robot_ip, gripper_frequency_hz); run NEXT TO
                                  the plain UR driver; lab.launch.py includes it
    config/sim_start_lab.yaml  <- mock start pose for start_at_lab_pose:=true (= real robot pose 2026-12-16)
    urdf/ur_sim_lab_start.urdf.xacro <- original UR xacro + that start pose (xacro: first arg value wins);
                                  passed to ur_control as description_file (generated URDF diffed: only
                                  the 6 initial_value lines differ)
    tools/measure_gripper_latency.py <- open/close N times, prints command -> motion delay (sim + real)
    tools/design_throw.py      <- OFFLINE throw designer (numpy/PyYAML/matplotlib, no ROS): target -> release pose,
                                  speed, joint velocities, windup/follow/times, YAML block, plot; inputs
                                  config/design_throw.yaml; tests test/test_design_throw.py (math in comments)
  robotiq_hande_driver/        <- third-party, don't edit
  robotiq_hande_description/   <- third-party, don't edit
  test_pkg/                    <- old learning package
```

## Architecture
We reuse existing drivers; only the task logic is ours. `throw_node` is an action client for two actions:

| Job | Action | Type |
|---|---|---|
| Arm | `/scaled_joint_trajectory_controller/follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` |
| Gripper (sim + lab, under /gripper) | `/gripper/gripper_action_controller/gripper_cmd` | `control_msgs/action/ParallelGripperCommand` |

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
- Interlock `arm.allow_real_robot` (default false, both YAMLs false): throw_node + move_arm read the latched
  `/robot_description` (TRANSIENT_LOCAL) BEFORE creating action clients; `hardware_kind()` (unit-tested) looks at the
  ros2_control `<hardware><plugin>`: mock_components/... = sim, anything else (ur_robot_driver/URPositionHardwareInterface)
  or no description within 5 s = real -> Abort unless `-p arm.allow_real_robot:=true` (command line, on purpose).
  check_throw prints `TARGET: SIMULATION / REAL ROBOT` and lists the refusal as NOT READY.
  Tested 2026-12-16: real description (fake publisher, domain 78) refused by throw_node/move_arm, true -> passes
  the guard; mock (domain 77) = SIM, full cycle OK; no description = UNKNOWN -> refused.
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
ros2 run throw_robot check_throw --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_sim.yaml   # 1. check (moves nothing)
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_sim.yaml   # 2. execute, only after READY
# single params can be overridden after it, e.g.  -p cycles:=1 -p gripper.latency:=0.05
```
Preview the LAB config in sim (arm starts where the real robot stands):
`ros2 launch throw_robot sim.launch.py start_at_lab_pose:=true`, then check_throw / throw_node with throw_lab.yaml
unchanged (since 2026-12-16 its gripper.action is /gripper/..., same in sim.launch.py and lab.launch.py).
NEVER run the sim while the real driver is up in the same ROS_DOMAIN_ID: same action names -> throw_node could
reach the real robot. Stop the real driver first (Claude tests in ROS_DOMAIN_ID=77, headless: env -u DISPLAY).
The sim knows nothing about the lab (table, walls, people): it proves the motion, not the clearances.
Real robot (NUC): same commands with `throw_lab.yaml` (first check its poses + gripper action name there!).
`check_throw` (exit 0 READY / 1 NOT READY) = same checks as throw_node (same code) + read-only live checks:
current arm position -> pick (speed, >180 deg turns), both actions found, their controllers active (Play pressed).
Prints all poses and every move in degrees. Uses node name `throw_node` (same YAML section) -> don't run it while
throw_node is running. After editing the YAML: just run check_throw again (no rebuild, see below).
Rebuild ONLY after: adding/renaming/deleting a file (new YAML, launch file, .py), setup.py, package.xml.
NOT after editing existing files (.py, .yaml, .launch.py): with --symlink-install, install/ -> build/ -> src/ are
symlinks, so the installed file IS the source file (checked 2026-12-16 with readlink -f).
`cd ~/ros2_ws && colcon build --symlink-install --packages-select throw_robot` (then `source install/setup.bash` in already-open terminals, or open new ones).
Useful: `ros2 control list_controllers` (arm), `ros2 control list_controllers -c /gripper/controller_manager` (gripper).
Gripper delay: `python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20` (sim running; arm doesn't move).
On the NUC add `--action <gripper action> --joint-states <topic>` (default `/gripper/...` names are the sim ones).

## Throw design tool (tools/design_throw.py, 2026-12-17)
`python3 tools/design_throw.py [--distance --height --angle --release-pose 6x --mode --kinematics FILE
--out-yaml F --evaluate PARAMS --no-plot]` (from src/throw_robot). Model: UR10e DH (or calibration file, URDF-style
chain; equal to 1e-9 m), ball point tcp_offset 0.157 along tool0; throwing plane = plane of the parallel
lift/elbow/wrist_1 axes (pan/wrist_2/wrist_3 from pick), offset e = 0.173 m from the base axis, target at
s = sqrt(D^2 - e^2); ballistics without drag, ball must come DOWN onto the target; planar 2x3 Jacobian,
velocity_mode minmax (min max|qd|/limit along the null-space line, exact via breakpoints) | lift_elbow | pinv;
windup/follow with CONSTANT acceleration (vT = 2D, middle of throw_node's 1.5D..3D rule, c3 = 0 -> straight line
in joint space), longest T within limits; transfer moves checked too + to_windup/to_pick from the reference
arm.max_joint_velocity; sensitivity to opening +-10/50 ms and slider 90/50 %.
Constraints that matter: release.min_flight_distance (default 1.0 m; without it the optimum just reaches out and
drops the ball in front of the target: 1.5 m is nearly within reach), limits.min_height 0.10, max_behind 0.40,
min_self_distance 0.15, joint_acceleration 5 rad/s^2 (OUR choice, not a UR spec), tool_speed 3 m/s.
RESULTS (nominal, 1.5 m target at table height, 30 deg):
- Best: release lift -0.29 elbow -2.19 (elbow FLIPPED vs pick +2.13 -> ~276 deg elbow turn on the transfer,
  through the stretched arm; check_throw warns "one turn off?" - here it is real), 2.86 m/s, 58 % of joint limits,
  swing 0.55 s, follow 0.70 s, to_windup 7.5 s, needs arm.max_joint_velocity >= 1.9 (supervisor decision).
  Validated: check_throw "Config OK" (with -p arm.max_joint_velocity:=1.9; refused at 1.0), full throw_node cycle
  in the mock (domain 77) exit 0, measured release 1.192 rad/s vs 1.199 planned, release error +0.68 ms.
- Elbow kept up (search.elbow [0, 3.14]): min_flight 0.6 m feasible (1.3-1.9 m/s, 65-90 %), 0.8 m only at 45 deg,
  1.0 m impossible (forward-UP from above the shoulder needs the small joints at ~150 % of their limits).
- Sensitivity (best design): opening -50/+50 ms -> -43/+4 cm; slider 90 % -> -19 cm, 50 % -> -87 cm.
  -> throws only at 100 % slider; gripper spread +-47 ms (10 Hz) is the dominant error.
- Current throw_lab.yaml (--evaluate): 0.49 m/s at +2 deg from 1.34 m, lands 0.92 m from the base axis
  (matches the hand calculation of 2026-12-16); at 33 % slider 0.75 m.
Open decision (with the supervisor): elbow flip (or teach an elbow-down pick) for 1.5 m throws vs short
elbow-up throws; raising arm.max_joint_velocity for the swing.

## Git / GitHub
- Repo: `github.com/Zazamat16/ur10-Throw-Robot` (public), root = `~/ros2_ws/src/throw_robot`, branch `main`.
- Laptop pushes over SSH (`git@github.com:Zazamat16/ur10-Throw-Robot.git`, key `~/.ssh/id_ed25519`).
- NUC only clones/pulls over HTTPS (shared machine: no personal SSH key there; public repo needs no login).
- `~/ros2_ws/CLAUDE.md` = full private version (NOT in the repo). The repo copy is REDACTED (public repo):
  no supervisor name/email (-> "lab supervisor (IMI)"), no private email, no laptop/personal history.
  After editing, refresh the copy and check before committing (from ~/ros2_ws/src/throw_robot):
  `sed -e 's/M[o]ritz/lab supervisor (IMI)/g' -e 's/ (The old .l[e]robot. env[^)]*)//' -e '/p[r]ivate-start/,/p[r]ivate-end/d' ~/ros2_ws/CLAUDE.md > CLAUDE.md`
  (the last part deletes the private block: robot IP, laptop name/interface).
  `git grep -niE 'b[a]rten|m[o]ritz|kit[.]edu|[@]' -- . ':!test/test_*.py'` -> allowed hits only:
  git@github.com URLs, the noreply address (package.xml, setup.py) and this check line itself.
  GATE before every commit (fails on any hit, so the commit only runs when clean; patterns written with [..] so
  this line does not match itself; laptop name pattern is the full name, not just its first 4 letters, which also
  match the public GitHub username):
  `git add -A && ! git grep --cached -niE 'b[a]rten|m[o]ritz|kit[.]edu|p[r]ivaterelay|y[a]paq|z[a]za-laptop|e[n]p2s0' && ! git grep --cached -nE '192[.]168[.]' -- . ':!launch/lab.launch.py' ':!launch/gripper.launch.py' && git commit ...`
  The robot IP is PUBLIC only as the robot_ip default in launch/lab.launch.py and launch/gripper.launch.py (my
  decision 2026-12-16: private lab network address, low risk); everywhere else the lab LAN addresses stay out of
  the repo (gate exceptions = those two files).
- Git identity (global): Azamat Katymgali <GitHub noreply address>, never the private email.
- Tests: `python3 -m pytest src/throw_robot/test/` (from ~/ros2_ws, sourced): test_throw_logic.py (17) +
  test_design_throw.py (11, ~25 s: coarse searches).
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

# run (real robot) -- pendant checklist first (below)
# once per robot: factory calibration (keep the file, NOT in the repo)
ros2 launch ur_calibration calibration_correction.launch.py robot_ip:=<ROBOT_IP> target_filename:=$HOME/ur10e_calibration.yaml
# Terminal 1: UR driver + Hand-E (socat over the tool flange) + RViz, then Play (ExternalControl.urp) on the pendant.
# Gripper fingers may move on start!
ros2 launch throw_robot lab.launch.py kinematics_params_file:=$HOME/ur10e_calibration.yaml   # file optional
ros2 action list   # arm action + /gripper/gripper_action_controller/gripper_cmd
ros2 control list_controllers -c /gripper/controller_manager   # gripper_action_controller active?
ros2 run throw_robot check_throw --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
# allow_real_robot:=true ONLY once the lab supervisor allows motion; without it both refuse the real arm
```

## Pendant checklist (from the IMI wiki; check before the drivers)
- [ ] Only for headless_mode:=true: robot in **Remote Control** mode. Default: ExternalControl.urp + Play.
- [ ] Installation -> General -> **Tool I/O**: Controlled by **User**; Communication Interface: baud **115200**,
      parity **None**, stop bits **One**, RX idle chars **1.5**, TX idle chars **3.5**.
- [ ] **RS485 URCap installed** (tool RS485 <-> TCP port 54321, what socat connects to).
- [ ] **Robotiq URCap NOT installed** (it would talk to the gripper itself and fight our driver).
- [ ] Speed slider low for first runs.

## Real robot status (2026-12-16)
**Motion ONLY with the lab supervisor present and agreeing** (first supervised motion test 2026-12-16, see below).
Without them: only connecting + read-only checks. Claude never sends goals to the real robot itself.

### Working real-robot start (used 2026-12-16 with lab supervisor (IMI)) -- all terminals: `export ROS_DOMAIN_ID=30`
```bash
export ROS_DOMAIN_ID=30          # EVERY terminal (lab setting, NOT in ~/.bashrc); check: echo $ROS_DOMAIN_ID
# Pendant: robot ON + brakes released (RUNNING), gripper checklist, load ExternalControl.urp, slider low
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ROBOT_IP>    # T1, then Play on pendant
ros2 launch throw_robot gripper.launch.py                                                 # T2, wait "Hand-E successfully activated"
ros2 run throw_robot check_throw --ros-args --params-file ~/ros2_ws/src/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 5                  # gripper only
ros2 run throw_robot throw_node  --ros-args --params-file ~/ros2_ws/src/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
# stop: Ctrl+C throw_node -> Ctrl+C gripper -> Stop on pendant -> Ctrl+C UR driver
```
ONE-terminal alternative (supervisor's suggestion, 2026-12-16): `ros2 launch throw_robot lab.launch.py` (then Play)
= the same T1 + T2 programs. Tested here (domain 79, fake IP): its /robot_description is IDENTICAL to the plain
ur_control launch (headless_mode False, default_kinematics); gripper part starts socat.
FIRST LAB TRY 2026-12-16 FAILED (nothing moved): gripper activated 2 s after start (before Play) -> Modbus write
failed -> gripper CM died -> its spawner waited forever holding the PC-wide spawner lock -> UR spawner gave up
("Failed to acquire lock") -> no joint_state_broadcaster / scaled_jtc -> throw_node "action server not found".
Fixed (tested offline): gripper_delay 10 s, gripper spawner --controller-manager-timeout 15, gripper CM death ->
pkill its socat, then shut down the whole launch. Open question: does Hand-E activation need Play first?
If it fails again: Play faster or gripper_delay:=20, else use the 2-terminal start.
SECOND LAB TRY 2026-12-16 with these fixes: WORKS on the real robot (user report) -> lab.launch.py = main way.

### First supervised real test (2026-12-16, lab supervisor present, slider ~33 %, no ball) -> everything worked
- check_throw: TARGET REAL ROBOT, READY (after the discovery-wait fix below).
- Real gripper delay, 10 Hz, 5 pairs (measure_gripper_latency.py): open mean 250 ms (207-323, std 47, median 227),
  close 287 ms (225-368, std 67, median 250); final positions open 24.7 mm, closed 0.5 mm.
  ~100 ms more than the 10 Hz mock (149 ms): Modbus over tool flange + socat + finger mechanics.
- throw_node full cycle with throw_lab.yaml (computed poses): all moves OK, no collision. Times ~3x the plan
  (swing 12.2 s instead of 4 s, release at 0.26 rad/s instead of 0.8) = speed scaling ~33 %. RELEASE ERROR
  +0.60 ms = 0.2 mrad. NO BALL? (no ball; fingers closed to 3.0 mm, reached_goal with 10 mm tolerance).
- gripper.latency still 0.0 -> fingers start opening ~0.25 s after the release pose: ~0.065 rad late at 0.26 rad/s,
  ~0.2 rad (11 deg) at full 0.8 rad/s. Candidate: gripper.latency 0.25 (better: measure -n 20 first). Spread
  +-47 ms can't be compensated -> higher gripper_frequency_hz is the real fix (ask lab supervisor (IMI) what the flange link takes).

What was done (my exact steps):
1. Network: Ubuntu Settings -> Network -> Wired, IPv4 manual: laptop IP in the robot's subnet (see private notes).
2. Pendant: loaded the External Control program (`ExternalControl.urp`), not started (program state STOPPED).
3. Terminal (only this, nothing else):
   ```bash
   cd ~/ros2_ws
   source install/setup.bash
   ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ROBOT_IP>   # opens RViz too
   ```

Read-only checks Claude ran (nothing moved, nothing changed):
- Robot mode RUNNING, safety NORMAL, loaded `/programs/ExternalControl.urp`, program STOPPED, speed scaling 0.0.
- `scaled_joint_trajectory_controller` INACTIVE (program not playing) -> any arm goal would be rejected now.
- Robot pose at that time: [4.4364, -1.8275, 1.8392, -1.5674, 4.7338, 3.0829] (YAML order) -> shoulder_pan, wrist_2,
  wrist_3 are in other "turns" than the sim placeholders (0.0 / -1.57 / 0.0): placeholder windup from there =
  255 deg base turn + full wrist_2 turn. Speed check would refuse it; never "fix" by making timings longer.
- No gripper driver running (no gripper action) -> throw_node would abort after 10 s.
- A leftover `dashboard_client` process from an earlier launch attempt was running twice (kill the old PID).

Before the first motion (when allowed):
- [x] Fixed typo in throw_lab.yaml pick: `3,0892328` -> `3.0892328` (comma made it 7 values; 2026-12-16).
- [x] windup/release/follow in throw_lab.yaml COMPUTED (2026-12-16, forward kinematics with UR10e DH params +
  Hand-E length 0.157 m, whole cycle simulated incl. splines): windup [4.45,-2.30,1.50,...], release lift -1.60
  elbow 0.80, follow -1.20/0.40; pan/wrist_1/wrist_2/wrist_3 = pick. Fingertips >= 1.17 m above pick height during
  swing/follow, transfers never below pick height, max 0.39 m behind the base axis (incl. elbow), 1.13 m in
  front, wrist >= 0.51 m from upper arm, fingertip <= 0.71 m/s, ball released 1.34 m high, lands ~0.9 m in front.
  Gentle toss (0.5 m/s, ~horizontal): lift + and elbow - cancel, forearm angle stays constant -> calm motion.
  Trade-off found: a forward-UP release (30-40 deg) needs >= 0.57 m behind the base at 0.8 rad/s (overhand with
  still elbow: ~1 m behind) -> not chosen for the first test. check_throw READY in sim; full throw_node cycle in
  the mock from the lab start pose: exit 0, release error +0.5 ms.
  Still to do on the real robot: verify these poses at LOW pendant speed (table/cell clearance unknown to the sim).
- Measure windup/release/follow on the pendant; keep shoulder_pan/wrist_2/wrist_3 equal to pick.
  Rules (check_throw enforces them): shoulder_lift one direction windup -> release -> follow; with 0.8 rad/s,
  2 s swing, 1 s follow: >= 0.53 rad windup->release and >= 0.27 rad release->follow (also elbow if it moves);
  release_velocity sign = direction of motion; elbow going back and forth -> its velocity 0.0.
  Read poses in YAML order with (NOT `ros2 topic echo /joint_states`: that lists elbow first):
  ```bash
  python3 -c "
  import rclpy; from rclpy.wait_for_message import wait_for_message; from sensor_msgs.msg import JointState
  rclpy.init(); ok, m = wait_for_message(JointState, rclpy.create_node('pose_reader'), '/joint_states', time_to_wait=5.0)
  d = dict(zip(m.name, m.position)); J = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
  print('[' + ', '.join(f'{d[j]:.4f}' for j in J) + ']')"
  ```
- poses.yaml (move_arm) also still has sim values -> don't use move_arm on the real robot either.
- `check_throw` with throw_lab.yaml until READY (read-only, allowed now; YAML edits need no rebuild).
  2026-12-16 with the placeholder poses: NOT READY, "wrist_2 turns 360 deg" + base 255 deg (as expected).
- Pendant checklist (above), Remote Control mode, then lab.launch.py (headless: NO Play / External Control needed;
  the arm controller is active as soon as the driver connects -> the allow_real_robot interlock matters).
  Check `ros2 control list_controllers`: scaled_joint_trajectory_controller active; gripper controller active.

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
- `--symlink-install`: edits to existing files (Python, YAML, launch) need no rebuild; new/renamed files,
  setup.py and package.xml changes do (colcon must create new links / entry points).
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
- throw_node starts its release thread in the constructor: if the constructor aborts (e.g. action server not
  found), main() has no node to clean up -> the constructor must stop + join the thread itself (else exit 250).
- NEAR MISS 2026-12-16: during the sim demo the real driver was restarted (and its arm controller was ACTIVE) while
  the sim was stopped; throw_node with throw_lab.yaml connected to the REAL arm and only aborted because no gripper
  action existed (it waits for both servers before the first goal). Same action names in sim and real -> nothing
  told them apart. Fix: `arm.allow_real_robot` interlock. Tell sim from real: check_throw TARGET line, or the
  `current` pose (sim start 4.4364..., real 4.4348...).
- Hand-E over the tool flange (lab.launch.py): the hardware PLUGIN forks socat itself in on_init
  (`socat pty,link=/tmp/ttyUR,raw,ignoreeof,waitslave tcp:<ip>:54321`, socat_manager.cpp, then sleeps 1 s), as a
  child of /gripper/ros2_control_node -> namespace irrelevant (file path + TCP). /tmp/ttyUR exists once per PC ->
  UR driver's use_tool_communication must stay false (it would start its own socat on the same path).
  Log "Connected" (on_configure) only means the local pty opened, NOT that the gripper answered.
  on_activate sends reset + activate (Robotiq activation) -> fingers may move on driver start.
  Tested 2026-12-16 with robot_ip:=192.0.2.1 (TEST-NET, unreachable), domain 79: socat started by the gripper
  ros2_control_node, activation failed, then that ros2_control_node DIED (exit -6) -> no gripper = dead gripper CM,
  restart the launch. kinematics_params_file (optional since 2026-12-16, default ur_description's
  default_kinematics.yaml like plain ur_control) reaches ur_rsp's xacro.
- ur_control arg is `headless_mode` (not `headless`); `kinematics_params_file` is declared in the included
  ur_rsp.launch.py but can be passed to ur_control (launch configurations reach nested includes).
- Lab terminals use ROS_DOMAIN_ID=30 (set by hand, not in ~/.bashrc). A terminal without it sees no robot
  (throw_node: UNKNOWN -> refuses; safe but confusing). Claude's read-only checks also need `export ROS_DOMAIN_ID=30`.
- Hand-E driver's OWN launch + UR driver = gripper action disappears (both use absolute /controller_manager and
  /robot_description; PushRosNamespace can't fix absolute names) -> use launch/gripper.launch.py (starts the same
  3 driver programs itself under /gripper, spawner pointed at /gripper/controller_manager).
- Spawners share ONE lock file per PC (~/.ros/locks/ros2-control-controller-spawner.lock) and by default
  (--controller-manager-timeout 0) wait FOREVER for their controller manager while holding it -> a spawner whose
  CM died blocks every other spawner (UR's "Failed to acquire lock in 20 seconds", 5 tries, then exit 1).
  gripper.launch.py therefore passes --controller-manager-timeout 15.
- A crashed (exit -6) gripper ros2_control_node leaves its socat ORPHANED (parent = systemd), still connected to
  <robot_ip>:54321. gripper.launch.py pkills it (SIGTERM -> socat removes /tmp/ttyUR) BEFORE emitting Shutdown
  (Shutdown right away SIGINTs pkill before it runs: seen in the test). By hand: pkill -f "socat pty,link=/tmp/ttyUR"
- check_throw said "gripper action not found" while it existed: it waited only ~1.5 s for discovery (fresh process,
  second controller manager discovered later). Fix 2026-12-16: poll up to 10 s for both actions.
- Speed-check failure with a joint turning > 180 deg: the pose is probably one turn (2*pi) off. Never "fix" it with
  longer timings; the messages say so.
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
- Real robot: until the lab supervisor allows motion, only read-only checks (`ros2 control list_controllers`,
  `ros2 action list`, topic echo, dashboard `get_*`/`program_state` services). Never send goals, never call
  dashboard play/stop/power services.

## Next steps
- [x] throw_node runs full cycle in sim with gripper visible (tested 2026-12-15, throw_sim + throw_lab in mock)
- [x] Move throw_node poses/timings/action names into YAML parameters
- [x] Feedback-based release instead of sleep
- [x] Connected laptop to the UR10e + UR driver running (2026-12-16, no motion; see "Real robot status")
- [x] check_throw: validate configs without motion (2026-12-16)
- [x] launch/lab.launch.py: real UR + real Hand-E in one launch (2026-12-16, tested with fake IP; default External
      Control like the tested 2-launch start; works on the robot since the gripper_delay fix, 2026-12-16)
- [ ] Extract the robot calibration (ur_calibration) -> kinematics_params_file
- [x] First real test with throw_lab.yaml (2026-12-16, supervised, ~33 % speed, no ball): full cycle OK,
      real gripper activated + measured (open ~250 ms at 10 Hz)
- [ ] gripper.latency: measure -n 20, then set (~0.25 s); ask lab supervisor (IMI) about a higher gripper_frequency_hz
- [ ] First throw WITH a ball (supervised); then raise the slider in small steps
- [x] Re-run the full throw_node cycle in the mock after the ThrowConfig refactor (2026-12-16, domain 77)
- [ ] Show the lab motion to the lab supervisor in RViz (sim.launch.py start_at_lab_pose:=true)
- [x] tools/design_throw.py: offline throw designer + tests (2026-12-17); best 1.5 m design runs in the mock
- [ ] Decide with the supervisor: elbow flip vs elbow-up short throws; max_joint_velocity for the swing;
      then: design -> check_throw -> sim -> real at low speed (but throws only work at 100 % slider!)
- [x] Release precision on the arm side: /joint_states trigger with prediction (~1-3 ms instead of ~50 ms)
- [x] Gripper rate configurable in sim (`gripper_frequency_hz`) + `tools/measure_gripper_latency.py`
- [ ] Real gripper: ask lab supervisor which update_rate/frequency_hz the Hand-E Modbus link (115200 baud via
      tool flange /tmp/ttyUR) can sustain; run measure_gripper_latency.py on the NUC at 10 and the higher rate;
      put the mean into throw_lab.yaml gripper.latency (+ finger mechanics: slow-motion video)
- [x] GitHub SSH key + push `throw_robot` (pushed 2026-12-15, commit 46e97f5)
- [ ] Open questions for lab supervisor (IMI): gripper opening speed + controller rate (gripper wiring answered by the IMI wiki:
      tool flange RS485 via RS485 URCap + socat, see Pendant checklist)
