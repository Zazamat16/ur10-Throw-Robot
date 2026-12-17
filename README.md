# throw_robot

ROS 2 **Jazzy** package (Ubuntu 24.04) for a UR10e arm with a Robotiq Hand-E gripper. The robot picks up a ball, swings the arm and opens the gripper mid-swing to throw the ball at a target.
KIT International Project, WS 2026/27.

The drivers are existing packages (UR driver, Hand-E driver). This package only contains the task logic:

| File | Purpose |
|---|---|
| `throw_robot/throw_node.py` | Throw cycle: pick → close → windup → swing → release mid-swing → back to pick |
| `throw_robot/check_throw.py` | Checks a throw config without moving anything: run it before `throw_node` |
| `throw_robot/move_arm.py` | Moves the arm through poses from `config/poses.yaml` (for testing poses) |
| `config/throw_sim.yaml` | `throw_node` parameters for the simulation |
| `config/throw_lab.yaml` | `throw_node` parameters for the real robot: slow and safe |
| `launch/sim.launch.py` | UR10e mock hardware + fake Hand-E (under `/gripper`) + RViz |
| `launch/gripper.launch.py` | Real Hand-E only (under `/gripper`): start it next to the plain UR driver |
| `launch/lab.launch.py` | Real UR10e driver + real Hand-E via the tool flange (under `/gripper`) + RViz, in one launch |
| `config/sim_start_lab.yaml`, `urdf/ur_sim_lab_start.urdf.xacro` | Start the simulated arm where the lab robot stands (`start_at_lab_pose:=true`) |
| `team.repos` | Third-party source packages, imported with `vcs import` |
| `test/test_throw_logic.py` | Offline tests: grasp check, swing spline maths, release predictor |
| `tools/design_throw.py` + `config/design_throw.yaml` | Offline throw designer (no ROS): target → release pose, speed, joint velocities, windup/follow, YAML block, plot |
| `test/test_design_throw.py` | Tests of the designer: kinematics, Jacobian, ballistics, velocity choice, spline rule, search |
| `tools/measure_gripper_latency.py` | Measures the gripper delay from command to finger motion (simulation and real gripper) |

## Build

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Zazamat16/ur10-Throw-Robot.git throw_robot
vcs import < throw_robot/team.repos          # Hand-E driver + description
cd ~/ros2_ws
rosdep update                                                  # no sudo
rosdep check --from-paths src --ignore-src --rosdistro jazzy   # no sudo: only lists missing packages
colcon build --symlink-install
source install/setup.bash
```

If `rosdep check` reports missing packages, install them:
`rosdep install --from-paths src --ignore-src -y --rosdistro jazzy` (uses `sudo apt`).
If `rosdep update` says there are no sources, rosdep was never set up on that machine, and `sudo rosdep init` comes first.
**On the shared lab NUC, ask first:** run `sudo rosdep init` and `rosdep install` only after the lab supervisor has approved.

Don't build with a conda environment active (`conda deactivate` first).

**When to rebuild:** thanks to `--symlink-install`, the installed files are links to the files in `src/`. So editing an existing file (`.py`, `.yaml`, `.launch.py`) takes effect immediately. Rebuild (`colcon build --symlink-install --packages-select throw_robot`) only after adding, renaming or deleting a file, or after changing `setup.py` or `package.xml`.

## Run in simulation

```bash
# Terminal 1: keep it running. RViz shows the arm and the gripper.
ros2 launch throw_robot sim.launch.py
# optional: a faster gripper loop (default 10 Hz, same as the real driver)
#   ros2 launch throw_robot sim.launch.py gripper_frequency_hz:=100

# Terminal 2
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_sim.yaml
```

You can override single parameters after the params file, e.g. `-p cycles:=1 -p gripper.latency:=0.05`.

### Preview the lab motion in simulation
This runs the real robot's config (`throw_lab.yaml`) on the simulated arm, so you can see the motion before the real test. Never run the simulation while the real robot driver is running: both use the same action names, so a command could reach the real robot. Stop the real driver first, or use a separate `ROS_DOMAIN_ID`.

```bash
# Terminal 1: the arm starts where the lab robot stands (config/sim_start_lab.yaml)
ros2 launch throw_robot sim.launch.py start_at_lab_pose:=true

# Terminal 2: the lab config, unchanged (sim and lab both put the gripper under /gripper)
ros2 run throw_robot check_throw --ros-args --params-file ~/ros2_ws/src/throw_robot/config/throw_lab.yaml
ros2 run throw_robot throw_node  --ros-args --params-file ~/ros2_ws/src/throw_robot/config/throw_lab.yaml
```

The simulation shows the robot's motion: its path, its speeds, and where it starts and stops. It does not know the lab: tables, walls, cables and people are not modeled, and the simulated arm moves through anything. Clearances in the real cell must still be checked on the real robot, at low pendant speed.
In simulation `NO BALL?` is always logged, because the fake gripper has no ball.

## Run on the real robot

Go through the [pendant checklist](#pendant-checklist) first. If your lab uses a ROS domain, set it in **every** terminal (e.g. `export ROS_DOMAIN_ID=30`).

**Option A (one launch, recommended):** load `ExternalControl.urp` on the pendant, then:
```bash
ros2 launch throw_robot lab.launch.py      # terminal 1: arm + gripper + RViz, then press Play on the pendant
```
By default this starts exactly the same programs as Option B, in one terminal. The arm description is identical to the plain UR launch (checked). The gripper starts 10 s after the arm (`gripper_delay`), the same order as Option B; press Play within that time. Arm and gripper logs are mixed, so look for `Hand-E successfully activated`. If the gripper fails to activate, the whole launch stops with `GRIPPER DRIVER STOPPED`: check the pendant and start it again. If it fails again, try `gripper_delay:=20` or use Option B.

**Option B (two launches, used for the first real test):** start the plain UR driver (External Control program on the pendant, then Play), and the gripper next to it:
```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ip>   # terminal 1, then press Play
ros2 launch throw_robot gripper.launch.py                                        # terminal 2: wait for "Hand-E successfully activated"
```
Don't start the Hand-E driver's own launch file next to the UR driver. It uses the absolute names `/controller_manager` and `/robot_description`, the same names the UR driver uses. A namespace can't change absolute names, so the gripper action disappears. `gripper.launch.py` starts the same driver programs under `/gripper` instead.

Options of `lab.launch.py` (all optional):
- **`kinematics_params_file:=<file>`** sets this robot's factory calibration. Without it, UR's generic calibration is used, the same as the plain UR launch. Extract the real one once, with the robot connected, and keep the file:
  ```bash
  ros2 launch ur_calibration calibration_correction.launch.py robot_ip:=<ip> target_filename:=$HOME/ur10e_calibration.yaml
  ```
- **`headless_mode:=true`** makes the driver send the robot program itself, so there's no External Control program on the pendant. The robot must then be in **Remote Control** mode, and the arm controller becomes active as soon as the driver connects. The default is `false` (External Control + Play, as tested).
- **`robot_ip:=<ip>`** sets the robot address.
- **The gripper is reached through the tool flange.** The Hand-E driver's hardware plugin starts `socat` itself, which links `/tmp/ttyUR` to `<robot_ip>:54321`. `use_tool_communication` stays `false`, so the UR driver doesn't start a second socat on the same path.
- **⚠️ The gripper fingers may move when the driver starts.** On startup the Hand-E driver sends the Robotiq activation sequence (reset + activate). Keep the fingers empty and your hands away.
- **`gripper_frequency_hz`** (default 10) sets the Modbus polling rate and the gripper controller rate.

Then, in terminal 2:

```bash
ros2 action list   # the arm action and /gripper/gripper_action_controller/gripper_cmd must be listed
# 1. check only: never sends a motion command (exit code 0 = READY, 1 = NOT READY)
ros2 run throw_robot check_throw --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
# 2. execute: only after check_throw printed READY, with the same params file
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml -p arm.allow_real_robot:=true
```

**`arm.allow_real_robot`** is a safety interlock. At startup, `throw_node` and `move_arm` read `/robot_description` and look at the ros2_control hardware plugin:
- `mock_components/GenericSystem` means simulation; it may be moved.
- Anything else, such as `ur_robot_driver/URPositionHardwareInterface`, means the real robot. If no description arrives at all, the robot counts as real too.

The real robot is moved only with `-p arm.allow_real_robot:=true`. Both YAML files say `false`, so the flag is set on the command line, on purpose, each time. `check_throw` shows the target at the top of its live checks (`TARGET: SIMULATION` or `TARGET: REAL ROBOT`).

### What `check_throw` checks
`check_throw` runs exactly the same config checks as `throw_node` (it uses the same code). It also prints all poses and every move in degrees.

If the robot driver is running, it adds some live checks. These only read; it has no way to send a motion command:
- **First move:** the move from the robot's current position to pick is checked against the speed limit.
- **Big turns:** it warns if any joint would turn more than 180°. That usually means a pose was recorded one full turn (360°) off.
- **Actions and controllers:** it checks that the arm and gripper actions exist and that their controllers are active, i.e. that Play has been pressed on the pendant.

Re-run it after every change to the YAML. Editing an existing YAML needs no rebuild (see Build). Don't run it while `throw_node` is running: both use the node name `throw_node`.

### How the node keeps the robot safe
- **Checks before the robot moves.** The node calculates every planned move first. It does not start if a joint would go faster than `arm.max_joint_velocity`, if the swing would overshoot the windup or follow pose, or if shoulder_pan or wrist_2/3 would move during the swing.
- **Simulation unless told otherwise.** Without `arm.allow_real_robot:=true` it refuses to move a real arm (see above). It checks this before it creates any action client.
- **Stops on any error.** A rejected goal, an arm error, a gripper that doesn't open, or a gripper that doesn't answer within `gripper.timeout` stops the node. The robot stays where it is.
- **Ctrl+C stops the arm.** It cancels the running arm goal, and the arm stops and holds its position.

## Pendant checklist
Check these on the teach pendant before you start the drivers:
- [ ] Only with `headless_mode:=true`: the robot is in **Remote Control** mode. Otherwise load `ExternalControl.urp` and press Play after the driver has started.
- [ ] **Installation → General → Tool I/O:** *Controlled by* is set to **User**.
- [ ] **Tool I/O communication interface:** baud rate **115200**, parity **None**, stop bits **One**, RX idle chars **1.5**, TX idle chars **3.5**.
- [ ] The **RS485 URCap** is installed. It forwards the tool RS485 to TCP port 54321.
- [ ] The **Robotiq URCap** is **not** installed. It would talk to the gripper itself and conflict with our driver.
- [ ] The speed slider is low for the first runs.

## Safety rules for the first lab test
1. **Verify the poses first, then run `check_throw` until it prints READY.** `pick` was measured on the robot. `windup`, `release` and `follow` were computed with forward kinematics and tested in simulation (`start_at_lab_pose:=true`), but not yet on the real robot. The simulation doesn't know the cell, so check every pose against the real table, walls and cables at low pendant speed.
2. **Check the gripper action** with `ros2 action list`: `lab.launch.py` provides `/gripper/gripper_action_controller/gripper_cmd`, which is what `throw_lab.yaml` expects.
3. **Start slow.** Set the pendant speed slider low, run only 1 cycle, use `throw_lab.yaml` unchanged, and test without a ball first.
4. **Keep everyone out of reach.** Keep the e-stop in hand and nobody inside the robot's reach. Also keep the throwing direction clear. Ctrl+C is a convenience, the e-stop is the real safety.
5. **Raise speeds in small steps.** Change only `swing.release_velocity` and `timing.*`, never `arm.max_joint_velocity` first. Never use `throw_sim.yaml` on the real robot: its swing (2.5 rad/s) is faster than the UR10e shoulder can go (2.09 rad/s).
6. **Keep `gripper.latency: 0.0`** until it has been measured.

## Designing a throw (offline)
`tools/design_throw.py` computes a swing for a target, using plain Python (numpy, PyYAML, matplotlib for the plot). It needs no ROS and moves nothing. Its inputs are in `config/design_throw.yaml`; command-line options override them:
```bash
cd ~/ros2_ws/src/throw_robot
python3 tools/design_throw.py                                  # target 1.5 m, 30 deg: search the release pose
python3 tools/design_throw.py --distance 1.8 --angle 35 --out-yaml /tmp/throw_designed.yaml
python3 tools/design_throw.py --release-pose 4.45 -1.6 0.8 -2.39 4.71 3.0892   # check one release pose
python3 tools/design_throw.py --evaluate config/throw_lab.yaml # where does an existing config throw?
python3 tools/design_throw.py --kinematics ~/ur10e_calibration.yaml            # this robot's calibration
```
What it does (the math is explained in the comments, for the report):
1. **Forward kinematics** from the UR10e DH parameters, or from a `ur_calibration` file (both are checked against each other in the tests). The ball point is `tool.tcp_offset` (0.157 m, the Hand-E fingertips) along tool0.
2. **Throwing plane.** shoulder_lift, elbow and wrist_1 have parallel axes. With shoulder_pan and wrist_2/wrist_3 fixed (taken from the pick pose), the swing and the ball's flight stay in one vertical plane. That plane is offset ~0.17 m sideways from the base axis.
3. **Ballistics without drag:** the release speed that hits the target, coming down onto it.
4. **Planar Jacobian** (2 equations, 3 joints). `velocity_mode` chooses the joint velocities:
   - `minmax`: lowest worst-case use of the joint speed limits;
   - `lift_elbow`: wrist_1 stays still;
   - `pinv`: minimum norm.
5. **Swing timing that throw_node accepts.**
   - Windup and follow use constant acceleration (`windup = release − v·T/2`, `follow = release + v·T_f/2`). This is the middle of throw_node's rule `1.5·D ≤ v·T ≤ 3·D`, and the speed peaks exactly at the release.
   - The swing and follow times are the longest ones that keep the limits: joint speeds and accelerations, tool speed, min height, max distance behind the base, distance to the upper arm, and gripper latency < T/2.
   - The transfer moves pick → windup and follow → pick are checked too, and get long enough times.
6. **Sensitivity:** how far the ball misses if the gripper opens ±10/±50 ms early or late, or if the speed slider is at 90/50 %.
7. **Output:**
   - a block to paste into `throw_lab.yaml`;
   - optionally a complete params file (`--out-yaml`);
   - a plot of the arm, the ball point path and the ball path (`design_throw.png`).

**Results so far (nominal kinematics, 1.5 m target at table height, 30°):**

| Design | Release | Speed | Peak use of joint limits | Note |
|---|---|---|---|---|
| Best overall | lift −0.29, elbow −2.19 | 2.86 m/s, ball flies 1.5 m | 58 % | the elbow flips (≈276°) between pick and windup |
| Elbow stays up (like pick) | — | — | — | needs < 1 m of flight: 0.6 m is feasible, 1.0 m is not |
| Current `throw_lab.yaml` | lift −1.60, elbow +0.80 | 0.49 m/s, nearly horizontal | — | lands 0.90 m from the base axis (`--evaluate`) |

- **Simulation run:** the best design runs in the simulation. throw_node measured 1.192 rad/s at the release, against 1.199 planned.
- **Speed limit:** it needs `arm.max_joint_velocity` ≥ 1.9. Raising that limit is the lab supervisor's decision.
- **Timing sensitivity:** opening 50 ms early or late misses by −43 / +4 cm.
- **Slider:** the throw only works at a 100 % speed slider. At 90 % it lands about 19 cm short.

The model ignores air drag and assumes the robot follows the trajectory exactly. The only obstacles it knows are the base plane, a wall behind the robot and the upper arm, not the real cell. A design still goes through `check_throw`, then the simulation, then a slow real run.

## Release timing
`release.trigger` in the YAML files chooses how the node decides when to open the gripper:

- **`joint_states` (default).** The node reads `/joint_states` at about 500 Hz and checks the shoulder_lift position and velocity. If the arm will reach the open point before the next message arrives, a one-shot timer sends "open" at the predicted moment. The open point is the release pose minus `gripper.latency` × the measured velocity.
- **`feedback`.** This is the old method: it uses the arm controller's action feedback, which arrives at only 20 Hz, so it fires up to about 50 ms late.

After every swing the node logs `RELEASE ERROR`: how far the "open" command was from the moment the arm really passed the release pose (minus the latency), in ms and mrad. Measured in the simulation at 2.5 rad/s:

| Trigger | Release error |
|---|---|
| `joint_states` | +0.6 to +2.8 ms (2–7 mrad) |
| `feedback` | about +52 ms (about 130 mrad) |

### Gripper delay
`gripper_frequency_hz` sets both the gripper's controller_manager `update_rate` and the driver's `frequency_hz`. The simulated gripper ignores `frequency_hz`, so in the simulation only `update_rate` matters.

`tools/measure_gripper_latency.py` closes and opens the gripper N times. For each command it reports the time from sending the command until the gripper position starts to change in the gripper's joint_states, then prints the mean and spread. Measured in the simulation (20 open/close pairs per rate):

| Gripper rate | Mean | Range | Std |
|---|---|---|---|
| 10 Hz (default) | 149 ms | 102–198 ms | 30 ms |
| 50 Hz | 30 ms | 21–40 ms | 6 ms |
| 100 Hz | 16 ms | 11–21 ms | 3 ms |

The delay is always between one and two control cycles. `gripper.latency` can compensate for the mean, but not for the spread. At 10 Hz the spread alone is much larger than the arm-side release error, so a higher gripper rate on the real robot is the real fix (to be agreed with the lab supervisor).

On the real gripper (`gripper.launch.py` or `lab.launch.py` running; the arm stays still; keep your fingers out of the gripper). The defaults already match the `/gripper/...` names:
```bash
python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20
```
First real measurement (2026-12-16, 10 Hz, 5 open/close pairs over the tool flange):

| Command | Mean | Range | Std | Median |
|---|---|---|---|---|
| open | 250 ms | 207–323 ms | 47 ms | 227 ms |
| close | 287 ms | 225–368 ms | 67 ms | 250 ms |

That is about 100 ms more than the 10 Hz simulation, because Modbus, the tool flange and socat all add time. `gripper.latency` is still `0.0`. Measure 20 pairs, then set it to the mean of the open delay (about 0.25 s).
This measures the delay until the motion shows up in ROS. The mechanical delay of the fingers comes on top; it needs e.g. a slow-motion video.
