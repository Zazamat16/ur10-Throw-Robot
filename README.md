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
| `team.repos` | Third-party source packages, imported with `vcs import` |
| `test/test_throw_logic.py` | Offline tests: grasp check, swing spline maths, release predictor |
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
In simulation `NO BALL?` is always logged, because the fake gripper has no ball.

## Run on the real robot

First start the UR driver and the Hand-E driver on the lab NUC (see `CLAUDE.md`). Then run:

```bash
ros2 action list   # the arm action and the gripper action must be listed
# 1. check only: never sends a motion command (exit code 0 = READY, 1 = NOT READY)
ros2 run throw_robot check_throw --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml
# 2. execute: only after check_throw printed READY, with the same params file
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml
```

### What `check_throw` checks
`check_throw` runs exactly the same config checks as `throw_node` (it uses the same code). It also prints all poses and every move in degrees.

If the robot driver is running, it adds some live checks. These only read; it has no way to send a motion command:
- **First move:** the move from the robot's current position to pick is checked against the speed limit.
- **Big turns:** it warns if any joint would turn more than 180°. That usually means a pose was recorded one full turn (360°) off.
- **Actions and controllers:** it checks that the arm and gripper actions exist and that their controllers are active, i.e. that Play has been pressed on the pendant.

Re-run it after every change to the YAML. Editing an existing YAML needs no rebuild (see Build). Don't run it while `throw_node` is running: both use the node name `throw_node`.

### How the node keeps the robot safe
- **Checks before the robot moves.** The node calculates every planned move first. It does not start if a joint would go faster than `arm.max_joint_velocity`, if the swing would overshoot the windup or follow pose, or if shoulder_pan or wrist_2/3 would move during the swing.
- **Stops on any error.** A rejected goal, an arm error, a gripper that doesn't open, or a gripper that doesn't answer within `gripper.timeout` stops the node. The robot stays where it is.
- **Ctrl+C stops the arm.** It cancels the running arm goal, and the arm stops and holds its position.

## Safety rules for the first lab test
1. **Measure the poses first, then run `check_throw` until it prints READY.** The poses in `throw_lab.yaml` are placeholders copied from the simulation. Check every pose on the pendant against the real cell (table, walls, cables) and replace it with measured joint values.
2. **Check the gripper action name** with `ros2 action list`, and set `gripper.action` in `throw_lab.yaml` to it.
3. **Start slow.** Set the pendant speed slider low, run only 1 cycle, use `throw_lab.yaml` unchanged, and test without a ball first.
4. **Keep everyone out of reach.** Keep the e-stop in hand and nobody inside the robot's reach. Also keep the throwing direction clear. Ctrl+C is a convenience, the e-stop is the real safety.
5. **Raise speeds in small steps.** Change only `swing.release_velocity` and `timing.*`, never `arm.max_joint_velocity` first. Never use `throw_sim.yaml` on the real robot: its swing (2.5 rad/s) is faster than the UR10e shoulder can go (2.09 rad/s).
6. **Keep `gripper.latency: 0.0`** until it has been measured.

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

On the real gripper (arm stays still; keep fingers out of the gripper):
```bash
ros2 action list; ros2 topic list            # find the gripper action and joint_states topic
python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20 \
  --action /gripper_action_controller/gripper_cmd --joint-states /joint_states
```
This measures the delay until the motion shows up in ROS. The mechanical delay of the fingers comes on top; it needs e.g. a slow-motion video.
