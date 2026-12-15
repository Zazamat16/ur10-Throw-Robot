# throw_robot

ROS 2 **Jazzy** package (Ubuntu 24.04) for a UR10e arm with a Robotiq Hand-E gripper. The robot picks up a ball, swings the arm and opens the gripper mid-swing to throw the ball at a target.
KIT International Project, WS 2026/27.

The drivers are existing packages (UR driver, Hand-E driver). This package only contains the task logic:

| File | Purpose |
|---|---|
| `throw_robot/throw_node.py` | Throw cycle: pick → close → windup → swing → release mid-swing → back to pick |
| `throw_robot/move_arm.py` | Moves the arm through poses from `config/poses.yaml` (for testing poses) |
| `config/throw_sim.yaml` | `throw_node` parameters for the simulation |
| `config/throw_lab.yaml` | `throw_node` parameters for the real robot: slow and safe |
| `launch/sim.launch.py` | UR10e mock hardware + fake Hand-E (under `/gripper`) + RViz |
| `team.repos` | Third-party source packages, imported with `vcs import` |
| `test/test_throw_logic.py` | Offline tests: grasp check, swing spline maths, release predictor |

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

## Run in simulation

```bash
# Terminal 1: keep it running. RViz shows the arm and the gripper.
ros2 launch throw_robot sim.launch.py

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
ros2 run throw_robot throw_node --ros-args --params-file \
  $(ros2 pkg prefix throw_robot)/share/throw_robot/config/throw_lab.yaml
```

### How the node keeps the robot safe
- **Checks before the robot moves.** The node calculates every planned move first. It does not start if a joint would go faster than `arm.max_joint_velocity`, if the swing would overshoot the windup or follow pose, or if shoulder_pan or wrist_2/3 would move during the swing.
- **Stops on any error.** A rejected goal, an arm error, a gripper that doesn't open, or a gripper that doesn't answer within `gripper.timeout` stops the node. The robot stays where it is.
- **Ctrl+C stops the arm.** It cancels the running arm goal, and the arm stops and holds its position.

## Safety rules for the first lab test
1. **Measure the poses first.** The poses in `throw_lab.yaml` are placeholders copied from the simulation. Check every pose on the pendant against the real cell (table, walls, cables) and replace it with measured joint values.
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

**Known limitation:** the gripper controller runs at only 10 Hz, which adds up to 100 ms before the fingers actually move. This is now the biggest timing error. `gripper.latency` can compensate for the average delay once it has been measured on the real gripper.
