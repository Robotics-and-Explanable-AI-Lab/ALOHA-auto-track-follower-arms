# Offline MuJoCo simulation

Simulation of the two Mobile ALOHA follower arms at the lab's 0.9652 m base separation. The current goal is to develop and validate coordinated manipulation in MuJoCo before integrating the physical Trossen Robotics platform. This simulator runs locally without ROS, camera input or hardware access.

## Setup

From the repository root, on Ubuntu or WSL2:

```bash
sim/setup.sh
```

The setup script creates a Python virtual environment, installs the dependencies, downloads the pinned [MuJoCo Menagerie ALOHA model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha) (BSD-3-Clause), and runs the simulation tests. Python 3.10 is supported, with MuJoCo pinned to 3.17.0.

## Coordinated pick-and-place

```bash
sim/.venv/bin/python sim/aloha_sim.py --arm coord --grasp
```

1. Both arms start in the `READY` pose and a small blue vial starts at the center of the table.
2. Left-click and drag the vial into the desired pickup position, then release it. The controller selects a reachable arm and locks further vial dragging during the manipulation.
3. The arm moves to the hover pose, opens its fingers, descends, grasps the vial through physical contact and lifts it.
4. A movable virtual hand appears with a red dot marking its palm center. The arm holds the lifted vial while waiting for the destination.
5. Drag the hand into the carrying arm's workspace and release it. A stable target must remain in reach for 1.5 seconds of simulation time. If the target is unreachable or the trajectory fails planning, choose a different destination.
6. When a valid trajectory is found, the hand disappears and the red dot remains at the accepted destination. The arm moves horizontally at the lifted height, lowers vertically, opens its fingers and retreats.
7. Once the vial is placed and the arm returns to `READY`, the controller unlocks the vial for the next cycle. A new drag and release starts another pickup.

The window title and terminal report the current manipulation stage. A failed placement or unsafe carrying condition stops the cycle and keeps the object locked.

Use `--arm left --grasp` or `--arm right --grasp` to test a single arm.

### Viewer controls

| Control | Action |
| --- | --- |
| Left-click and drag | Reposition the vial or virtual hand when that object is available |
| Arrow keys | Orbit and tilt the camera |
| 1 / 2 | Open / close the left gripper |
| 3 / 4 | Open / close the right gripper |
| Esc | Close the viewer |

Manual gripper commands are disabled while an automatic grasp cycle is active.

## Tracking-only modes

Omit `--grasp` to follow the vial at hover height without manipulation.

```bash
sim/.venv/bin/python sim/aloha_sim.py --arm left
sim/.venv/bin/python sim/aloha_sim.py --arm right
sim/.venv/bin/python sim/aloha_sim.py --arm coord
sim/.venv/bin/python sim/aloha_sim.py --arm right --native-viewer
```

The hover planner uses Cartesian waypoints with a 0.250 m minimum height for the gripper-link origin in its base frame, plus a 5 mm command margin. Simulation gravity compensation reduces sag on the active arm.

The forward cutoff is 0.450 m from each base, and the radial XY workspace is 0.15–0.50 m. In world coordinates, the left arm tracks up to X = 0.450 m and the right arm tracks from X = 0.5152 m. Both arms hold in the uncovered gap.

In coordination mode, the outgoing arm returns to `READY` before the incoming arm moves. Exiting reach stops tracking immediately. Starting or resuming tracking requires 120 ms of continuous reachability. If return IK fails, the outgoing arm can retrace its prior commands.

## Headless tests and demos

```bash
# Tracking and handoff demonstrations
sim/.venv/bin/python sim/aloha_sim.py --arm coord --headless

# Physical pick-and-place with scripted destination coordinates
sim/.venv/bin/python sim/grasp_demo.py --arm left
sim/.venv/bin/python sim/grasp_demo.py --arm right

# Custom pickup and destination, independently specified in world-frame metres
sim/.venv/bin/python sim/grasp_demo.py --arm left --pick 0.33 0.0 --drop 0.38 0.12

# Regression suite
sim/.venv/bin/python -m pytest sim/test_sim.py -q
```

The suite covers joint limits and forward kinematics, coordinate mapping, reach cutoffs, handoff behavior, interrupted motion, stationary hand-target confirmation, and repeatable coordinated pick-and-place.

## Code organization

| File | Responsibility |
| --- | --- |
| [aloha_sim.py](aloha_sim.py) | Model setup, arm kinematics, hover trajectories, coordination and interactive viewer |
| [grasp_demo.py](grasp_demo.py) | Cartesian approach, physical grasp, lift, carrying-height monitoring, transport and placement |
| [hand_target.py](hand_target.py) | Virtual hand geometry, timestamped XY observations and stationary-target confirmation |
| [test_sim.py](test_sim.py) | Regression tests for tracking, coordination and grasping |

## Development roadmap

**Phase 1: Offline simulation.** Refine grasp reliability, workspace handling, coordinated motion, collision clearance and the interactive pick-and-place sequence using the virtual vial and hand.

**Phase 2: Physical Mobile ALOHA integration.** The platform has two follower arms, two leader arms, an overhead RealSense camera (`cam_high`) and two wrist cameras. The high camera will provide object and hand detections, with calibrated coordinates passed to the manipulation logic. The wrist cameras may support future grasp refinement. Physical joint feedback and perception data will drive the MuJoCo dashboard, while validated motion commands are sent to the physical follower arms.

The existing manipulation code separates target selection and motion execution. Hardware integration will require calibrated camera transforms, the actual gripper geometry and actuator parameters, ROS integration, and validation of trajectories and collision clearance on the physical system.

## Current model limits

- The vial has a 30 mm diameter, 45 mm height and 40 g simulated mass. It is grasped by frictional contact. Mouse repositioning sets its initial pose directly, and the virtual hand is a non-colliding visual target.
- Transport uses constant-height Cartesian waypoints, sampled collision checks against the table and other arm, and a 6 mm height-loss tolerance. These checks do not constitute full continuous collision planning.
- The model uses Menagerie gripper geometry and servo gains. The actual lab gripper dimensions, inertial properties, friction and actuator behavior still need to be matched.
- The simulated shoulder uses a single actuator and does not model the physical joint-reference and dual-motor issues documented in the main repository.
- The virtual hand represents an XY destination on the table. Calibrated real-world perception and safe physical operation remain Phase 2 work.
