# Offline MuJoCo simulation

Two follower arms at the lab's 0.9652 m separation, with a movable truck block. It needs no ROS and never opens a serial port.

```bash
sim/setup.sh                                          # once, needs internet
sim/.venv/bin/python sim/aloha_sim.py --arm left      # object-movable viewer; use right for the other arm
sim/.venv/bin/python sim/aloha_sim.py --arm right --native-viewer # native viewer without object movability; use right for other arm
sim/.venv/bin/python sim/aloha_sim.py --headless      # no display
sim/.venv/bin/python -m pytest sim/test_sim.py -q
```

**Left-click and drag** the red truck or its yellow marker to move it across the
table. Use the **arrow keys** to orbit and tilt the view, and **Esc** to close it.
For the standard MuJoCo interface and its control panels, pass `--native-viewer`.
The selected arm follows the truck's XY position at a fixed height of 0.30 m in its base frame.
If IK cannot reach the truck, the arm keeps its last valid target until you drag back into reach.
`--headless` runs the scripted demo.

On Ubuntu, `python3-venv` must be installed. Works with Python 3.10; MuJoCo is pinned to 3.17.0 because 4.x requires Python 3.11+.

The arm model is [MuJoCo Menagerie ALOHA](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha) (BSD-3-Clause), downloaded at a pinned commit. Tests check its joint limits and forward kinematics against this repository's URDF, and the left/right target mapping.

Limits:
- The gripper is the ALOHA 2 design and heavier than the URDF's. At the pose of the failed 2026-11-24 move, shoulder gravity is 6.8 N m here and about 4.4 N m from the URDF.
- Servo gains and friction come from Menagerie, not from these arms. The shoulder is one actuator, so ID 2 / ID 3 disagreement, encoder offsets and overload shutdown are not modelled.
- Motion is simple IK plus a joint ramp, not the MoveIt planner. There is no camera or YOLO, and no ROS bridge yet.
- The table and truck are simple boxes, and the truck has no collisions. A safe simulated path is not proof of a safe hardware path.
