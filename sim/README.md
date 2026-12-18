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
The viewer holds the selected arm in `READY` for half a second, then tracks the truck,
which starts 0.450 m in front of that arm.
Tracking uses Cartesian waypoints to move horizontally at or above the hover
height before lowering the gripper over the truck. The 0.25 m height floor is in
the arm's base frame. The planner commands an extra 5 mm of clearance and the
simulator compensates for gravity on the active arm.
This constrains gripper height. Link and obstacle clearance still require
collision planning.
The forward cutoff is 0.450 m from the selected base. In world coordinates,
the left arm stops tracking for X > 0.450 m and the right arm stops tracking
for X < 0.5152 m. The radial XY workspace is 0.15 to 0.50 m.
Outside that workspace or when IK fails, the arm holds its current joint command.
The terminal logs transitions between tracking and holding.
`--headless` runs the same tracking controller and prints the minimum measured gripper Z for each move.

Run with `--arm coord` to start both arms in `READY` and track with one arm
at a time. When the other arm can take over, the outgoing arm returns to
`READY` first. Both hold when the truck is outside both workspaces, including
the world X gap between 0.450 m and 0.5152 m. Exiting reach stops tracking
immediately. An arm must have the truck in reach for 120 ms of simulation time
before starting or resuming tracking. If return IK fails, the outgoing arm
retraces its motion back to `READY`. Use `--arm coord --headless` to exercise
handoffs in both directions.

On Ubuntu, `python3-venv` must be installed. Works with Python 3.10; MuJoCo is pinned to 3.17.0 because 4.x requires Python 3.11+.

The arm model is [MuJoCo Menagerie ALOHA](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha) (BSD-3-Clause), downloaded at a pinned commit. Tests check its joint limits and forward kinematics against this repository's URDF, and the left/right target mapping.

Limits:
- The gripper is the ALOHA 2 design and heavier than the URDF's. At the pose of the failed 2026-11-24 move, shoulder gravity is 6.8 N m here and about 4.4 N m from the URDF.
- Servo gains and friction come from Menagerie, not from these arms. The shoulder is one actuator, so ID 2 / ID 3 disagreement, encoder offsets and overload shutdown are not modelled.
- Motion uses Cartesian waypoints and IK. There is no camera or YOLO, and no ROS bridge yet.
- The table and truck are simple boxes, and the truck has no collisions. A safe simulated path is not proof of a safe hardware path.
