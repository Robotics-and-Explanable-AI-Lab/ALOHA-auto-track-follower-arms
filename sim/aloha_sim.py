"""Offline MuJoCo simulation of the two follower arms. No ROS and no hardware access."""
import argparse
import math
import time
import logging
import sys
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s', stream=sys.stderr, force=True)
logger = logging.getLogger(__name__)
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).parent/'third_party/mujoco_menagerie/aloha/aloha.xml'
JOINTS = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate')
BASE_SEPARATION = 0.9652 # target_once.py map_target()
TARGET_Z = 0.250 # absolute, in the arm base frame
REST = (0.0, -1.85, 1.60, 0., -1.85, 0.0) # folded rest, just inside the joint limits
READY = (0.0, -0.96, 1.16, 0., -0.3, 0.0) # Menagerie neutral pose
# Planner convention: rotation.y = 90 deg, then yaw by A-D.
GRASP = np.array([math.sqrt(.5), 0., math.sqrt(.5), 0.]) # w x y z
MAX_JUMP = 0.3
MAX_TRACK_ERR = 0.15
MAX_VEL = 0.5
MAX_ACC = 2
JOINT_MARGIN = 0.05
REACH_MIN = 0.15 
REACH_MAX = 0.50
HALF_X = 0.450


def build():
    if not MODEL.exists():
        raise SystemExit('Model not found. Run sim/setup.sh first.')
    spec = mujoco.MjSpec.from_file(str(MODEL))
    for side, x in (('left', 0.), ('right', BASE_SEPARATION)):
        spec.body(f'{side}/base_link').pos = [x, 0., .02]
    world = spec.worldbody
    world.add_light(pos=[.5, 0, 2.5], dir=[0, 0, -1])
    # might need to update the table length to match real table length
    world.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.75, .5, .05], pos=[BASE_SEPARATION/2, 0, -.0509], rgba=[.6, .5, .4, 1])
    truck = world.add_body(name='truck', mocap=True, pos=[.45, 0, .03])
    truck.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.06, .03, .03], rgba=[.8, .1, .1, 1], contype=0, conaffinity=0)
    truck.add_geom(name='truck_marker', type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, .049], size=[.023], rgba=[1, .9, .05, 1], contype=0, conaffinity=0)
    model = spec.compile()
    return model, mujoco.MjData(model)


class Arm:
    def __init__(self, model, side):
        self.model, self.side = model, side
        ids = [model.joint(f'{side}/{n}').id for n in JOINTS]
        self.qpos = np.array([model.jnt_qposadr[i] for i in ids])
        self.dof = np.array([model.jnt_dofadr[i] for i in ids])
        self.range = model.jnt_range[ids] + np.array([JOINT_MARGIN, -JOINT_MARGIN])
        self.act = np.array([model.actuator(f'{side}/{n}').id for n in JOINTS])
        self.base = model.body(f'{side}/base_link').id
        self.tip = model.body(f'{side}/gripper_link').id
        self.ik_data = mujoco.MjData(model)

    def set(self, data, q):
        data.qpos[self.qpos] = q
        data.ctrl[self.act] = q

    def measured(self, data):
        return data.qpos[self.qpos].copy()

    def reachable(target_xy):
        r = np.hypot(*target_xy)
        return REACH_MIN <= r <= REACH_MAX and target_xy[0] <= HALF_X

    def tip_in_base(self, data):
        rotation = data.xmat[self.base].reshape(3, 3)
        return rotation.T @ (data.xpos[self.tip]-data.xpos[self.base])

    def solve(self, position, seed, quat=GRASP):
        """Damped least-squares IK in the base frame. Kinematic only: no collision planning."""
        data = self.ik_data
        data.qpos[self.qpos] = seed
        goal, jp, jr = np.empty(4), np.empty((3, self.model.nv)), np.empty((3, self.model.nv))
        inverse, delta, re = np.empty(4), np.empty(4), np.empty(3)
        for _ in range(100):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            rotation = data.xmat[self.base].reshape(3, 3)
            mujoco.mju_mulQuat(goal, data.xquat[self.base], quat)
            pe = data.xpos[self.base]+rotation @ np.asarray(position)-data.xpos[self.tip]
            mujoco.mju_negQuat(inverse, data.xquat[self.tip])
            mujoco.mju_mulQuat(delta, goal, inverse)
            mujoco.mju_quat2Vel(re, delta, 1.)
            if np.linalg.norm(pe) < 1e-4 and np.linalg.norm(re) < 1e-3:
                return data.qpos[self.qpos].copy()
            mujoco.mj_jacBody(self.model, data, jp, jr, self.tip)
            jac = np.vstack((jp[:, self.dof], jr[:, self.dof]))
            step = jac.T @ np.linalg.solve(jac @ jac.T+1e-4*np.eye(6), np.r_[pe, re])
            step *= min(1., .2/max(np.max(np.abs(step)), 1e-9))
            data.qpos[self.qpos] = np.clip(data.qpos[self.qpos]+step, self.range[:, 0], self.range[:, 1])
        return None

    def gravity(self, q):
        """Static torque about each joint (N m) with the simulated gripper."""
        data = mujoco.MjData(self.model)
        data.qpos[self.qpos] = q
        mujoco.mj_forward(self.model, data)
        return data.qfrc_bias[self.dof].copy()


def to_arm(side, x, y):
    """Left-base XY to the selected arm's base frame, as in target_once.py."""
    return (x, y) if side == 'left' else (BASE_SEPARATION-x, -y)


def start(model, data, pose=READY):
    arms = {s: Arm(model, s) for s in ('left', 'right')}
    for arm in arms.values():
        arm.set(data, pose)
    mujoco.mj_forward(model, data)
    return arms


def move(model, data, arm, goal, speed=.5, settle=3., callback=None):
    """Joint-space ramp at `speed` rad/s, then settle. Returns the final joint error."""
    begin = data.ctrl[arm.act].copy()
    goal = np.asarray(goal)
    duration = max(np.max(np.abs(goal-begin))/speed, model.opt.timestep)
    started = data.time
    while data.time-started < (duration + settle):
        data.ctrl[arm.act] = (begin + (goal-begin)*min(1., (data.time-started)/duration))
        mujoco.mj_step(model, data)
        if callback:
            callback()
    return arm.measured(data)-goal


def follow_truck(model, data, arm, viewer):
    """Track the viewer-controlled truck while rate-limiting joint commands."""
    truck_pos = data.mocap_pos[model.body('truck').mocapid[0]]
    last_xy = np.full(2, np.inf)
    goal = arm.measured(data)
    vel = np.zeros(len(arm.act))
    tracking = False
    dt = model.opt.timestep

    while viewer.is_running():
        frame_started = time.monotonic()
        viewer.sync()
        if np.linalg.norm(truck_pos[:2] - last_xy) >= .002:
            last_xy = truck_pos[:2].copy()
            target = (*to_arm(arm.side, *last_xy), TARGET_Z)
            print(f"r = {np.hypot(*target[:2]):.3f}, x = {target[0]:.3f}")   # temporary
            if not Arm.reachable(target[:2]):
                tracking = False   # re-entry may land far from the held goal
            else:
                solution = arm.solve(target, goal)
                if solution is not None and (not tracking or np.abs(solution - goal).max() < MAX_JUMP):
                    goal = solution
                    tracking = True

        if np.abs(arm.measured(data) - data.ctrl[arm.act]).max() > MAX_TRACK_ERR:
            goal = arm.measured(data)
            vel[:] = 0

        for _ in range(8):
            command = data.ctrl[arm.act]
            delta = goal - command
            largest = np.abs(delta).max()
            if largest < 1e-4:
                vel[:] = 0
                data.ctrl[arm.act] = goal
            else:
                speed = min(MAX_VEL, np.sqrt(2 * MAX_ACC * largest))
                wanted = delta / largest * speed
                vel += np.clip(wanted - vel, -MAX_ACC * dt, MAX_ACC * dt)
                data.ctrl[arm.act] = command + vel * dt
            mujoco.mj_step(model, data)
        time.sleep(max(0., 8 * model.opt.timestep - (time.monotonic() - frame_started)))


def cursor_on_plane(scene, x, y, aspect, height):
    """Intersect the normalized cursor ray with a horizontal plane."""
    camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    forward, up = camera.forward, camera.up
    right = np.cross(forward, up)
    span = camera.frustum_top - camera.frustum_bottom
    offset = (camera.frustum_center + (x - .5) * aspect * span) * right
    offset += (camera.frustum_bottom + y * span) * up
    origin = camera.pos
    if camera.orthographic:
        origin = origin + offset
        ray = forward
    else:
        ray = camera.frustum_near * forward + offset
    return origin[:2] + ((height - origin[2]) / ray[2]) * ray[:2]


@contextmanager
def drag_viewer(model, data):
    import glfw

    if not glfw.init():
        raise SystemExit('Could not open a display for the MuJoCo viewer.')
    try:
        window = glfw.create_window(1100, 750, 'ALOHA | Drag the truck · Arrows orbit', None, None)
        if not window:
            raise SystemExit('Could not create the MuJoCo viewer window.')
        glfw.make_context_current(window)
        scene = mujoco.MjvScene(model, maxgeom=2000)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
        camera.lookat[:] = [BASE_SEPARATION / 2, 0, .20]
        camera.distance, camera.azimuth, camera.elevation = 1.8, 90, -55
        truck = model.body('truck')
        truck_pos = data.mocap_pos[truck.mocapid[0]]
        grab_height = None
        grab_offset = None
        category = mujoco.mjtCatBit.mjCAT_ALL

        def cursor(x, y):
            width, height = glfw.get_window_size(window)
            fw, fh = glfw.get_framebuffer_size(window)
            return x / max(width, 1), 1 - y / max(height, 1), fw / max(fh, 1)

        def on_button(window, button, action, mods):
            nonlocal grab_height, grab_offset
            if button != glfw.MOUSE_BUTTON_LEFT:
                return
            grab_height = None
            if action == glfw.PRESS:
                x, y, aspect = cursor(*glfw.get_cursor_pos(window))
                point = np.empty(3)
                ids = [np.empty(1, dtype=np.int32) for _ in range(3)]
                body = mujoco.mjv_select(model, data, options, aspect, x, y, scene, point, *ids)
                if body == truck.id:
                    grab_height = point[2]
                    grab_offset = truck_pos[:2] - point[:2]

        def on_motion(window, x, y):
            if grab_height is not None:
                truck_pos[:2] = cursor_on_plane(scene, *cursor(x, y), grab_height) + grab_offset

        def on_key(window, key, scancode, action, mods):
            if action not in (glfw.PRESS, glfw.REPEAT):
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            if grab_height is None:
                camera.azimuth += 5 * ((key == glfw.KEY_RIGHT) - (key == glfw.KEY_LEFT))
                tilt = 5 * ((key == glfw.KEY_UP) - (key == glfw.KEY_DOWN))
                camera.elevation = np.clip(camera.elevation + tilt, -89, -25)

        glfw.set_mouse_button_callback(window, on_button)
        glfw.set_cursor_pos_callback(window, on_motion)
        glfw.set_key_callback(window, on_key)

        class Viewer:
            def is_running(self):
                return not glfw.window_should_close(window)

            def sync(self):
                mujoco.mjv_updateScene(model, data, options, None, camera, category, scene)
                viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
                if viewport.width and viewport.height:
                    mujoco.mjr_render(viewport, scene, context)
                    glfw.swap_buffers(window)
                glfw.poll_events()

        try:
            yield Viewer()
        finally:
            context.free()
    finally:
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('left', 'right'), default='left')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--native-viewer', action='store_true', help='open the standard MuJoCo UI')
    args = parser.parse_args()
    model, data = build()
    arm = start(model, data)[args.arm]

    if args.headless:
        truck_pos = data.mocap_pos[model.body('truck').mocapid[0]]
        for x, y in ((.45, 0.), (.45, .10), (.50, -.10), (.45, 0.)):
            truck_pos[:2] = x, y
            q = arm.solve((*to_arm(args.arm, x, y), TARGET_Z), arm.measured(data))
            if q is None:
                print(f'truck ({x:.2f}, {y:.2f}): no IK solution')
                continue
            error = move(model, data, arm, q)
            print(f'truck ({x:.2f}, {y:.2f}): tip', np.round(arm.tip_in_base(data), 3),
                  'shoulder error %.3f rad' % error[1])
        return

    if args.native_viewer:
        from mujoco import viewer
        window_context = viewer.launch_passive(model, data)
    else:
        window_context = drag_viewer(model, data)
    with window_context as window:
        follow_truck(model, data, arm, window)


if __name__ == '__main__':
    main()
