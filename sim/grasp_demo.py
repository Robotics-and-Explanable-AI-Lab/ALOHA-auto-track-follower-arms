import time
import mujoco
import numpy as np

from aloha_sim import *

# Gripping point relative to gripper_link
TCP_OFFSET = np.array([0.144, 0.0, -0.0035])

model, data = build('left')
arm = start(model, data)['left']

vial_xy = (.33, 0.0)
place_vial(model, data, vial_xy)

vial = model.body('vial').id
gripper = model.actuator('left/gripper')

frame_count = 0

def render_step():
    global frame_count

    if not window.is_running():
        raise SystemExit

    frame_count += 1

    if frame_count % 8 == 0:
        window.sync()
        time.sleep(8 * model.opt.timestep)

def settle():
    for _ in range(600):
        mujoco.mj_step(model, data)
        render_step()
    mujoco.mj_forward(model, data)


def move_cartesian(target, quat):
    current = arm.tip_in_base(data)

    for position in np.linspace(current, target, 25)[1:]:
        q = arm.solve(position, data.ctrl[arm.act], quat)

        if q is None:
            raise RuntimeError('IK failed during Cartesian motion')

        move(model, data, arm, q, speed=.35, settle=0, callback=render_step)

    settle()


with drag_viewer(model, data) as window:
    # Open the gripper
    data.ctrl[gripper.id] = gripper.ctrlrange[1]

    # Move to the existing hover position
    path = plan_hover(arm, data.ctrl[arm.act], vial_xy)

    if path is None:
        raise RuntimeError('Could not plan approach')

    for q in path[1:]:
        move(model, data, arm, q, speed=.5, settle=0, callback=render_step)

    settle()


    base_rotation = data.xmat[arm.base].reshape(3, 3)
    gripper_rotation = data.xmat[arm.tip].reshape(3, 3)

    rotation = base_rotation.T @ gripper_rotation

    inverse = np.empty(4)
    quat = np.empty(4)

    mujoco.mju_negQuat(inverse, data.xquat[arm.base])
    mujoco.mju_mulQuat(quat, inverse, data.xquat[arm.tip])

    # Object position relative to the arm base
    target = base_rotation.T @ (
        data.xpos[vial] - data.xpos[arm.base]
    )

    target[2] += .005

    # Account for the distance between the wrist and gripping point
    grasp_position = target - rotation @ TCP_OFFSET

    # Lower the open fingers around the vial
    move_cartesian(grasp_position, quat)

    initial_height = data.xpos[vial, 2]

    # Gradually close the fingers
    for position in np.linspace(.037, .018, 60):
        data.ctrl[gripper.id] = position

        for _ in range(8):
            mujoco.mj_step(model, data)
            render_step()

    settle()

    # Lift the vial by 6 cm
    lift_position = grasp_position + np.array([0., 0., .06])
    move_cartesian(lift_position, quat)

    final_height = data.xpos[vial, 2]

    print(f'Initial object height: {initial_height:.4f} m')
    print(f'Final object height:   {final_height:.4f} m')
    print(f'Object lifted:         {final_height - initial_height:.4f} m')
    
    while window.is_running():
        mujoco.mj_step(model, data)
        render_step()