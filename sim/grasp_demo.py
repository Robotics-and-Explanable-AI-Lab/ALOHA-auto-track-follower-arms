"""Pick, hold, transport and place a vial using the existing ALOHA arm model."""
import argparse
import logging
from enum import Enum

import mujoco
import numpy as np

from aloha_sim import (build, move, outside_workspace, place_vial, plan_hover,
                       start, to_arm)

logger = logging.getLogger(__name__)

# Estimated center of the gripping surfaces in the Menagerie gripper frame.
TCP_OFFSET = np.array([0.144, 0.0, -0.0035])
LIFT_HEIGHT = 0.06
GRASP_CLOSING_POSITION = 0.018
MIN_PICKUP_HEIGHT = 0.04
HEIGHT_TOLERANCE = 0.006
PLACEMENT_TOLERANCE = 0.015
CARTESIAN_SPEED = 0.35


class GraspResult(Enum):
    PLACED = 'placed'
    RETRY = 'try a different pickup location'
    FAULT = 'motion stopped with the object locked'


def plan_cartesian(arm, start_pos, end_pos, seed, quat):
    """Solve the full Cartesian segment before commanding any of its waypoints."""
    intervals = max(1, int(np.ceil(np.linalg.norm(end_pos - start_pos) / 0.005)))
    path = [seed]
    for position in np.linspace(start_pos, end_pos, intervals + 1)[1:]:
        q = arm.solve(position, path[-1], quat)
        if q is None:
            return None
        path.append(q)
    return np.array(path)


def carrying_path_clear(model, data, arm, path, *, allow_table_contact=False):
    """Screen sampled poses for contact with the table or the other arm.

    The vial is positioned relative to the current tool pose for these checks.
    The actual carried vial is still simulated with frictional finger contact.
    """
    sample = mujoco.MjData(model)
    sample.qpos[:] = data.qpos
    sample.mocap_pos[:] = data.mocap_pos
    sample.mocap_quat[:] = data.mocap_quat
    vial = model.body('vial').id
    vial_address = model.joint('vial_joint').qposadr[0]
    vial_position = data.xpos[vial].copy()
    tool_position = data.xpos[arm.tip].copy()
    table = model.geom('table').id
    names = [model.body(i).name for i in range(model.nbody)]
    active_prefix = f'{arm.side}/'
    other_prefix = 'right/' if arm.side == 'left' else 'left/'

    for q in path:
        sample.qpos[arm.qpos] = q
        mujoco.mj_kinematics(model, sample)
        sample.qpos[vial_address:vial_address + 3] = (
            vial_position + sample.xpos[arm.tip] - tool_position
        )
        mujoco.mj_forward(model, sample)
        for contact in sample.contact[:sample.ncon]:
            if contact.dist > 0.0:
                continue
            bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
            active = any(names[body].startswith(active_prefix) for body in bodies)
            other = any(names[body].startswith(other_prefix) for body in bodies)
            carrying_vial = vial in bodies
            hits_table = table in (contact.geom1, contact.geom2)
            if ((active or carrying_vial) and other
                    or active and hits_table
                    or carrying_vial and hits_table and not allow_table_contact):
                return False
    return True


def vial_on_table(model, data):
    vial = model.body('vial').id
    table = model.geom('table').id
    contact = any(
        (c.geom1 == table and model.geom_bodyid[c.geom2] == vial)
        or (c.geom2 == table and model.geom_bodyid[c.geom1] == vial)
        for c in data.contact[:data.ncon]
    )
    dof = model.joint('vial_joint').dofadr[0]
    stationary = np.max(np.abs(data.qvel[dof:dof + 6])) < 0.03
    return contact and stationary


def run_grasp_cycle(model, data, arm, drop_target, callback=None, status=None,
                    target_accepted=None):
    """Execute one cycle from hover; drop_target supplies confirmed world XY.

    Returning None from drop_target keeps the arm stationary with its fingers
    closed. The input source can be a camera, a recorded target, or a test.
    """
    vial = model.body('vial').id
    gripper = model.actuator(f'{arm.side}/gripper')
    table = model.geom('table')
    table_top = data.geom_xpos[table.id, 2] + table.size[2]

    def report(message):
        logger.info('%s arm: %s', arm.side, message)
        if status is not None:
            status(message)

    def step():
        mujoco.mj_step(model, data)
        if callback is not None:
            callback()

    def settle():
        for _ in range(600):
            step()
        mujoco.mj_forward(model, data)

    def move_gripper(target):
        for position in np.linspace(data.ctrl[gripper.id], target, 60):
            data.ctrl[gripper.id] = position
            for _ in range(8):
                step()
        settle()

    def execute(path, monitor=None):
        def after_step():
            if monitor is not None:
                monitor()
            if callback is not None:
                callback()

        for q in path[1:]:
            move(model, data, arm, q, speed=CARTESIAN_SPEED, settle=0.0,
                 callback=after_step)
        for _ in range(600):
            mujoco.mj_step(model, data)
            after_step()
        mujoco.mj_forward(model, data)

    # The arm is already at hover. Fix its orientation for the entire pick/place.
    move_gripper(gripper.ctrlrange[1])
    base_rotation = data.xmat[arm.base].reshape(3, 3).copy()
    gripper_rotation = data.xmat[arm.tip].reshape(3, 3)
    rotation = base_rotation.T @ gripper_rotation
    inverse, quat = np.empty(4), np.empty(4)
    mujoco.mju_negQuat(inverse, data.xquat[arm.base])
    mujoco.mju_mulQuat(quat, inverse, data.xquat[arm.tip])

    initial_height = float(data.xpos[vial, 2])
    hover = arm.tip_in_base(data)
    target = base_rotation.T @ (data.xpos[vial] - data.xpos[arm.base])
    target[2] += 0.005
    grasp_position = target - rotation @ TCP_OFFSET
    lift_position = grasp_position + np.array([0.0, 0.0, LIFT_HEIGHT])

    descent = plan_cartesian(arm, hover, grasp_position, arm.measured(data), quat)
    lift = None if descent is None else plan_cartesian(
        arm, grasp_position, lift_position, descent[-1], quat)
    if lift is None:
        report('Pickup IK failed. Try another location.')
        return GraspResult.RETRY

    report('Descending')
    execute(descent)
    report('Closing fingers')
    move_gripper(GRASP_CLOSING_POSITION)
    report('Lifting')
    execute(lift)
    held_height = float(data.xpos[vial, 2])
    if held_height - initial_height < MIN_PICKUP_HEIGHT:
        report('Pickup failed. Returning to hover.')
        execute(lift[::-1])
        move_gripper(gripper.ctrlrange[1])
        execute(descent[::-1])
        return GraspResult.RETRY if vial_on_table(model, data) else GraspResult.FAULT

    report('Holding vial. Position the virtual hand for 1.5 seconds.')
    while True:
        requested = drop_target()
        if requested is None:
            step()
            if data.xpos[vial, 2] < held_height - HEIGHT_TOLERANCE:
                report('Vial slipped while waiting.')
                return GraspResult.FAULT
            continue

        xy = np.asarray(requested, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            continue
        center = data.geom_xpos[table.id, :2]
        if (outside_workspace(to_arm(arm.side, *xy)) is not None
                or np.any(np.abs(xy - center) > table.size[:2] - 0.03)):
            report('Drop target outside this arm’s workspace. Move your hand.')
            continue

        # Translate the held object's measured XY at the current gripper height.
        current = arm.tip_in_base(data)
        displacement = xy - data.xpos[vial, :2]
        travel = current + base_rotation.T @ np.array([*displacement, 0.0])
        lower = travel.copy()
        lower[2] -= data.xpos[vial, 2] - initial_height
        retreat = lower.copy()
        retreat[2] = max(hover[2], travel[2])

        transport = plan_cartesian(arm, current, travel, arm.measured(data), quat)
        lowering = None if transport is None else plan_cartesian(
            arm, travel, lower, transport[-1], quat)
        retreat_path = None if lowering is None else plan_cartesian(
            arm, lower, retreat, lowering[-1], quat)
        if retreat_path is None:
            report('Drop trajectory has no IK solution. Choose another location.')
            continue
        if (not carrying_path_clear(model, data, arm, transport)
                or not carrying_path_clear(model, data, arm, lowering,
                                          allow_table_contact=True)):
            report('Drop trajectory would contact the table or other arm. Choose another location.')
            continue
        break

    if target_accepted is not None:
        target_accepted(xy)

    # Protect the carrying phase against unexpected sag or a lost grasp.
    def check_transport_height():
        if (data.xpos[vial, 2] < max(table_top + 0.035, held_height - HEIGHT_TOLERANCE)
                or arm.tip_in_base(data)[2] < current[2] - HEIGHT_TOLERANCE):
            raise RuntimeError('Vial lost height during horizontal transport')

    report('Transporting at constant height')
    try:
        execute(transport, check_transport_height)
    except RuntimeError as error:
        report(str(error))
        return GraspResult.FAULT

    report('Lowering vertically')
    execute(lowering)
    if data.xpos[vial, 2] > initial_height + 0.008:
        report('Placement failed: vial still elevated. Keeping fingers closed.')
        return GraspResult.FAULT

    report('Releasing')
    move_gripper(gripper.ctrlrange[1])
    report('Retreating')
    execute(retreat_path)

    error = np.linalg.norm(data.xpos[vial, :2] - xy)
    if not vial_on_table(model, data) or error > PLACEMENT_TOLERANCE:
        report(f'Placement verification failed (XY error {error:.3f} m)')
        return GraspResult.FAULT

    report(f'Placement completed (XY error {error:.3f} m)')
    return GraspResult.PLACED


def main():
    """Headless, repeatable pick/place test with a scripted destination."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--arm', choices=('left', 'right'), default='left')
    parser.add_argument('--pick', nargs=2, type=float)
    parser.add_argument('--drop', nargs=2, type=float)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    pickup = args.pick or to_arm(args.arm, 0.33, 0.0)
    destination = args.drop or to_arm(args.arm, 0.38, 0.12)
    model, data = build(args.arm)
    arm = start(model, data)[args.arm]
    place_vial(model, data, pickup)
    path = plan_hover(arm, data.ctrl[arm.act], to_arm(args.arm, *pickup))
    if (path is None or outside_workspace(to_arm(args.arm, *pickup))
            or outside_workspace(to_arm(args.arm, *destination))):
        raise SystemExit('Choose a reachable pickup and drop location.')
    data.ctrl[model.actuator(f'{arm.side}/gripper').id] = 0.037
    for q in path[1:]:
        move(model, data, arm, q, speed=0.5, settle=0.0)
    for _ in range(600):
        mujoco.mj_step(model, data)

    sent = False
    def target():
        nonlocal sent
        if sent:
            raise SystemExit('Scripted drop target was rejected.')
        sent = True
        return destination

    result = run_grasp_cycle(model, data, arm, target)
    print(result.value, 'vial XY:', data.xpos[model.body('vial').id, :2])
    if result is not GraspResult.PLACED:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
