"""Virtual hand geometry and confirmation of a stationary world-space target."""
import math

import mujoco
import numpy as np

HAND_GEOM_GROUP = 4
HAND_NAME = 'virtual_hand'


def add_virtual_hand(world, center_x, table_top):
    """A non-colliding palm and five fingers, hidden by the viewer until needed."""
    hand = world.add_body(name=HAND_NAME, mocap=True,
                          pos=[center_x, 0.0, table_top + 0.012])
    skin = [0.86, 0.65, 0.47, 1.0]
    visual = dict(group=HAND_GEOM_GROUP, contype=0, conaffinity=0)
    hand.add_geom(name='hand_palm', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                  size=[0.039, 0.045, 0.010], rgba=skin, **visual)

    # Four fingers extend from the palm. The thumb sticks out to the side.
    fingers = [
        ('index', -0.026, 0.093, 0.009),
        ('middle', -0.008, 0.105, 0.009),
        ('ring', 0.010, 0.096, 0.0085),
        ('little', 0.026, 0.079, 0.0075),
    ]
    for name, x, length, radius in fingers:
        hand.add_geom(name=f'hand_{name}', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      size=[radius], fromto=[x, 0.026, 0.0, x, length, 0.0],
                      rgba=skin, **visual)
    hand.add_geom(name='hand_thumb', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                  size=[0.012], fromto=[-0.027, -0.014, 0.0, -0.067, 0.013, 0.0],
                  rgba=skin, **visual)
    hand.add_geom(name='hand_target_dot', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[0.009], pos=[0.0, 0.0, 0.015],
                  rgba=[0.95, 0.05, 0.05, 1.0], **visual)
    return hand


class VirtualHand:
    """Manage the hand independently of the physical vial.

    A real perception source can eventually provide the same timestamp/XY
    observations to the target-confirmation logic.
    """

    def __init__(self, model, data):
        self.model, self.data = model, data
        body = model.body(HAND_NAME)
        self.body_id = body.id
        self.position = data.mocap_pos[body.mocapid[0]]
        self.table = model.geom('table')
        self.visible = False
        self.dragging = False
        self.moved = False
        self.just_released = False
        self.marker = None

    def show(self):
        center = self.data.geom_xpos[self.table.id]
        self.position[:2] = center[:2]
        self.position[2] = center[2] + self.table.size[2] + 0.012
        self.visible = True
        self.moved = False
        self.dragging = False
        self.just_released = False
        self.marker = None
        mujoco.mj_forward(self.model, self.data)

    def grab(self):
        if self.visible:
            self.dragging = True

    def move(self, xy):
        if not self.dragging:
            return
        xy = np.asarray(xy)
        if not np.isfinite(xy).all():
            return
        center = self.data.geom_xpos[self.table.id, :2]
        limits = self.table.size[:2] - 0.035
        xy = np.clip(xy, center - limits, center + limits)
        if np.linalg.norm(xy - self.position[:2]) > 0.0001:
            self.moved = True
        self.position[:2] = xy
        mujoco.mj_forward(self.model, self.data)

    def release(self):
        if self.dragging:
            self.just_released = True
        self.dragging = False

    def observation(self):
        # Restart dwell even if a quick drag occurred between two observations.
        if self.just_released:
            self.just_released = False
            return None
        if self.visible and self.moved and not self.dragging:
            return self.data.time, self.position[:2].copy()
        return None

    def confirm(self, xy):
        self.marker = np.asarray(xy).copy()
        self.visible = False
        self.dragging = False

    def clear(self):
        self.visible = False
        self.dragging = False
        self.moved = False
        self.just_released = False
        self.marker = None


class StableHandTarget:
    """Confirm a target after consecutive observations remain stationary."""

    def __init__(self, duration=1.5, radius=0.015, max_gap=0.35):
        self.duration = duration
        self.radius = radius
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.anchor = None
        self.started = None
        self.last_timestamp = None
        self.confirmed = False

    def update(self, observation):
        if observation is None:
            self.reset()
            return None

        timestamp, xy = observation
        if timestamp == self.last_timestamp:
            return None
        interrupted = (self.last_timestamp is not None and
                       not 0.0 < timestamp - self.last_timestamp <= self.max_gap)
        if self.anchor is None or interrupted or math.dist(xy, self.anchor) > self.radius:
            self.anchor = tuple(xy)
            self.started = timestamp
            self.confirmed = False
        self.last_timestamp = timestamp

        if not self.confirmed and timestamp - self.started >= self.duration:
            self.confirmed = True
            return tuple(xy)
        return None
