"""Check the simulated arm against this repo's joint limits, frames and target mapping."""
import math
import mujoco
import numpy as np
import pytest
from aloha_sim import CoordinatedTracker, BASE_SEPARATION, READY, REST, TARGET_Z, build, follow_truck, main, move, start, to_arm

# aloha_vx300s.urdf.xacro expanded: lower, upper
LIMITS = [(-math.pi, math.pi), (-1.850049, 1.256637), (-1.762783, 1.605703),
          (-math.pi, math.pi), (-1.867502, 2.234021), (-math.pi, math.pi)]
# gripper_link in base_link, from the repo's own UrdfModel: q -> xyz
FK = [((0, 0, 0, 0, 0, 0), (0.429294, 0.0, 0.42705)),
      ((0.3, -0.96, 1.16, 0.2, -0.3, 0.1), (0.1461629, 0.0409273, 0.2948482)),
      ((-0.33, 0.176, -0.035, 0, 1.43, -0.337), (0.3861428, -0.1322635, 0.3000848)),
      ((0, -1.85, 1.6, 0, -1.85, 0), (-0.0493302, 0.0, 0.2360417))]


@pytest.fixture
def sim():
    model, data = build()
    return model, data, start(model, data)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_limits_and_fk_match_repo_urdf(sim, side):
    model, data, arms = sim
    np.testing.assert_allclose(arms[side].range, LIMITS, atol=1e-4)
    for q, xyz in FK:
        arms[side].set(data, q)
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(arms[side].tip_in_base(data), xyz, atol=1e-5)


def test_both_arms_map_one_truck_to_one_place(sim):
    model, data, arms = sim
    points = []
    for side, arm in arms.items():
        local = np.array((*to_arm(side, .45, .1), TARGET_Z))
        points.append(data.xpos[arm.base]+data.xmat[arm.base].reshape(3, 3) @ local)
    np.testing.assert_allclose(points[0], points[1], atol=1e-9)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_reaches_truck_hover(sim, side):
    model, data, arms = sim
    arm = arms[side]
    goal = (*to_arm(side, .45, .05), TARGET_Z)
    q = arm.solve(goal, arm.measured(data))
    assert q is not None
    move(model, data, arm, q)
    # Position servos droop under gravity, as the real ones do; 4 cm bounds it.
    assert np.linalg.norm(arm.tip_in_base(data)-goal) < .04


def test_rest_pose_is_stable(sim):
    model, data, arms = sim
    error = move(model, data, arms['left'], REST, settle=3)
    assert np.isfinite(error).all() and np.max(np.abs(error)) < .15


@pytest.mark.parametrize('side', ['left', 'right'])
def test_tracking_holds_at_cutoff_and_resumes_after_sub_deadband_crossing(side, monkeypatch):
    model, data = build(tracking_side=side)
    arm = start(model, data)[side]
    truck_pos = data.mocap_pos[model.body('truck').mocapid[0]]
    commands = []
    heights = []
    step = mujoco.mj_step

    def record_height(model, data):
        step(model, data)
        heights.append(arm.tip_in_base(data)[2])

    class ScriptedViewer:
        def is_running(self):
            return len(commands) < 750

        def sync(self):
            frame = len(commands)
            commands.append(data.ctrl[arm.act].copy())
            targets = {0: (.45, 0.), 12: (.4505, 0.), 40: (.45, 0.), 350: (.40, .20)}
            if frame in targets:
                truck_pos[:2] = to_arm(side, *targets[frame])

    monkeypatch.setattr('aloha_sim.time.sleep', lambda _: None)
    monkeypatch.setattr(mujoco, 'mj_step', record_height)
    follow_truck(model, data, arm, ScriptedViewer())

    assert np.linalg.norm(commands[12] - commands[0]) > .01
    np.testing.assert_array_equal(commands[12:41], np.tile(commands[12], (29, 1)))
    assert np.linalg.norm(commands[350] - commands[40]) > .1
    assert min(heights) >= TARGET_Z
    np.testing.assert_allclose(arm.tip_in_base(data), (.40, .20, TARGET_Z), atol=.01)


def test_right_viewer_starts_at_ready_and_tracks_without_moving_truck(monkeypatch):
    from contextlib import nullcontext

    class StationaryViewer:
        frames = 0

        def is_running(self):
            return self.frames < 750

        def sync(self):
            self.frames += 1

    def check_startup(model, data, arm, viewer, ready_hold):
        np.testing.assert_allclose(arm.measured(data), READY)
        np.testing.assert_allclose(data.mocap_pos[model.body('truck').mocapid[0], :2], (.5152, 0.))
        assert ready_hold > 0
        follow_truck(model, data, arm, viewer, ready_hold)
        np.testing.assert_allclose(arm.tip_in_base(data), (.45, 0., TARGET_Z), atol=.01)

    monkeypatch.setattr('sys.argv', ['aloha_sim.py', '--arm', 'right'])
    monkeypatch.setattr('aloha_sim.drag_viewer', lambda *args: nullcontext(StationaryViewer()))
    monkeypatch.setattr('aloha_sim.follow_truck', check_startup)
    monkeypatch.setattr('aloha_sim.time.sleep', lambda _: None)
    main()


def test_coord_hands_off_both_ways_and_holds_in_gap():
    model, data = build(tracking_side='coord')
    arms = start(model, data)
    tracker = CoordinatedTracker(model, data, arms)
    truck_pos = data.mocap_pos[model.body('truck').mocapid[0]]

    def track(xy, active, standby):
        truck_pos[:2] = xy
        for _ in range(900):
            tracker.update(xy)
            for _ in range(8):
                tracker.step()
                assert min(arm.tip_in_base(data)[2] for arm in arms.values()) >= TARGET_Z
        assert tracker.active == active
        np.testing.assert_allclose(arms[active].tip_in_base(data),
                                   (*to_arm(active, *xy), TARGET_Z), atol=.01)
        np.testing.assert_allclose(arms[standby].measured(data), READY, atol=.02)

    track((.45, .10), 'left', 'right')
    commands = data.ctrl.copy()
    tracker.update((BASE_SEPARATION / 2, 0.))
    tracker.step()
    assert tracker.active is None
    np.testing.assert_array_equal(data.ctrl, commands)
    track((BASE_SEPARATION - .45, -.10), 'right', 'left')
    track((.40, .10), 'left', 'right')


def test_coord_ignores_rapid_crossings_and_resumes_after_stable_reentry():
    model, data = build(tracking_side='coord')
    arms = start(model, data)
    tracker = CoordinatedTracker(model, data, arms)
    left_xy = (.45, .10)
    right_xy = (.5152, -.10)
    heights = []

    def advance(xy, frames):
        data.mocap_pos[model.body('truck').mocapid[0], :2] = xy
        for _ in range(frames):
            tracker.update(xy)
            moving = tracker.extended if tracker.parking else tracker.active
            still = [arm for side, arm in arms.items() if side != moving]
            commands = [data.ctrl[arm.act].copy() for arm in still]
            for _ in range(8):
                tracker.step()
                heights.append(arms['left'].tip_in_base(data)[2])
            for arm, command in zip(still, commands):
                np.testing.assert_array_equal(data.ctrl[arm.act], command)

    advance(left_xy, 500)
    assert tracker.active == 'left'

    # Brief excursions across either cutoff stop motion without starting a handoff.
    for _ in range(12):
        advance(right_xy, 2)
        assert not tracker.parking and tracker.active is None
        advance(left_xy, 2)
        assert tracker.active is None

    advance(right_xy, 36)
    assert tracker.parking
    for _ in range(12):
        advance(left_xy, 2)
        advance(right_xy, 2)
        assert tracker.parking
    outgoing = tracker.trackers['left']
    assert 0 < outgoing.distance < outgoing.distances[-1]

    advance(left_xy, 16)
    assert tracker.active == 'left'
    assert not tracker.parking
    advance(left_xy, 500)
    assert min(heights) >= TARGET_Z
    np.testing.assert_allclose(arms['right'].measured(data), READY, atol=.02)
    np.testing.assert_allclose(arms['left'].tip_in_base(data), (*left_xy, TARGET_Z), atol=.01)


def test_coord_retraces_executed_path_if_return_ik_fails(monkeypatch):
    from aloha_sim import plan_hover

    def reject_return(arm, command, target_xy, *, ready=False):
        if ready:
            return None
        return plan_hover(arm, command, target_xy)

    monkeypatch.setattr('aloha_sim.plan_hover', reject_return)
    model, data = build(tracking_side='coord')
    arms = start(model, data)
    tracker = CoordinatedTracker(model, data, arms)
    for xy in ((.45, .10), (.5152, -.10)):
        data.mocap_pos[model.body('truck').mocapid[0], :2] = xy
        for _ in range(900):
            tracker.update(xy)
            for _ in range(8):
                tracker.step()
                assert min(arm.tip_in_base(data)[2] for arm in arms.values()) >= TARGET_Z
    assert tracker.active == 'right'
    np.testing.assert_allclose(arms['left'].measured(data), READY, atol=.02)
    np.testing.assert_allclose(arms['right'].tip_in_base(data), (.45, .10, TARGET_Z), atol=.01)


def test_virtual_hand_only_confirms_after_being_moved_and_released():
    from hand_target import StableHandTarget, VirtualHand

    model, data = build('coord')
    start(model, data)
    hand = VirtualHand(model, data)
    gate = StableHandTarget()
    assert not hand.visible and hand.observation() is None
    hand.show()
    assert hand.visible and hand.observation() is None
    hand.grab()
    hand.move((0.30, 0.10))
    assert hand.observation() is None
    hand.release()
    assert hand.observation() is None  # The release restarts confirmation.

    for timestamp in np.linspace(0.0, 1.4, 15):
        data.time = timestamp
        assert gate.update(hand.observation()) is None
    hand.grab()
    hand.move((0.31, 0.10))
    hand.release()
    assert gate.update(hand.observation()) is None

    for timestamp in np.linspace(2.0, 3.4, 15):
        data.time = timestamp
        assert gate.update(hand.observation()) is None
    data.time = 3.5
    xy = gate.update(hand.observation())
    np.testing.assert_allclose(xy, (0.31, 0.10))
    hand.confirm(xy)
    assert not hand.visible and hand.observation() is None
    np.testing.assert_allclose(hand.marker, xy)
    hand.clear()
    assert hand.marker is None


def test_grasp_mode_picks_holds_transports_and_places_both_arms(monkeypatch):
    from aloha_sim import follow_grasp, place_vial

    model, data = build(tracking_side='coord')
    arms = start(model, data)
    tracker = CoordinatedTracker(model, data, arms)
    vial = model.body('vial').id
    pickups = ((0.33, 0.0), (BASE_SEPARATION - 0.33, 0.0))
    drops = ((0.38, 0.12), (BASE_SEPARATION - 0.38, -0.12))
    completed = []

    from hand_target import VirtualHand
    hand = VirtualHand(model, data)
    place_vial(model, data, (BASE_SEPARATION / 2, 0.0))

    class ScriptedViewer:
        frames = 0
        requested = 0
        last_unlock = 0
        holding = False
        hand_started = None
        hand_stage = 0
        lifted_height = None

        def is_running(self):
            return self.frames < 9000 and not (
                len(completed) == 2 and self.frames - self.last_unlock > 50)

        def sync(self):
            self.frames += 1
            if self.holding:
                assert data.xpos[vial, 2] >= self.lifted_height - 0.006

        def take_grasp_request(self):
            if self.requested >= len(pickups) or self.requested != len(completed):
                return False
            if self.frames - self.last_unlock < 15:
                return False
            place_vial(model, data, pickups[self.requested])
            self.requested += 1
            return True

        def set_status(self, message):
            if message.startswith('Holding vial'):
                self.holding = True
                self.lifted_height = data.xpos[vial, 2]
                self.hold_started = data.time
            elif message == 'Transporting at constant height':
                assert data.time - self.hold_started >= 3.0
                assert not hand.visible
                np.testing.assert_allclose(hand.marker, drops[len(completed)])
            elif message == 'Lowering vertically':
                self.holding = False
            assert 'Cycle stopped' not in message

        def show_hand(self):
            assert self.holding and not hand.visible
            assert data.xpos[vial, 2] > 0.06
            hand.show()
            self.hand_started = data.time
            self.hand_stage = 0

        def hand_observation(self):
            elapsed = data.time - self.hand_started
            if elapsed >= 1.0 and self.hand_stage == 0:
                # Place the hand in the wrong arm's workspace first.
                hand.grab()
                hand.move(drops[1 - len(completed)])
                hand.release()
                self.hand_stage = 1
            if elapsed >= 1.5 and self.hand_stage == 1:
                hand.grab()
                hand.move(drops[len(completed)])
                hand.release()
                self.hand_stage = 2
            return hand.observation()

        def confirm_hand_target(self, xy):
            hand.confirm(xy)

        def clear_hand(self):
            hand.clear()

        def unlock_grasp(self):
            assert not hand.visible and hand.marker is None
            np.testing.assert_allclose(data.xpos[vial, :2], drops[len(completed)], atol=0.015)
            for arm in arms.values():
                np.testing.assert_allclose(arm.measured(data), READY, atol=0.02)
            completed.append(data.xpos[vial].copy())
            self.last_unlock = self.frames

    monkeypatch.setattr('aloha_sim.time.sleep', lambda _: None)
    follow_grasp(model, data, tracker, ScriptedViewer())
    assert len(completed) == 2
    assert abs(data.xpos[vial, 2] - 0.0216) < 0.003
