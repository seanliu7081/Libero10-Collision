"""Evaluator-only upright rule (upright-v1) on top of LIBERO goal success.

LIBERO's `In`/`On` predicates test a single reference point and never an object's orientation, so a mug lying on
its side in the microwave or a knocked-over obstacle still passes. upright-v1 adds:

* Fallen: the direction that pointed up in the settled start scene (after load_episode's ten HOLDs) now leans
  more than FALL_DEG from vertical. The start pose is each object's upright pose; this also covers assets whose
  model frame is y-up (most cans, bottles and cartons) and flat boxes (butter, cream cheese, pudding).
* Success (upright): LIBERO success and, after a scripted release and settle, no goal target and no other
  movable object fallen. Objects inside a basket's contain region may lie down. Fixtures cannot fall.
* Release and settle (only after LIBERO success; take the collision result first): open the gripper 0.5 s,
  raise the hand about 10 cm in 1 s, hold 2 s, with OSC_POSE delta actions at 20 Hz. A harness that switched
  the controller must switch back to OSC_POSE before calling release_and_judge.

Use: ``tracker = UprightTracker(env)`` right after load_episode, then at the end of the episode
``release_and_judge(env, tracker, monitor, settle=raw_goal_success)``.
"""
from __future__ import annotations

import math

import numpy as np

UPRIGHT_METRIC_VERSION = 'upright-v1'
FALL_DEG = 45.0
OBSTACLE_NAME = 'collision_obstacle_1'
OPEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
LIFT = [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, -1.0]      # OSC_POSE delta 0.4 x 0.05 m = 2 cm goal offset per step
SETTLE = {'control_hz': 20, 'open_steps': 10, 'lift_steps': 20, 'hold_steps': 40,
          'open_action': OPEN, 'lift_action': LIFT}


def up_axis(start_xmat):
    """Body-frame direction that points world-up in the start rotation (3x3, body to world)."""
    return np.asarray(start_xmat, dtype=float).reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])


def tilt_deg(xmat, axis):
    """Angle between the start up-direction, rotated by xmat, and world vertical."""
    v = np.asarray(xmat, dtype=float).reshape(3, 3) @ np.asarray(axis, dtype=float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(v[2] / np.linalg.norm(v))))))


def verdict(libero_success, objects):
    """objects: dicts with label, role, fallen, in_basket. Returns (success_upright, reasons)."""
    reasons = [] if libero_success else ['LIBERO goal not reached']
    for target, text in ((True, 'target fallen'), (False, 'object fallen')):
        names = [o['label'] for o in objects
                 if o['fallen'] and not o['in_basket'] and (o['role'] == 'target') == target]
        if names:
            reasons.append(f'{text}: ' + ', '.join(names))
    return not reasons, reasons


def object_label(name, obstacle_asset=None):
    if name == OBSTACLE_NAME:
        return f"{(obstacle_asset or 'obstacle').replace('_', ' ')} (added obstacle)"
    head, _, tail = name.rpartition('_')
    return (head if tail.isdigit() else name).replace('_', ' ')


class UprightTracker:
    """Records every movable object's start up-direction; evaluate() judges the current state."""

    def __init__(self, env, obstacle_asset=None):
        self.env, self.sim = env, env.sim
        self.core = getattr(env, 'env', env)
        goal = self.core.parsed_problem['goal_state']
        self.targets = {atom[1] for atom in goal if atom[0].lower() in ('in', 'on')}
        self.obstacle_asset = obstacle_asset
        model = self.sim.model
        self.bodies, self.axes = {}, {}
        for name, obj in self.core.objects_dict.items():
            body = int(model.body_name2id(obj.root_body))
            self.bodies[name] = body
            self.axes[name] = up_axis(self.sim.data.body_xmat[body])
        self.baskets = [(state, getattr(state, 'parent_name', None))
                        for name, state in self.core.object_states_dict.items()
                        if name.endswith('_contain_region')
                        and str(getattr(state, 'parent_name', '')).startswith('basket')]

    def role(self, name):
        return 'target' if name in self.targets else 'added obstacle' if name == OBSTACLE_NAME else 'object'

    def in_basket(self, name):
        state = self.core.object_states_dict[name]
        return any(parent != name and bool(region.check_contain(state)) for region, parent in self.baskets)

    def evaluate(self):
        out = []
        for name, body in self.bodies.items():
            tilt = tilt_deg(self.sim.data.body_xmat[body], self.axes[name])
            out.append({'name': name, 'label': object_label(name, self.obstacle_asset), 'role': self.role(name),
                        'tilt_deg': round(tilt, 1), 'fallen': tilt > FALL_DEG, 'in_basket': self.in_basket(name),
                        'position': [round(float(v), 4) for v in self.sim.data.body_xpos[body]]})
        return out


def release_and_judge(env, tracker, monitor=None, settle=True, policy_steps=None):
    """upright-v1 judgment of the current end state. settle runs only if LIBERO's goal holds now."""
    before = bool(env.check_success())
    objects_before = tracker.evaluate()
    settle_info = None
    if settle and before:
        robot = getattr(env, 'env', env).robots[0]
        onsets = len(monitor.events) if monitor is not None else None
        z0 = float(env.sim.data.site_xpos[robot.eef_site_id][2])
        for action, n in ((OPEN, SETTLE['open_steps']), (LIFT, SETTLE['lift_steps']), (OPEN, SETTLE['hold_steps'])):
            for _ in range(n):
                env.step(action)
        settle_info = {**SETTLE, 'eef_rise_m': round(float(env.sim.data.site_xpos[robot.eef_site_id][2]) - z0, 4),
                       'new_contact_onsets': None if onsets is None else len(monitor.events) - onsets}
    after = bool(env.check_success()) if settle_info else None
    objects = tracker.evaluate() if settle_info else objects_before
    for obj, start in zip(objects, objects_before):
        obj['tilt_before_release_deg'] = start['tilt_deg']
        obj['fell_during_release'] = bool(settle_info) and obj['fallen'] and not start['fallen']
    ok, reasons = verdict(before, objects)
    notes = []
    if settle_info and not after:
        notes.append("LIBERO's goal check fails after the release (not counted)")
    fell = [o['label'] for o in objects if o['fell_during_release'] and not o['in_basket']]
    if fell:
        notes.append('fell during the scripted release: ' + ', '.join(fell))
    return {'metric_version': UPRIGHT_METRIC_VERSION, 'fall_deg': FALL_DEG, 'settle': settle_info,
            'libero_success': before, 'libero_success_after_release': after, 'success_upright': ok,
            'reasons': reasons, 'notes': notes, 'objects': objects, 'policy_steps': policy_steps}
