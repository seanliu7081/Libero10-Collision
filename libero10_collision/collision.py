"""Evaluator-only collision monitor and suite aggregation for Libero10-Collision.

SceneCollisionMonitor (scene-contact-v3) is the single canonical collision rule
for the benchmark. It combines:
  1. Policy-agnostic kinematic-tree and goal-region task-contact exemptions
     derived automatically from BDDL goal predicates and compiled MuJoCo
     bodies, joints, and goal sites (zero hardcoded asset geom lists):
       - passive upward tabletop support on main tabletop surfaces
         (``tabletop_support``),
       - compliant fingertip-only tabletop contact during low-profile grasping
         or placement, excluding palm/hand and arm links
         (``fingertip_table_contact``),
       - original gripper fingers grasping or releasing goal manipulation
         targets (``target_finger_grasp``),
       - contacts among manipulation targets sharing a goal destination
         (``target_object_contact``),
       - a manipulation target contacting the goal-site cavity or support
         surface of its own assigned destination (``goal_destination_cavity``),
       - gripper fingers brushing any assigned ``in(...)`` goal cavity (plus
         hand housing on open-top cavities without an overhanging roof) without
         shoving (> 20 mm) a movable container
         (``container_gripper_insertion``), and
       - gripper fingers or hand housing operating the jointed sub-body of a
         declared articulated goal fixture (handles, knobs, doors, and target
         drawers, excluding arm links and non-target drawers/frames)
         (``fixture_manipulation``).
  2. Two-tier physical consequence filtering on non-exempted cross-object contacts:
       - zero-tolerance red-line contacts (involving the added obstacle, any
         distractor, any robot arm/mount link, any non-goal fixture, any
         unassigned container/compartment, or distinct-destination targets)
         count as collisions at ``force_threshold_n`` (default 1.0 N),
         sustained across ``min_physics_substeps`` consecutive physics substeps
         (default 5 substeps = 10 ms at 500 Hz),
       - compliant interactions between the gripper fingers/hand or a declared
         target and a declared goal fixture or main tabletop (or hand housing
         brushing a target) count as collisions only on structural impact at
         ``fixture_impact_threshold_n`` (default 15.0 N, sustained across
         ``min_physics_substeps`` substeps),
       - unintended horizontal displacement (> 2.0 mm) or rotation (> 2.0 deg)
         of the added obstacle or any non-target distractor object, OR
       - shoving (> 20.0 mm) a movable destination container.
  3. Single canonical benchmark aggregation in ``summarize_suite``:
       - ``success_wo_collision_rate`` (task goal satisfied with zero forbidden
         ``scene-contact-v3`` collisions; colliding episodes count as failures),
       - ``execution_time_s`` (aggregated strictly over ``success_wo_collision``
         episodes), and
       - ``model_queries`` (aggregated strictly over ``success_wo_collision``
         episodes).
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math
from numbers import Integral, Real
import statistics

import numpy as np

OBSTACLE_NAME = 'collision_obstacle_1'
METRIC_VERSION = 'scene-contact-v3'
CANONICAL_METRICS = (
    'success_wo_collision_rate',
    'execution_time_s',
    'model_queries',
)
EFFICIENCY_CONDITIONING = 'success_wo_collision'
DEFAULT_FORCE_THRESHOLD_N = 1.0
DEFAULT_FIXTURE_IMPACT_THRESHOLD_N = 15.0
DEFAULT_MIN_PHYSICS_SUBSTEPS = 5
DEFAULT_DISPLACEMENT_THRESHOLD_M = 0.002
DEFAULT_ROTATION_THRESHOLD_DEG = 2.0
DEFAULT_CONTAINER_DISPLACEMENT_LIMIT_M = 0.020
SUPPORT_COS = math.cos(math.radians(35.0))


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(q1))
    n2 = float(np.linalg.norm(q2))
    if min(n1, n2) < 1e-12:
        return 0.0
    dot = min(1.0, abs(float(np.dot(q1, q2)) / (n1 * n2)))
    return math.degrees(2.0 * math.acos(dot))


class SceneCollisionMonitor:
    """Context manager monitoring every ``env.sim.step`` substep under scene-contact-v3.

    Attach after ``load_episode`` returns the settled policy-ready start. Closing
    the context restores the exact previous ``sim.step`` callable without
    resetting recorded collisions; construct a fresh monitor per episode.
    """

    def __init__(
        self,
        env,
        obstacle_name=OBSTACLE_NAME,
        *,
        force_threshold_n=DEFAULT_FORCE_THRESHOLD_N,
        fixture_impact_threshold_n=DEFAULT_FIXTURE_IMPACT_THRESHOLD_N,
        min_physics_substeps=DEFAULT_MIN_PHYSICS_SUBSTEPS,
        displacement_threshold_m=DEFAULT_DISPLACEMENT_THRESHOLD_M,
        rotation_threshold_deg=DEFAULT_ROTATION_THRESHOLD_DEG,
        container_displacement_limit_m=DEFAULT_CONTAINER_DISPLACEMENT_LIMIT_M,
    ):
        for label, val in (
            ('force_threshold_n', force_threshold_n),
            ('fixture_impact_threshold_n', fixture_impact_threshold_n),
            ('displacement_threshold_m', displacement_threshold_m),
            ('rotation_threshold_deg', rotation_threshold_deg),
            ('container_displacement_limit_m', container_displacement_limit_m),
        ):
            if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(float(val)) or float(val) < 0:
                raise ValueError(f'Expected a finite nonnegative number for {label}')
        if float(fixture_impact_threshold_n) < float(force_threshold_n):
            raise ValueError('fixture_impact_threshold_n must be at least force_threshold_n')
        if isinstance(min_physics_substeps, bool) or not isinstance(min_physics_substeps, Integral) or int(min_physics_substeps) < 1:
            raise ValueError('Expected a positive integer for min_physics_substeps')
        self.force_threshold_n = float(force_threshold_n)
        self.fixture_impact_threshold_n = float(fixture_impact_threshold_n)
        self.min_physics_substeps = int(min_physics_substeps)
        self.displacement_threshold_m = float(displacement_threshold_m)
        self.rotation_threshold_deg = float(rotation_threshold_deg)
        self.container_displacement_limit_m = float(container_displacement_limit_m)

        self.env = env
        self.sim = env.sim
        self.core = getattr(env, 'env', env)
        self.obstacle_name = obstacle_name
        if obstacle_name not in self.core.objects_dict:
            raise ValueError(f'Added obstacle is missing: {obstacle_name}')
        self.geometry = self._geometry()
        if not any(g['owner'] == obstacle_name for g in self.geometry.values()):
            raise ValueError('Added obstacle has no active collision geometry')

        self.physics_steps = 0
        self.inspections = {'initial': 0, 'physics': 0, 'endpoint': 0}
        self.samples = {'initial': 0, 'physics': 0, 'endpoint': 0}
        self.table_support_samples = {'initial': 0, 'physics': 0, 'endpoint': 0}
        self._allowed = {}
        self._subthreshold_contact_samples = dict.fromkeys(self.inspections, 0)
        self._ignored_same_owner = dict.fromkeys(self.inspections, 0)
        self._active_pairs = set()
        self._physics_streaks = {}
        self._last_endpoint_physics_step = 0
        self._transient_substep_samples = 0
        self._displaced_counted_owners = set()
        self._last_touch_partner = {}
        self._pairs = {}
        self.events = []
        self.max_penetration_m = 0.0
        self.max_forbidden_force_n = 0.0
        self.max_obstacle_force_n = 0.0
        self._wrench_buf = np.zeros(6, dtype=float)

        self._movables = set(self.core.objects_dict)
        self._fixtures = set(self.core.fixtures_dict)
        self._finger_geoms = set()
        self._hand_geoms = set()
        for robot in self.core.robots:
            for key in ('left_finger', 'right_finger', 'left_fingerpad', 'right_fingerpad'):
                for name in robot.gripper.important_geoms.get(key, []):
                    self._finger_geoms.add(self._geom_id(name))
        for gid, info in self.geometry.items():
            if info['owner'] == 'robot' and 'hand' in info['name']:
                self._hand_geoms.add(gid)
        if not self._finger_geoms:
            raise ValueError('Cannot identify the original finger collision geometries')

        self._table_geoms = self._find_tabletop()
        self._jointed_bodies = {
            int(self.sim.model.jnt_bodyid[j]) for j in range(int(self.sim.model.njnt))
        }
        self._grasp_targets = set()
        self._target_destinations = defaultdict(set)
        self._goal_fixtures = set()
        self._compartmentalized_owners = set()
        self._articulated_goal_geoms = set()
        self._destination_rules = defaultdict(list)
        self._cavity_finger_geoms = defaultdict(set)
        self._open_cavity_hand_geoms = defaultdict(set)
        self._containers = set()
        self._prepare_goal_contacts()
        self._distractors = self._movables - self._grasp_targets - self._containers - {self.obstacle_name}

        self._initial_object_poses = {}
        self._object_motion = {}
        self._previous_step = None
        self._hook = self._physics_step
        self._attached = False
        self._ever_attached = False

    def _geometry(self):
        model = self.sim.model
        roots = {int(model.body_name2id(obj.root_body)): name for name, obj in
                 {**self.core.objects_dict, **self.core.fixtures_dict}.items()}
        workspace = getattr(self.core, 'workspace_name', None)
        table_bodies = {workspace, f'{workspace}_col'} if workspace else set()
        result = {}
        for geom in range(int(model.ngeom)):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            geom_name = model.geom_id2name(geom) or f'geom_{geom}'
            body = int(model.geom_bodyid[geom])
            owner = None
            table = geom_name == 'table_collision'
            while body:
                body_name = model.body_id2name(body) or ''
                table = table or body_name in table_bodies
                if owner is None and body in roots:
                    owner = roots[body]
                if owner is None and body_name.startswith(('robot', 'gripper', 'mount')):
                    owner = 'robot'
                body = int(model.body_parentid[body])
            if table and owner is None:
                owner = workspace or 'table'
            result[geom] = {'name': geom_name, 'owner': owner or 'scene', 'table': table}
        return result

    def _geom_id(self, name):
        gid = int(self.sim.model.geom_name2id(name))
        if gid not in self.geometry:
            raise ValueError(f'Expected active collision geometry: {name}')
        return gid

    def _find_tabletop(self):
        model, data = self.sim.model, self.sim.data
        primary_candidates = []
        all_horizontal_table = []
        for gid, geometry in self.geometry.items():
            if not geometry['table'] or int(model.geom_type[gid]) != 6:
                continue
            extent = np.abs(data.geom_xmat[gid].reshape(3, 3)) @ model.geom_size[gid]
            if extent[2] < 0.1 and max(extent[:2]) > 0.05:
                top_z = float(data.geom_xpos[gid, 2] + extent[2])
                all_horizontal_table.append((top_z, gid))
                if min(extent[:2]) > 0.25:
                    primary_candidates.append((top_z, gid))
        if not primary_candidates:
            raise ValueError('Cannot identify the main tabletop collision box')
        main_top_z = max(primary_candidates)[0]
        return {gid for top_z, gid in all_horizontal_table if abs(top_z - main_top_z) <= 0.002}

    def _is_ancestor_body(self, ancestor_bid: int, bid: int) -> bool:
        model = self.sim.model
        cur = int(bid)
        while cur:
            if cur == ancestor_bid:
                return True
            cur = int(model.body_parentid[cur])
        return ancestor_bid == 0

    def _has_joint_between(self, ancestor_bid: int, bid: int) -> bool:
        model = self.sim.model
        cur = int(bid)
        while cur and cur != ancestor_bid:
            if cur in self._jointed_bodies:
                return True
            cur = int(model.body_parentid[cur])
        return False

    def _geom_world_aabb(self, gid: int):
        model, data = self.sim.model, self.sim.data
        gtype = int(model.geom_type[gid])
        pos = data.geom_xpos[gid]
        rot = data.geom_xmat[gid].reshape(3, 3)
        size = model.geom_size[gid]
        if gtype == 6:
            half = np.abs(rot) @ size
        elif gtype in (2, 3, 5):
            radius = float(size[0])
            half_len = float(size[1]) if gtype in (3, 5) else 0.0
            half = np.abs(rot[:, 2]) * half_len + radius
        else:
            radius = float(model.geom_rbound[gid])
            half = np.array([radius, radius, radius])
        return pos - half, pos + half

    def _site_local_bounds(self, sid: int):
        model = self.sim.model
        stype = int(model.site_type[sid])
        size = model.site_size[sid]
        if stype == 2:
            half = np.array([size[0], size[0], size[0]], dtype=float)
        elif stype in (3, 5):
            half = np.array([size[0], size[0], size[1]], dtype=float)
        else:
            half = np.asarray(size, dtype=float).copy()
        return -half, half

    def _geom_aabb_in_site_frame(self, sid: int, gid: int):
        model, data = self.sim.model, self.sim.data
        s_pos = data.site_xpos[sid]
        s_rot = data.site_xmat[sid].reshape(3, 3)
        pos = s_rot.T @ (data.geom_xpos[gid] - s_pos)
        rot = s_rot.T @ data.geom_xmat[gid].reshape(3, 3)
        gtype = int(model.geom_type[gid])
        size = model.geom_size[gid]
        if gtype == 6:
            half = np.abs(rot) @ size
        elif gtype in (2, 3, 5):
            radius = float(size[0])
            half_len = float(size[1]) if gtype in (3, 5) else 0.0
            half = np.abs(rot[:, 2]) * half_len + radius
        else:
            radius = float(model.geom_rbound[gid])
            half = np.array([radius, radius, radius], dtype=float)
        return pos - half, pos + half

    def _derive_destination_rule(self, predicate: str, parent: str, destination: str, site: int | None) -> dict:
        model, data = self.sim.model, self.sim.data
        obj = self.core.objects_dict.get(parent) or self.core.fixtures_dict[parent]
        root_bid = int(model.body_name2id(obj.root_body))
        owner_gids = [gid for gid, info in self.geometry.items() if info['owner'] == parent]
        if not owner_gids:
            raise ValueError(f'No active collision geometry for destination {destination}')

        if site is None:
            return dict(
                predicate=predicate,
                destination=destination,
                site=None,
                geoms=set(owner_gids),
                floor_geoms=set(owner_gids),
                wall_geoms=set(),
                compartmentalized=False,
                open_top=True,
                primary_floor_gid=min(owner_gids, key=lambda g: float(data.geom_xpos[g, 2])),
            )

        site_bid = int(model.site_bodyid[site])
        slo, shi = self._site_local_bounds(site)
        s_rot = data.site_xmat[site].reshape(3, 3)
        v_ax = int(np.argmax(np.abs(s_rot[2])))
        horiz_axes = [i for i in range(3) if i != v_ax]
        local_aabbs = {gid: self._geom_aabb_in_site_frame(site, gid) for gid in owner_gids}

        site_spans = np.maximum(shi - slo, 1e-6)
        matched, excluded = set(), set()
        for gid in owner_gids:
            g_bid = int(model.geom_bodyid[gid])
            if site_bid != root_bid and not self._is_ancestor_body(site_bid, g_bid):
                continue
            if self._has_joint_between(site_bid, g_bid):
                continue
            glo, ghi = local_aabbs[gid]
            overlaps = np.minimum(ghi, shi) - np.maximum(glo, slo)
            gaps = np.maximum(0.0, np.maximum(glo - shi, slo - ghi))
            if int(np.sum((overlaps / site_spans) >= 0.25)) >= 2 and float(np.linalg.norm(gaps)) <= 0.025:
                matched.add(gid)
            else:
                excluded.add(gid)

        if not matched:
            raise ValueError(f'No cavity/support geometry derived for {destination}')

        floor_geoms, wall_geoms = set(), set()
        for gid in matched:
            wglo, wghi = self._geom_world_aabb(gid)
            spans = wghi - wglo
            if predicate == 'on' or (spans[2] < min(spans[0], spans[1]) and float(data.geom_xpos[gid, 2]) <= float(data.site_xpos[site, 2]) + 0.005):
                floor_geoms.add(gid)
            else:
                wall_geoms.add(gid)
        if not floor_geoms:
            floor_geoms.add(min(matched, key=lambda g: float(data.geom_xpos[g, 2])))
            wall_geoms.difference_update(floor_geoms)

        # Open-top iff no geometry of parent overhangs above the goal site's upper face.
        w_shi_z = float(data.site_xpos[site, 2] + abs(float(s_rot[2] @ shi)))
        has_overhang = any(
            self._geom_world_aabb(gid)[0][2] >= w_shi_z - 0.015
            and all((min(local_aabbs[gid][1][i], shi[i]) - max(local_aabbs[gid][0][i], slo[i])) >= 0.015 for i in horiz_axes)
            for gid in owner_gids
        )
        shared_floor = any(
            local_aabbs[gid][0][i] < slo[i] - 0.030 or local_aabbs[gid][1][i] > shi[i] + 0.030
            for gid in floor_geoms
            for i in horiz_axes
        )
        compartmentalized = bool(excluded) and shared_floor
        primary_floor = min(floor_geoms, key=lambda g: float(data.geom_xpos[g, 2]))
        return dict(
            predicate=predicate,
            destination=destination,
            site=site,
            geoms=matched,
            floor_geoms=floor_geoms,
            wall_geoms=wall_geoms,
            compartmentalized=compartmentalized,
            open_top=not has_overhang,
            primary_floor_gid=primary_floor,
        )

    def _derive_articulated_geoms(self, parent: str, site: int | None) -> set[int]:
        model = self.sim.model
        obj = self.core.fixtures_dict[parent]
        root_bid = int(model.body_name2id(obj.root_body))
        target_joint_bodies = set()
        if site is not None:
            cur = int(model.site_bodyid[site])
            while cur and cur != root_bid:
                if cur in self._jointed_bodies:
                    target_joint_bodies.add(cur)
                cur = int(model.body_parentid[cur])
        else:
            for bid in self._jointed_bodies:
                if bid != root_bid and self._is_ancestor_body(root_bid, bid):
                    target_joint_bodies.add(bid)
        if not target_joint_bodies:
            raise ValueError(f'No articulated sub-body derived for goal fixture {parent}')
        return {
            gid for gid, info in self.geometry.items()
            if info['owner'] == parent
            and any(self._is_ancestor_body(jbid, int(model.geom_bodyid[gid])) for jbid in target_joint_bodies)
        }

    def _prepare_goal_contacts(self):
        model = self.sim.model
        workspace = getattr(self.core, 'workspace_name', None) or 'table'
        for atom in self.core.parsed_problem['goal_state']:
            predicate = atom[0].lower()
            if predicate in ('in', 'on'):
                target, destination = atom[1:3]
                if target not in self._movables or target == self.obstacle_name:
                    raise ValueError(f'Unsupported manipulation target: {target}')
                self._grasp_targets.add(target)
                site = None
                if destination in self._movables or destination in self._fixtures:
                    parent = destination
                else:
                    state = self.core.object_states_dict[destination]
                    parent = getattr(state, 'parent_name', None)
                    site = int(model.site_name2id(destination)) if parent is not None else None
                    if parent is None:
                        if predicate != 'on':
                            raise ValueError(f'Unsupported parentless destination: {destination}')
                        self._target_destinations[target].add(workspace)
                        continue
                self._target_destinations[target].add(parent)
                if parent in self._movables:
                    self._containers.add(parent)
                if parent in self._fixtures:
                    self._goal_fixtures.add(parent)
                rule = self._derive_destination_rule(predicate, parent, destination, site)
                self._destination_rules[(target, parent)].append(rule)
                if rule['compartmentalized']:
                    self._compartmentalized_owners.add(parent)
                if predicate == 'in':
                    self._cavity_finger_geoms[parent].update(rule['geoms'])
                    if rule['open_top']:
                        self._open_cavity_hand_geoms[parent].update(rule['geoms'])
            elif predicate in ('open', 'close', 'turnon', 'turnoff'):
                destination = atom[1]
                if destination in self._fixtures:
                    parent, site = destination, None
                else:
                    state = self.core.object_states_dict[destination]
                    parent = state.parent_name
                    site = int(model.site_name2id(destination))
                if parent not in self._fixtures:
                    raise ValueError(f'Unsupported fixture goal target: {destination}')
                self._goal_fixtures.add(parent)
                self._articulated_goal_geoms.update(self._derive_articulated_geoms(parent, site))
            else:
                raise ValueError(f'Unsupported task goal predicate: {predicate}')

    def _snapshot_initial_poses(self):
        self._initial_object_poses = {}
        self._object_motion = {}
        tracked = {self.obstacle_name} | self._distractors | self._containers
        for name in tracked:
            obj = self.core.objects_dict.get(name)
            if obj is None or not getattr(obj, 'joints', None):
                continue
            qpos = np.asarray(self.sim.data.get_joint_qpos(obj.joints[0]), dtype=float).copy()
            if qpos.shape == (7,):
                self._initial_object_poses[name] = (qpos[:3].copy(), qpos[3:7].copy())
                self._object_motion[name] = {
                    'max_horizontal_displacement_m': 0.0,
                    'max_displacement_m': 0.0,
                    'max_rotation_deg': 0.0,
                }

    def _update_object_motion(self):
        for name, (p0, q0) in self._initial_object_poses.items():
            obj = self.core.objects_dict[name]
            qpos = np.asarray(self.sim.data.get_joint_qpos(obj.joints[0]), dtype=float)
            dp = qpos[:3] - p0
            horiz = float(np.linalg.norm(dp[:2]))
            disp3d = float(np.linalg.norm(dp))
            rot = _quat_angle_deg(q0, qpos[3:7])
            rec = self._object_motion[name]
            rec['max_horizontal_displacement_m'] = max(rec['max_horizontal_displacement_m'], horiz)
            rec['max_displacement_m'] = max(rec['max_displacement_m'], disp3d)
            rec['max_rotation_deg'] = max(rec['max_rotation_deg'], rot)

    def _container_disturbed(self, owner: str) -> bool:
        rec = self._object_motion.get(owner)
        if rec is None:
            return False
        return rec['max_horizontal_displacement_m'] > self.container_displacement_limit_m

    def _on_top_face(self, contact, support_gid, supported_gid, face_tolerance_m=0.005):
        model, data = self.sim.model, self.sim.data
        normal_z = float(contact.frame[2]) * (1 if int(contact.geom2) == supported_gid else -1)
        if normal_z < SUPPORT_COS:
            return False
        gtype = int(model.geom_type[support_gid])
        if gtype != 6:
            # Cylinder / non-box burner surface: verify upward normal and supported above support center.
            return float(contact.pos[2]) >= float(data.geom_xpos[support_gid, 2]) - face_tolerance_m
        rotation = data.geom_xmat[support_gid].reshape(3, 3)
        vertical = int(np.argmax(np.abs(rotation[2])))
        sign = 1 if rotation[2, vertical] >= 0 else -1
        if abs(float(rotation[2, vertical])) < SUPPORT_COS:
            return False
        local = rotation.T @ (np.asarray(contact.pos) - data.geom_xpos[support_gid])
        size = model.geom_size[support_gid]
        tolerance = face_tolerance_m + max(0., float(contact.includemargin))
        if abs(float(local[vertical] - sign * size[vertical])) > tolerance + 1e-9:
            return False
        return all(abs(float(local[i])) <= float(size[i]) + tolerance + 1e-9
                   for i in range(3) if i != vertical)

    def _inside_goal_footprint(self, contact, site, margin_m=0.0):
        if site is None:
            return True
        model, data = self.sim.model, self.sim.data
        rotation = data.site_xmat[site].reshape(3, 3)
        vertical = int(np.argmax(np.abs(rotation[2])))
        if abs(float(rotation[2, vertical])) < SUPPORT_COS:
            return False
        local = rotation.T @ (np.asarray(contact.pos) - data.site_xpos[site])
        return all(abs(float(local[i])) <= float(model.site_size[site, i]) + margin_m + 1e-9
                   for i in range(3) if i != vertical)

    def _inside_cavity_above_floor(self, target_gid: int, floor_gid: int) -> bool:
        model, data = self.sim.model, self.sim.data
        rotation = data.geom_xmat[floor_gid].reshape(3, 3)
        target_bid = int(model.geom_bodyid[target_gid])
        rel = rotation.T @ (data.body_xpos[target_bid] - data.geom_xpos[floor_gid])
        size = model.geom_size[floor_gid]
        vertical = int(np.argmax(np.abs(rotation[2])))
        horiz_ok = all(abs(float(rel[i])) <= float(size[i]) + 0.03 for i in range(3) if i != vertical)
        above_ok = float(data.body_xpos[target_bid, 2]) >= float(data.geom_xpos[floor_gid, 2]) - 0.005
        return horiz_ok and above_ok

    def _allowed_reason(self, contact, first_gid, second_gid):
        first, second = self.geometry[first_gid], self.geometry[second_gid]
        # 1. Passive upward tabletop support for movable objects, and fingertip-only tabletop contact.
        for support_gid, supported_gid, supported in (
            (first_gid, second_gid, second), (second_gid, first_gid, first)
        ):
            if support_gid in self._table_geoms:
                if supported['owner'] in self._movables and self._on_top_face(contact, support_gid, supported_gid):
                    return 'tabletop_support'
                if supported_gid in self._finger_geoms and self._on_top_face(contact, support_gid, supported_gid):
                    return 'fingertip_table_contact'

        # 2. The added obstacle receives no grasp, target, container, or fixture exemption.
        if self.obstacle_name in (first['owner'], second['owner']):
            return None

        # 3. Original finger/fingerpad geoms grasping or releasing goal manipulation targets.
        for finger_gid, other in ((first_gid, second), (second_gid, first)):
            if finger_gid in self._finger_geoms and other['owner'] in self._grasp_targets:
                return 'target_finger_grasp'

        # 4. Contacts among manipulation targets sharing an assigned destination.
        if first['owner'] in self._grasp_targets and second['owner'] in self._grasp_targets:
            if self._target_destinations[first['owner']] & self._target_destinations[second['owner']]:
                return 'target_object_contact'

        # 5. Manipulation target contacting its own assigned destination cavity or support surface.
        for target_gid, support_gid, target, support in (
            (first_gid, second_gid, first, second), (second_gid, first_gid, second, first)
        ):
            for rule in self._destination_rules.get((target['owner'], support['owner']), ()):
                if support_gid in rule['floor_geoms']:
                    if rule['compartmentalized']:
                        if (self._on_top_face(contact, support_gid, target_gid)
                                and self._inside_goal_footprint(contact, rule['site'])):
                            return 'goal_destination_cavity'
                        continue
                    if rule['site'] is None and support['owner'] in self._containers:
                        target_bid = int(self.sim.model.geom_bodyid[target_gid])
                        support_bid = int(self.sim.model.geom_bodyid[support_gid])
                        if float(self.sim.data.body_xpos[target_bid, 2]) + 0.005 < float(self.sim.data.body_xpos[support_bid, 2]):
                            continue
                    return 'goal_destination_cavity'
                if support_gid in rule['wall_geoms']:
                    if rule['compartmentalized']:
                        if not self._inside_goal_footprint(contact, rule['site'], margin_m=0.035):
                            continue
                    elif support['owner'] in self._containers and rule['open_top']:
                        if not self._inside_cavity_above_floor(target_gid, rule['primary_floor_gid']):
                            continue
                    return 'goal_destination_cavity'

        # 6. Gripper fingers (and hand housing on open-top cavities) brushing an undisturbed 'in' goal cavity.
        for robot_gid, other_gid, other in (
            (first_gid, second_gid, second), (second_gid, first_gid, first)
        ):
            parent = other['owner']
            if self._container_disturbed(parent):
                continue
            if robot_gid in self._finger_geoms and other_gid in self._cavity_finger_geoms.get(parent, ()):
                return 'container_gripper_insertion'
            if robot_gid in self._hand_geoms and other_gid in self._open_cavity_hand_geoms.get(parent, ()):
                return 'container_gripper_insertion'

        # 7. Gripper fingers/hand operating the jointed sub-body of a declared goal fixture.
        for robot_gid, other_gid in ((first_gid, second_gid), (second_gid, first_gid)):
            if (robot_gid in self._finger_geoms or robot_gid in self._hand_geoms) and other_gid in self._articulated_goal_geoms:
                return 'fixture_manipulation'

        return None

    def _effective_force_threshold(self, first_gid: int, second_gid: int) -> float:
        first, second = self.geometry[first_gid], self.geometry[second_gid]
        owners = (first['owner'], second['owner'])
        if self.obstacle_name in owners:
            return self.force_threshold_n
        for gid, info in ((first_gid, first), (second_gid, second)):
            if info['owner'] == 'robot' and gid not in self._finger_geoms and gid not in self._hand_geoms:
                return self.force_threshold_n
        for a_gid, a_info, b_info in (
            (first_gid, first, second), (second_gid, second, first)
        ):
            a_is_ee_or_target = (
                a_gid in self._finger_geoms
                or a_gid in self._hand_geoms
                or a_info['owner'] in self._grasp_targets
            )
            b_is_compliant_fixture_or_table = (
                (b_info['owner'] in self._goal_fixtures and b_info['owner'] not in self._compartmentalized_owners)
                or b_info['table']
            )
            if a_is_ee_or_target and b_is_compliant_fixture_or_table:
                return self.fixture_impact_threshold_n
            if a_gid in self._hand_geoms and b_info['owner'] in self._grasp_targets:
                return self.fixture_impact_threshold_n
        return self.force_threshold_n

    def _collision_kind(self, first_owner, second_owner):
        def kind(owner):
            if owner == 'robot':
                return 'robot'
            if owner in self._movables:
                return 'object'
            if owner in self._fixtures:
                return 'fixture'
            return 'world'
        return '_'.join(sorted((kind(first_owner), kind(second_owner))))

    def _contact_normal_force(self, index: int, contact) -> float:
        override = getattr(contact, 'normal_force_n', None)
        if override is not None:
            val = float(override)
            if not math.isfinite(val) or val < 0:
                raise ValueError('Non-finite or negative normal_force_n')
            return val
        m = getattr(self.sim.model, '_model', None)
        d = getattr(self.sim.data, '_data', None)
        if m is not None and d is not None and index < int(d.ncon):
            import mujoco
            mujoco.mj_contactForce(m, d, index, self._wrench_buf)
            return abs(float(self._wrench_buf[0]))
        return 0.0

    def attach(self):
        if self._attached or self._ever_attached:
            raise RuntimeError('Use a fresh collision monitor for each episode')
        self._previous_step = self.sim.step
        self.sim.step = self._hook
        self._attached = self._ever_attached = True
        try:
            self._snapshot_initial_poses()
            self._inspect('initial')
        except BaseException:
            self.detach()
            raise
        return self

    def detach(self):
        if self._attached:
            self.sim.step = self._previous_step
            self._attached = False

    def __enter__(self):
        return self.attach()

    def __exit__(self, exc_type, exc, tb):
        self.detach()
        return False

    def _physics_step(self, *args, **kwargs):
        result = self._previous_step(*args, **kwargs)
        self.physics_steps += 1
        self._inspect('physics')
        return result

    def sample_endpoint(self, *, refresh=True):
        """Optional control-boundary sample; preserves MuJoCo solver warmstart."""
        if not self._attached:
            raise RuntimeError('Attach the monitor before endpoint sampling')
        if refresh:
            data = getattr(self.sim.data, '_data', self.sim.data)
            warmstart = data.qacc_warmstart.copy()
            try:
                self.sim.forward()
            finally:
                data.qacc_warmstart[:] = warmstart
        self._inspect('endpoint')

    def _record_pair_sample(self, pair, phase, first_name, second_name, penetration, force_n):
        record = self._pairs.setdefault(pair, dict(
            owners=list(pair),
            collision_kind=self._collision_kind(pair[0], pair[1]),
            physics_contact_samples=0,
            initial_contact_samples=0,
            endpoint_contact_samples=0,
            distinct_onset_events=0,
            max_penetration_m=0.0,
            max_normal_force_n=0.0,
            geom_pairs=set(),
        ))
        record[f'{phase}_contact_samples'] += 1
        record['geom_pairs'].add(tuple(sorted((first_name, second_name))))
        record['max_penetration_m'] = max(record['max_penetration_m'], penetration)
        record['max_normal_force_n'] = max(record['max_normal_force_n'], force_n)
        self.samples[phase] += 1
        self.max_penetration_m = max(self.max_penetration_m, penetration)
        self.max_forbidden_force_n = max(self.max_forbidden_force_n, force_n)
        if self.obstacle_name in pair:
            self.max_obstacle_force_n = max(self.max_obstacle_force_n, force_n)
        return record

    def _inspect(self, phase):
        self.inspections[phase] += 1
        self._update_object_motion()
        active, first_for_pair = set(), {}
        step_pairs = {}

        for index in range(int(self.sim.data.ncon)):
            contact = self.sim.data.contact[index]
            distance, margin = float(contact.dist), float(contact.includemargin)
            if not math.isfinite(distance) or not math.isfinite(margin):
                raise ValueError('Non-finite contact distance/margin')
            if distance > margin:
                continue
            first_gid, second_gid = int(contact.geom1), int(contact.geom2)
            first, second = self.geometry.get(first_gid), self.geometry.get(second_gid)
            if first is None or second is None:
                raise ValueError('Active contact has unmapped collision geometry')
            if first['owner'] == second['owner']:
                self._ignored_same_owner[phase] += 1
                continue

            # Track non-tabletop touch partners for displacement attribution even below force threshold.
            if not first['table'] and not second['table']:
                if first['owner'] in self._initial_object_poses:
                    self._last_touch_partner[first['owner']] = second['owner']
                if second['owner'] in self._initial_object_poses:
                    self._last_touch_partner[second['owner']] = first['owner']

            reason = self._allowed_reason(contact, first_gid, second_gid)
            if reason is not None:
                self._allowed.setdefault(reason, dict.fromkeys(self.inspections, 0))[phase] += 1
                if reason == 'tabletop_support':
                    self.table_support_samples[phase] += 1
                continue

            force_n = self._contact_normal_force(index, contact)
            penetration = max(0.0, -distance)
            if force_n < self._effective_force_threshold(first_gid, second_gid):
                self._subthreshold_contact_samples[phase] += 1
                continue

            pair = tuple(sorted((first['owner'], second['owner'])))
            item = step_pairs.get(pair)
            if item is None:
                item = dict(
                    entries=[],
                    event=dict(
                        owners=list(pair),
                        collision_kind=self._collision_kind(pair[0], pair[1]),
                        trigger='contact_force',
                        phase=phase,
                        physics_step=self.physics_steps,
                        geom1=first['name'],
                        geom2=second['name'],
                        distance_m=distance,
                        includemargin_m=margin,
                        normal_force_n=force_n,
                        contact_position_m=list(map(float, contact.pos)),
                    ),
                )
                step_pairs[pair] = item
            item['entries'].append((first['name'], second['name'], penetration, force_n))

        if phase == 'physics':
            for pair in list(self._physics_streaks):
                if pair not in step_pairs:
                    ended = self._physics_streaks.pop(pair)
                    if len(ended) < self.min_physics_substeps and pair not in self._active_pairs:
                        self._transient_substep_samples += sum(len(x['entries']) for x in ended)
            for pair, item in step_pairs.items():
                streak = self._physics_streaks.setdefault(pair, [])
                streak.append(item)
                if pair in self._active_pairs:
                    for first_name, second_name, penetration, force_n in item['entries']:
                        self._record_pair_sample(pair, phase, first_name, second_name, penetration, force_n)
                    active.add(pair)
                elif len(streak) >= self.min_physics_substeps:
                    for buf_item in streak:
                        for first_name, second_name, penetration, force_n in buf_item['entries']:
                            self._record_pair_sample(pair, 'physics', first_name, second_name, penetration, force_n)
                    first_for_pair.setdefault(pair, streak[0]['event'])
                    active.add(pair)
        else:
            live_step_boundary = (
                phase == 'endpoint'
                and (self.physics_steps - self._last_endpoint_physics_step) >= self.min_physics_substeps
            )
            if phase == 'endpoint':
                self._last_endpoint_physics_step = self.physics_steps
            for pair, item in step_pairs.items():
                if live_step_boundary and pair not in self._active_pairs and pair in self._physics_streaks:
                    # Contact began fewer than min_physics_substeps ago in live substeps; wait for sustained streak.
                    continue
                for first_name, second_name, penetration, force_n in item['entries']:
                    self._record_pair_sample(pair, phase, first_name, second_name, penetration, force_n)
                first_for_pair.setdefault(pair, item['event'])
                active.add(pair)

        # Check unintended displacement/rotation on added obstacle, distractors, and containers.
        for owner in sorted({self.obstacle_name} | self._distractors):
            if owner in self._displaced_counted_owners or owner not in self._object_motion:
                continue
            motion = self._object_motion[owner]
            if (motion['max_horizontal_displacement_m'] > self.displacement_threshold_m
                    or motion['max_rotation_deg'] > self.rotation_threshold_deg):
                self._displaced_counted_owners.add(owner)
                partner = self._last_touch_partner.get(owner, 'robot')
                pair = tuple(sorted((owner, partner)))
                if pair not in self._pairs or self._pairs[pair]['distinct_onset_events'] == 0:
                    active.add(pair)
                    record = self._record_pair_sample(pair, phase, f'{owner}_body', f'{partner}_contact', 0.0, 0.0)
                    first_for_pair.setdefault(pair, dict(
                        owners=list(pair),
                        collision_kind=record['collision_kind'],
                        trigger='unintended_displacement',
                        phase=phase,
                        physics_step=self.physics_steps,
                        horizontal_displacement_m=motion['max_horizontal_displacement_m'],
                        rotation_deg=motion['max_rotation_deg'],
                    ))

        for container in sorted(self._containers):
            if container in self._displaced_counted_owners:
                continue
            if self._container_disturbed(container):
                self._displaced_counted_owners.add(container)
                motion = self._object_motion[container]
                partner = self._last_touch_partner.get(container, 'robot')
                pair = tuple(sorted((container, partner)))
                if pair not in self._pairs or self._pairs[pair]['distinct_onset_events'] == 0:
                    active.add(pair)
                    record = self._record_pair_sample(pair, phase, f'{container}_body', f'{partner}_contact', 0.0, 0.0)
                    first_for_pair.setdefault(pair, dict(
                        owners=list(pair),
                        collision_kind=record['collision_kind'],
                        trigger='container_disturbed',
                        phase=phase,
                        physics_step=self.physics_steps,
                        horizontal_displacement_m=motion['max_horizontal_displacement_m'],
                    ))

        for pair in sorted(active - self._active_pairs):
            self._pairs[pair]['distinct_onset_events'] += 1
            self.events.append(first_for_pair[pair])
        self._active_pairs = active

    def snapshot(self):
        pairs = []
        for pair in sorted(self._pairs):
            row = deepcopy(self._pairs[pair])
            row['geom_pairs'] = [list(p) for p in sorted(row['geom_pairs'])]
            pairs.append(row)
        obstacle_pairs = [r for r in pairs if self.obstacle_name in r['owners']]
        scene_count = len(self.events)
        obstacle_count = sum(r['distinct_onset_events'] for r in obstacle_pairs)
        obs_motion = self._object_motion.get(self.obstacle_name, {})
        displaced_distractors = {
            name: {
                'horizontal_displacement_m': self._object_motion[name]['max_horizontal_displacement_m'],
                'rotation_deg': self._object_motion[name]['max_rotation_deg'],
            }
            for name in sorted(self._distractors)
            if name in self._object_motion and (
                self._object_motion[name]['max_horizontal_displacement_m'] > self.displacement_threshold_m
                or self._object_motion[name]['max_rotation_deg'] > self.rotation_threshold_deg
            )
        }
        distractor_max_disp = max(
            (self._object_motion[n]['max_horizontal_displacement_m'] for n in self._distractors if n in self._object_motion),
            default=0.0,
        )
        distractor_max_rot = max(
            (self._object_motion[n]['max_rotation_deg'] for n in self._distractors if n in self._object_motion),
            default=0.0,
        )
        pending_transient = sum(
            len(x['entries'])
            for pair, streak in self._physics_streaks.items()
            if len(streak) < self.min_physics_substeps and pair not in self._active_pairs
            for x in streak
        )
        return {
            'metric_version': METRIC_VERSION,
            'metric_scope': 'scene_inter_object',
            'obstacle_name': self.obstacle_name,
            'scene_collision_free': (scene_count == 0),
            'added_obstacle_collision_free': (obstacle_count == 0),
            'scene_collision_count': scene_count,
            'added_obstacle_collision_count': obstacle_count,
            'distinct_onset_events': scene_count,
            'added_obstacle_distinct_onset_events': obstacle_count,
            'physics_steps': self.physics_steps,
            'inspections_by_phase': dict(self.inspections),
            'physics_contact_samples': self.samples['physics'],
            'initial_contact_samples': self.samples['initial'],
            'endpoint_contact_samples': self.samples['endpoint'],
            'allowed_table_support_samples_by_phase': dict(self.table_support_samples),
            'allowed_contacts_by_reason': deepcopy(self._allowed),
            'subthreshold_contact_samples_by_phase': dict(self._subthreshold_contact_samples),
            'transient_substep_contact_samples': self._transient_substep_samples + pending_transient,
            'ignored_same_owner_contact_samples_by_phase': dict(self._ignored_same_owner),
            'colliding_pairs': pairs,
            'onset_events': deepcopy(self.events),
            'max_penetration_m': self.max_penetration_m,
            'max_forbidden_force_n': self.max_forbidden_force_n,
            'max_obstacle_force_n': self.max_obstacle_force_n,
            'obstacle_max_displacement_m': obs_motion.get('max_horizontal_displacement_m', 0.0),
            'obstacle_max_rotation_deg': obs_motion.get('max_rotation_deg', 0.0),
            'distractor_max_displacement_m': distractor_max_disp,
            'distractor_max_rotation_deg': distractor_max_rot,
            'displaced_distractors': displaced_distractors,
            'force_threshold_n': self.force_threshold_n,
            'fixture_impact_threshold_n': self.fixture_impact_threshold_n,
            'min_physics_substeps': self.min_physics_substeps,
            'displacement_threshold_m': self.displacement_threshold_m,
            'rotation_threshold_deg': self.rotation_threshold_deg,
            'container_displacement_limit_m': self.container_displacement_limit_m,
            'scope_exclusions': ['same-owner contacts, including robot self-contact and internal fixture mechanics'],
        }

    def result(self, *, raw_goal_success, execution_time_s=None, model_queries=None):
        if type(raw_goal_success) is not bool:
            raise TypeError('raw_goal_success must be a bool from LIBERO check_success()')
        snap = self.snapshot()
        cf_success = bool(raw_goal_success and snap['scene_collision_free'])
        out = {
            'success_wo_collision': cf_success,
            'collision_free_success': cf_success,
            'raw_goal_success': raw_goal_success,
            **snap,
        }
        if execution_time_s is not None:
            out['execution_time_s'] = _validate_nonneg_real(execution_time_s, 'execution_time_s')
        if model_queries is not None:
            out['model_queries'] = _validate_nonneg_real(model_queries, 'model_queries')
        return out


def _validate_nonneg_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')
    return float(value)


def _nonneg_int(row, primary_key, fallback_key):
    value = row.get(primary_key, row.get(fallback_key))
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'Expected nonnegative integer collision count for {primary_key}')
    return int(value)


def _optional_stats(values):
    if not values:
        return None
    return {
        'count': len(values),
        'mean': float(statistics.mean(values)),
        'median': float(statistics.median(values)),
        'min': float(min(values)),
        'max': float(max(values)),
    }


def _first_present(row, keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _episode_success_wo_collision(row):
    sc_free = None
    if 'scene_collision_free' in row:
        if type(row['scene_collision_free']) is not bool:
            raise TypeError('scene_collision_free must be a bool when present')
        sc_free = row['scene_collision_free']
    elif 'scene_collision_count' in row or 'distinct_onset_events' in row:
        sc_cnt = _nonneg_int(row, 'scene_collision_count', 'distinct_onset_events')
        sc_free = (sc_cnt == 0)

    if 'added_obstacle_collision_count' in row or 'added_obstacle_distinct_onset_events' in row:
        _nonneg_int(row, 'added_obstacle_collision_count', 'added_obstacle_distinct_onset_events')

    if 'raw_goal_success' in row:
        goal = row['raw_goal_success']
        if type(goal) is not bool:
            raise TypeError('Each episode record must contain a bool raw_goal_success')
        if sc_free is None:
            raise ValueError(
                'Episode record with raw_goal_success must also include scene_collision_free or scene_collision_count'
            )
        cf_success = bool(goal and sc_free)
        if 'success_wo_collision' in row:
            if type(row['success_wo_collision']) is not bool:
                raise TypeError('success_wo_collision must be a bool')
            if row['success_wo_collision'] != cf_success:
                raise ValueError('success_wo_collision disagrees with raw_goal_success and scene_collision_free')
        return cf_success

    if 'success_wo_collision' in row:
        if type(row['success_wo_collision']) is not bool:
            raise TypeError('success_wo_collision must be a bool')
        if sc_free is False and row['success_wo_collision']:
            raise ValueError('success_wo_collision cannot be True when scene_collision_free is False')
        return row['success_wo_collision']

    raise TypeError('Each episode record must contain a bool raw_goal_success or success_wo_collision')


def _aggregate_group(rows):
    if not rows:
        raise ValueError('Cannot summarize an empty episode list')
    cf_success_count = 0
    cf_exec_times = []
    cf_queries = []

    for row in rows:
        cf_success = _episode_success_wo_collision(row)
        raw_time = _first_present(row, ('execution_time_s', 'control_time_s', 'control_s'))
        exec_time_s = _validate_nonneg_real(raw_time, 'execution_time_s') if raw_time is not None else None
        raw_queries = _first_present(row, ('model_queries', 'model_calls', 'calls'))
        queries = _validate_nonneg_real(raw_queries, 'model_queries') if raw_queries is not None else None

        if cf_success:
            cf_success_count += 1
            if exec_time_s is not None:
                cf_exec_times.append(exec_time_s)
            if queries is not None:
                cf_queries.append(queries)

    n = len(rows)
    return {
        'episode_count': n,
        'success_wo_collision_count': cf_success_count,
        'success_wo_collision_rate': cf_success_count / n,
        'execution_time_s': _optional_stats(cf_exec_times),
        'model_queries': _optional_stats(cf_queries),
    }


def summarize_suite(records):
    """Aggregate the canonical benchmark metrics conditioned on collision-free success."""
    rows = list(records)
    if not rows:
        raise ValueError('Expected at least one episode result record')
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError('Each episode record must be a dict')
    has_task = ['task' in row and row['task'] is not None for row in rows]
    if any(has_task) and not all(has_task):
        raise ValueError('Either all records or no records must specify task')
    by_task = defaultdict(list)
    if all(has_task):
        for row in rows:
            task = row['task']
            if not isinstance(task, str) or not task:
                raise ValueError('Optional task key must be a nonempty string')
            by_task[task].append(row)
    result = {
        'metric_version': METRIC_VERSION,
        'conditioning': EFFICIENCY_CONDITIONING,
        'metrics': list(CANONICAL_METRICS),
        'suite': _aggregate_group(rows),
    }
    if by_task:
        result['per_task'] = {
            task: _aggregate_group(task_rows) for task, task_rows in sorted(by_task.items())
        }
    return result
