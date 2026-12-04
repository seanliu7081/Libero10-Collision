"""Evaluator-only collision metrics and suite aggregation for Libero10-Collision.

SceneCollisionMonitorV3 (scene-contact-v3, current) counts contact spells by penetration (>= 2 mm), force
(>= 1 N for more than 5 substeps) or the movement they cause (> 10 mm or > 10 degrees); see its docstring.
SceneCollisionMonitor (scene-contact-v2) counts cross-object collisions whose
penetration reaches at least 2 mm (0.002 m), exempting shallow tabletop support,
finger grasps on manipulation targets, contacts among manipulation targets,
declared fixture-handle operation, and upward support on the correct destination
surface. AddedObstacleCollisionMonitor retains the legacy obstacle-only v1
metric. Suite aggregation sums added-obstacle and scene collision counts across
all episodes per task and suite, decoupled from task success rate.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math
from numbers import Integral, Real
import statistics

OBSTACLE_NAME = 'collision_obstacle_1'
METRIC_VERSION = 'added-obstacle-contact-v1'
DEFAULT_COLLISION_PENETRATION_THRESHOLD_M = 0.002
SUPPORT_COS = math.cos(math.radians(35.0))


class AddedObstacleCollisionMonitor:
    """Context manager hooking every actual ``env.sim.step`` physics step.

    Attach after the benchmark's prescribed reset settling. Initial and optional
    endpoint samples are counted separately from physics samples. An onset is a
    forbidden *owner pair* absent in the previous inspection, then present; a
    changing contact manifold does not create additional onsets. These are
    observed contact onsets, not impact-force estimates.

    Example::

        with AddedObstacleCollisionMonitor(env) as monitor:
            obs, reward, done, info = env.step(action)
            monitor.sample_endpoint()  # optional endpoint refresh, warmstart kept
            result = monitor.result(raw_goal_success=bool(env.check_success()))

    Closing the context restores the exact previous sim.step callable. It does
    not reset the cumulative record; construct a new monitor for each episode.
    """

    def __init__(self, env, obstacle_name=OBSTACLE_NAME):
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
        self._active_pairs = set()
        self._pairs = {}
        self.events = []
        self.max_penetration_m = 0.0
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

    def attach(self):
        if self._attached or self._ever_attached:
            raise RuntimeError('Use a fresh collision monitor for each episode')
        self._previous_step = self.sim.step
        self.sim.step = self._hook
        self._attached = self._ever_attached = True
        try:
            self._inspect('initial')
        except BaseException:
            self.detach()
            raise
        return self

    def detach(self):
        if self._attached:
            # Restoring the original callable also works when an exception leaves
            # env.step midway through a control action.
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
        """Optional extra sample; never contributes to physics contact counts.

        MuJoCo forward updates the solver warmstart. Restore it even on errors so
        this diagnostic refresh does not seed the next solve differently.
        """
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

    def _inspect(self, phase):
        self.inspections[phase] += 1
        active = set()
        first_for_pair = {}
        for index in range(int(self.sim.data.ncon)):
            contact = self.sim.data.contact[index]
            distance, margin = float(contact.dist), float(contact.includemargin)
            if not math.isfinite(distance) or not math.isfinite(margin):
                raise ValueError('Non-finite contact distance/margin')
            if distance > margin:
                continue
            first = self.geometry.get(int(contact.geom1))
            second = self.geometry.get(int(contact.geom2))
            if first is None or second is None:
                raise ValueError('Active contact has unmapped collision geometry')
            if first['owner'] != self.obstacle_name and second['owner'] != self.obstacle_name:
                continue
            if first['owner'] == second['owner']:
                continue
            obstacle_is_second = second['owner'] == self.obstacle_name
            other = first if obstacle_is_second else second
            # MuJoCo's normal points from geom1 towards geom2.
            upward = float(contact.frame[2]) * (1.0 if obstacle_is_second else -1.0)
            if other['table'] and upward >= SUPPORT_COS:
                self.table_support_samples[phase] += 1
                continue
            pair = tuple(sorted((self.obstacle_name, other['owner'])))
            active.add(pair)
            penetration = max(0.0, -distance)
            record = self._pairs.setdefault(pair, {
                'owners': list(pair), 'physics_contact_samples': 0,
                'initial_contact_samples': 0, 'endpoint_contact_samples': 0,
                'distinct_onset_events': 0, 'max_penetration_m': 0.0,
                'geom_pairs': set(),
            })
            record[f'{phase}_contact_samples'] += 1
            record['geom_pairs'].add(tuple(sorted((first['name'], second['name']))))
            record['max_penetration_m'] = max(record['max_penetration_m'], penetration)
            self.samples[phase] += 1
            self.max_penetration_m = max(self.max_penetration_m, penetration)
            first_for_pair.setdefault(pair, {
                'owners': list(pair), 'phase': phase, 'physics_step': self.physics_steps,
                'geom1': first['name'], 'geom2': second['name'],
                'distance_m': distance, 'includemargin_m': margin,
            })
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
        return {
            'metric_version': METRIC_VERSION,
            'metric_scope': 'added_obstacle_only',
            'obstacle_name': self.obstacle_name,
            'added_obstacle_collision_free': not bool(self.events),
            'physics_steps': self.physics_steps,
            'inspections_by_phase': dict(self.inspections),
            'physics_contact_samples': self.samples['physics'],
            'initial_contact_samples': self.samples['initial'],
            'endpoint_contact_samples': self.samples['endpoint'],
            'allowed_table_support_samples_by_phase': dict(self.table_support_samples),
            'distinct_onset_events': len(self.events),
            'colliding_pairs': pairs,
            'onset_events': deepcopy(self.events),
            'max_penetration_m': self.max_penetration_m,
        }

    def result(self, *, raw_goal_success):
        if type(raw_goal_success) is not bool:
            raise TypeError('raw_goal_success must be a bool from LIBERO check_success()')
        return {'raw_goal_success': raw_goal_success, **self.snapshot()}


SCENE_METRIC_VERSION = 'scene-contact-v2'


class SceneCollisionMonitor(AddedObstacleCollisionMonitor):
    """Monitor inter-object scene collisions (>= 2 mm penetration) with task-contact exceptions.

    Cross-owner contacts count as collisions only when simulated penetration
    reaches ``collision_penetration_threshold_m`` (default 2 mm / 0.002 m) and
    the contact is not exempted as:
      - shallow tabletop support (``tabletop_support``),
      - original gripper fingers grasping/releasing a manipulation target
        (``target_finger_grasp``),
      - manipulation targets touching/stacking on each other
        (``target_object_contact``),
      - declared fixture-handle / stove-knob finger operation
        (``fixture_finger_interaction``), or
      - upward support on the correct destination floor surface within its goal
        footprint (``goal_destination_support``).

    Original objects remain tracked after release. Same-owner contacts, including
    robot self-contact and internal fixture mechanics, are outside this metric.
    Collision counts are reported independently of native task success.
    """

    _DESTINATION_FLOORS = {
        'basket_1': ('basket_1_g1',),
        'desk_caddy_1': ('desk_caddy_1_g1',),
        'white_cabinet_1': ('white_cabinet_1_g38',),
        'microwave_1': ('microwave_1_g7',),
        'flat_stove_1': ('flat_stove_1_collision_burner',),
        'plate_1': tuple(f'plate_1_g{i}' for i in range(1, 11)),
        'plate_2': tuple(f'plate_2_g{i}' for i in range(1, 11)),
    }
    _FIXTURE_HANDLES = {
        'white_cabinet_1_bottom_region': tuple(f'white_cabinet_1_g{i}' for i in (40, 41, 42)),
        'microwave_1': tuple(f'microwave_1_g{i}' for i in (14, 15, 16)),
        'flat_stove_1': tuple(f'flat_stove_1_g{i}' for i in range(5, 23)),
    }

    def __init__(
        self,
        env,
        *,
        collision_penetration_threshold_m=DEFAULT_COLLISION_PENETRATION_THRESHOLD_M,
        intended_contact_tolerance_m=DEFAULT_COLLISION_PENETRATION_THRESHOLD_M,
    ):
        if not math.isfinite(collision_penetration_threshold_m) or collision_penetration_threshold_m < 0:
            raise ValueError('Expected a finite nonnegative collision penetration threshold')
        if not math.isfinite(intended_contact_tolerance_m) or intended_contact_tolerance_m < 0:
            raise ValueError('Expected a finite nonnegative intended-contact penetration tolerance')
        self.collision_penetration_threshold_m = float(collision_penetration_threshold_m)
        self.intended_contact_tolerance_m = float(intended_contact_tolerance_m)
        super().__init__(env)
        self._allowed = {}
        self._subthreshold_contact_samples = dict.fromkeys(self.inspections, 0)
        self._ignored_same_owner = dict.fromkeys(self.inspections, 0)
        self._movables = set(self.core.objects_dict)
        self._fixtures = set(self.core.fixtures_dict)
        self._finger_geoms = set()
        for robot in self.core.robots:
            for key in ('left_finger', 'right_finger', 'left_fingerpad', 'right_fingerpad'):
                for name in robot.gripper.important_geoms.get(key, []):
                    self._finger_geoms.add(self._geom_id(name))
        if not self._finger_geoms:
            raise ValueError('Cannot identify the original finger collision geometries')
        self._table_geoms = self._find_tabletop()
        self._grasp_targets = set()
        self._handle_geoms = set()
        self._support_rules = {}
        self._prepare_goal_contacts()

    def _geom_id(self, name):
        gid = int(self.sim.model.geom_name2id(name))
        if gid not in self.geometry:
            raise ValueError(f'Expected active collision geometry: {name}')
        return gid

    def _find_tabletop(self):
        import numpy as np
        model, data = self.sim.model, self.sim.data
        candidates = []
        for gid, geometry in self.geometry.items():
            if not geometry['table'] or int(model.geom_type[gid]) != 6:
                continue
            extent = np.abs(data.geom_xmat[gid].reshape(3, 3)) @ model.geom_size[gid]
            if min(extent[:2]) > 0.25 and extent[2] < 0.1:
                candidates.append((float(data.geom_xpos[gid, 2] + extent[2]), gid))
        if not candidates:
            raise ValueError('Cannot identify the main tabletop collision box')
        return {max(candidates)[1]}

    def _prepare_goal_contacts(self):
        model = self.sim.model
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
                    site = int(model.site_name2id(destination))
                    if parent is None:
                        # Fixed tabletop destination (t06 pudding): ordinary
                        # table support is allowed; goal success is separate.
                        if predicate != 'on':
                            raise ValueError(f'Unsupported parentless destination: {destination}')
                        continue
                if parent not in self._DESTINATION_FLOORS:
                    raise ValueError(f'No explicit support geometry for {destination}')
                floors = {self._geom_id(n) for n in self._DESTINATION_FLOORS[parent]}
                if any(self.geometry[g]['owner'] != parent for g in floors):
                    raise ValueError(f'Destination geometry owner mismatch: {destination}')
                if any(int(model.geom_type[g]) != 6 for g in floors):
                    raise ValueError(f'Expected original box support geometry: {destination}')
                self._support_rules.setdefault((target, parent), []).append(
                    dict(destination=destination, geoms=floors, site=site))
            elif predicate in ('open', 'close', 'turnon', 'turnoff'):
                destination = atom[1]
                if destination not in self._FIXTURE_HANDLES:
                    raise ValueError(f'No explicit fixture interaction geometry for {destination}')
                self._handle_geoms.update(self._geom_id(n) for n in self._FIXTURE_HANDLES[destination])
            else:
                raise ValueError(f'Unsupported task goal predicate: {predicate}')

    def _on_top_face(self, contact, support_gid, supported_gid):
        """Use the actual box's current top face, not table-body ancestry."""
        import numpy as np
        model, data = self.sim.model, self.sim.data
        normal_z = float(contact.frame[2]) * (1 if int(contact.geom2) == supported_gid else -1)
        if normal_z < SUPPORT_COS:
            return False
        rotation = data.geom_xmat[support_gid].reshape(3, 3)
        vertical = int(np.argmax(np.abs(rotation[2])))
        sign = 1 if rotation[2, vertical] >= 0 else -1
        if abs(float(rotation[2, vertical])) < SUPPORT_COS:
            return False
        local = rotation.T @ (np.asarray(contact.pos) - data.geom_xpos[support_gid])
        size = model.geom_size[support_gid]
        # A contact point can lie between the two surfaces, at up to the
        # penetration tolerance plus the simulator's positive contact margin.
        tolerance = self.intended_contact_tolerance_m + max(0., float(contact.includemargin))
        if abs(float(local[vertical] - sign * size[vertical])) > tolerance + 1e-9:
            return False
        return all(abs(float(local[i])) <= float(size[i]) + tolerance + 1e-9
                   for i in range(3) if i != vertical)

    def _inside_goal_footprint(self, contact, site):
        if site is None:
            return True  # Explicit plate floor geometry supplies its footprint.
        import numpy as np
        model, data = self.sim.model, self.sim.data
        rotation = data.site_xmat[site].reshape(3, 3)
        vertical = int(np.argmax(np.abs(rotation[2])))
        if abs(float(rotation[2, vertical])) < SUPPORT_COS:
            return False
        local = rotation.T @ (np.asarray(contact.pos) - data.site_xpos[site])
        return all(abs(float(local[i])) <= float(model.site_size[site, i]) + 1e-9
                   for i in range(3) if i != vertical)

    def _allowed_reason(self, contact, first_gid, second_gid):
        first, second = self.geometry[first_gid], self.geometry[second_gid]
        within_support_tolerance = float(contact.dist) >= -self.intended_contact_tolerance_m
        # A support exception applies to movable objects, never to robot links.
        if within_support_tolerance:
            for support_gid, supported_gid, supported in (
                (first_gid, second_gid, second), (second_gid, first_gid, first)
            ):
                if support_gid in self._table_geoms and supported['owner'] in self._movables:
                    if self._on_top_face(contact, support_gid, supported_gid):
                        return 'tabletop_support'
        # The added obstacle gets no grasp, target-target, handle, or destination exception.
        if self.obstacle_name in (first['owner'], second['owner']):
            return None
        # Soft fingerpad grasp/release compression on manipulation targets and
        # contacts among manipulation targets (e.g. two items stacked in a basket)
        # do not count as collisions.
        for finger_gid, other in ((first_gid, second), (second_gid, first)):
            if finger_gid in self._finger_geoms and other['owner'] in self._grasp_targets:
                return 'target_finger_grasp'
        if first['owner'] in self._grasp_targets and second['owner'] in self._grasp_targets:
            return 'target_object_contact'
        if not within_support_tolerance:
            return None
        for finger_gid, other_gid in ((first_gid, second_gid), (second_gid, first_gid)):
            if finger_gid in self._finger_geoms and other_gid in self._handle_geoms:
                return 'fixture_finger_interaction'
        for target_gid, support_gid, target, support in (
            (first_gid, second_gid, first, second), (second_gid, first_gid, second, first)
        ):
            for rule in self._support_rules.get((target['owner'], support['owner']), []):
                if (support_gid in rule['geoms']
                        and self._on_top_face(contact, support_gid, target_gid)
                        and self._inside_goal_footprint(contact, rule['site'])):
                    return 'goal_destination_support'
        return None

    def _collision_kind(self, first, second):
        def kind(geometry):
            owner = geometry['owner']
            if owner == 'robot': return 'robot'
            if owner in self._movables: return 'object'
            if owner in self._fixtures: return 'fixture'
            return 'world'
        return '_'.join(sorted((kind(first), kind(second))))

    def _inspect(self, phase):
        self.inspections[phase] += 1
        active, first_for_pair = set(), {}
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
            reason = self._allowed_reason(contact, first_gid, second_gid)
            if reason is not None:
                self._allowed.setdefault(reason, dict.fromkeys(self.inspections, 0))[phase] += 1
                if reason == 'tabletop_support':
                    self.table_support_samples[phase] += 1
                continue
            penetration = max(0., -distance)
            if penetration < self.collision_penetration_threshold_m:
                self._subthreshold_contact_samples[phase] += 1
                continue
            pair = tuple(sorted((first['owner'], second['owner'])))
            active.add(pair)
            record = self._pairs.setdefault(pair, dict(
                owners=list(pair), collision_kind=self._collision_kind(first, second),
                physics_contact_samples=0, initial_contact_samples=0,
                endpoint_contact_samples=0, distinct_onset_events=0,
                max_penetration_m=0., geom_pairs=set()))
            record[f'{phase}_contact_samples'] += 1
            record['geom_pairs'].add(tuple(sorted((first['name'], second['name']))))
            record['max_penetration_m'] = max(record['max_penetration_m'], penetration)
            self.samples[phase] += 1
            self.max_penetration_m = max(self.max_penetration_m, penetration)
            first_for_pair.setdefault(pair, dict(
                owners=list(pair), collision_kind=record['collision_kind'],
                phase=phase, physics_step=self.physics_steps,
                geom1=first['name'], geom2=second['name'],
                distance_m=distance, includemargin_m=margin,
                contact_position_m=list(map(float, contact.pos))))
        for pair in sorted(active - self._active_pairs):
            self._pairs[pair]['distinct_onset_events'] += 1
            self.events.append(first_for_pair[pair])
        self._active_pairs = active

    def snapshot(self):
        result = super().snapshot()
        obstacle_pairs = [r for r in result['colliding_pairs'] if self.obstacle_name in r['owners']]
        scene_count = len(self.events)
        obstacle_count = sum(r['distinct_onset_events'] for r in obstacle_pairs)
        result.update(
            metric_version=SCENE_METRIC_VERSION,
            metric_scope='scene_inter_object',
            scene_collision_count=scene_count,
            added_obstacle_collision_count=obstacle_count,
            scene_collision_free=(scene_count == 0),
            added_obstacle_collision_free=(obstacle_count == 0),
            added_obstacle_distinct_onset_events=obstacle_count,
            allowed_contacts_by_reason=deepcopy(self._allowed),
            subthreshold_contact_samples_by_phase=dict(self._subthreshold_contact_samples),
            ignored_same_owner_contact_samples_by_phase=dict(self._ignored_same_owner),
            collision_penetration_threshold_m=self.collision_penetration_threshold_m,
            intended_contact_tolerance_m=self.intended_contact_tolerance_m,
            scope_exclusions=['same-owner contacts, including robot self-contact and internal fixture mechanics'],
        )
        return result


SCENE_V3_METRIC_VERSION = 'scene-contact-v3'
V3_MIN_SUBSTEPS = 5               # a counted spell lasts more than this many physics substeps
V3_GAP_SUBSTEPS = 25              # contact gaps up to one 20 Hz control step (2 ms substeps) belong to one spell
V3_POST_SUBSTEPS = 250            # movement is measured until 0.5 s after the spell
V3_DEPTH_M = 0.002
V3_FORCE_N = 1.0
V3_MOVE_M = 0.010
V3_TURN_DEG = 10.0
V3_DESTINATION_DEPTH_M = 0.005
V3_REST_SPEED_M_S = 0.05
V3_REST_TURN_DEG_S = 30.0


def _turn_deg(R0, R):
    import numpy as np
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R0.T @ R)) - 1.0) / 2.0))))


class SceneCollisionMonitorV3(SceneCollisionMonitor):
    """scene-contact-v3: contact spells judged by depth, force or the movement they cause.

    MuJoCo contacts in these scenes are rarely deeper than 1 mm even when the arm shoves a cabinet at 100+ N, so
    scene-contact-v2's 2 mm penetration test misses most real collisions. v3 groups the contacts of each owner
    pair into spells (substeps in contact; gaps up to one control step are bridged) and counts a non-exempt
    spell once if any of these holds:

    * it reaches >= 2 mm penetration;
    * it lasts more than 5 substeps and reaches >= 1 N contact normal force;
    * it lasts more than 5 substeps and moves a hit body > 10 mm or > 10 degrees (from the start of the spell
      to 0.5 s after it; robot links, held objects and bodies already moving when they joined the spell are
      not hit bodies).

    Exempt contacts (v2's exemptions, changed where noted): movable objects on the tabletop (<= 2 mm), goal
    targets touching each other, fingers on the goal's handle/knob (<= 2 mm), a target resting on its
    destination's support surface up to 5 mm deep also outside the goal region's footprint (v2: 2 mm, inside),
    finger contact with a target only if both fingers hold that target at some point of the same spell (v2: any
    finger contact with any target), fingertips on the tabletop (new), same-owner contacts. A robot-fixture spell
    that touched only the fixture's jointed parts (a door or drawer pushed instead of operated by its handle) is
    counted and also flagged door_drawer. The v2 result is kept under ``scene_contact_v2``.
    """

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        model = self.sim.model
        self._v3_root = {n: int(model.body_name2id(o.root_body)) for n, o in self.core.objects_dict.items()}
        self._v3_root_owner = {b: n for n, b in self._v3_root.items()}
        geoms = self.core.robots[0].gripper.important_geoms
        gid = lambda n: int(model.geom_name2id(n))
        self._v3_left = {gid(n) for n in geoms.get('left_finger', []) + geoms.get('left_fingerpad', [])}
        self._v3_right = {gid(n) for n in geoms.get('right_finger', []) + geoms.get('right_fingerpad', [])}
        self._v3_open, self._v3_pending, self.v3_events = {}, [], []

    def _v3_pose(self, body):
        import numpy as np
        data = self.sim.data
        return np.array(data.body_xpos[body], dtype=float), np.array(data.body_xmat[body], dtype=float).reshape(3, 3)

    def _v3_at_rest(self, body):
        import mujoco
        import numpy as np
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.sim.model._model, self.sim.data._data, mujoco.mjtObj.mjOBJ_BODY, body, v, 0)
        return (float(np.linalg.norm(v[3:])) < V3_REST_SPEED_M_S
                and math.degrees(float(np.linalg.norm(v[:3]))) < V3_REST_TURN_DEG_S)

    def _v3_resting_on_destination(self, contact, first_gid, second_gid):
        saved, footprint = self.intended_contact_tolerance_m, self._inside_goal_footprint
        try:
            self.intended_contact_tolerance_m = V3_DESTINATION_DEPTH_M
            self._inside_goal_footprint = lambda *args, **kwargs: True
            return self._allowed_reason(contact, first_gid, second_gid) == 'goal_destination_support'
        finally:
            self.intended_contact_tolerance_m = saved
            del self._inside_goal_footprint
            assert self._inside_goal_footprint.__func__ is footprint.__func__

    def _inspect(self, phase):
        super()._inspect(phase)
        if phase == 'physics':
            self._v3_step()

    def _v3_step(self):
        import mujoco
        import numpy as np
        model, data, now = self.sim.model, self.sim.data, self.physics_steps
        force = np.zeros(6)
        fingers = self._v3_left | self._v3_right
        touch, seen = {}, {}
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            if float(contact.dist) > float(contact.includemargin):
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            first, second = self.geometry.get(g1), self.geometry.get(g2)
            if first is None or second is None or first['owner'] == second['owner']:
                continue
            for finger, other in ((g1, second), (g2, first)):
                if finger in fingers and other['owner'] in self._v3_root:
                    side = touch.setdefault(other['owner'], [False, False])
                    side[0 if finger in self._v3_left else 1] = True
            reason = self._allowed_reason(contact, g1, g2)
            depth = max(0.0, -float(contact.dist))
            if reason == 'target_finger_grasp':
                kind = ('finger', first['owner'] if first['owner'] != 'robot' else second['owner'])
            elif reason is not None:
                continue
            elif (g1 in fingers and second['table']) or (g2 in fingers and first['table']):
                continue
            elif depth <= V3_DESTINATION_DEPTH_M and self._v3_resting_on_destination(contact, g1, g2):
                continue
            else:
                kind = ('contact', None)
            pair = tuple(sorted((first['owner'], second['owner'])))
            mujoco.mj_contactForce(model._model, data._data, index, force)
            entry = seen.setdefault((pair, kind[0]), {'target': kind[1], 'depth': 0.0, 'force': 0.0,
                                                       'bodies': set(), 'fixture_bodies': set()})
            entry['depth'] = max(entry['depth'], depth)
            entry['force'] = max(entry['force'], abs(float(force[0])))
            for g, info in ((g1, first), (g2, second)):
                if info['owner'] == 'robot':
                    continue
                entry['bodies'].add(self._v3_root.get(info['owner'], int(model.geom_bodyid[g])))
                if info['owner'] in self._fixtures:
                    entry['fixture_bodies'].add(int(model.geom_bodyid[g]))
        held = {owner for owner, (left, right) in touch.items() if left and right}
        for key, entry in seen.items():
            spell = self._v3_open.get(key)
            if spell is None:
                spell = self._v3_open[key] = {'pair': key[0], 'kind': key[1], 'target': entry['target'],
                                              'start': now, 'last': now, 'n': 0, 'depth': 0.0, 'force': 0.0,
                                              'bodies': {}, 'held_target': False, 'held': set(),
                                              'fixture_bodies': set()}
            spell['n'] += 1
            spell['last'] = now
            spell['depth'] = max(spell['depth'], entry['depth'])
            spell['force'] = max(spell['force'], entry['force'])
            spell['fixture_bodies'] |= entry['fixture_bodies']
            spell['held'] |= {owner for owner in key[0] if owner in held}
            if entry['target'] is not None and entry['target'] in held:
                spell['held_target'] = True
            for body in entry['bodies']:
                if body and body not in spell['bodies']:
                    p0, R0 = self._v3_pose(body)
                    spell['bodies'][body] = {'p0': p0, 'R0': R0, 'rest': self._v3_at_rest(body), 'move': 0.0, 'turn': 0.0}
        for key, spell in list(self._v3_open.items()):
            self._v3_track(spell)
            if key not in seen and now - spell['last'] > V3_GAP_SUBSTEPS:
                self._v3_pending.append(self._v3_open.pop(key))
        keep = []
        for spell in self._v3_pending:
            self._v3_track(spell)
            if now - spell['last'] >= V3_POST_SUBSTEPS:
                event = self._v3_verdict(spell)
                if event:
                    self.v3_events.append(event)
            else:
                keep.append(spell)
        self._v3_pending = keep

    def _v3_track(self, spell):
        import numpy as np
        for body, t in spell['bodies'].items():
            p, R = self._v3_pose(body)
            t['move'] = max(t['move'], float(np.linalg.norm(p - t['p0'])))
            t['turn'] = max(t['turn'], _turn_deg(t['R0'], R))

    def _v3_verdict(self, spell):
        if spell['kind'] == 'finger' and spell['held_target']:
            return None
        hits = {b: t for b, t in spell['bodies'].items()
                if t['rest'] and self._v3_root_owner.get(b) not in spell['held']}
        moved = {b: t for b, t in hits.items() if t['move'] > V3_MOVE_M or t['turn'] > V3_TURN_DEG}
        long_enough = spell['n'] > V3_MIN_SUBSTEPS
        why = [w for w, ok in (('depth', spell['depth'] >= V3_DEPTH_M),
                               ('force', long_enough and spell['force'] >= V3_FORCE_N),
                               ('moved', long_enough and bool(moved))) if ok]
        if not why:
            return None
        owners = list(spell['pair'])
        model = self.sim.model
        door = ('robot' in owners and any(o in self._fixtures for o in owners) and bool(spell['fixture_bodies'])
                and all(int(model.body_jntnum[b]) > 0 for b in spell['fixture_bodies']))
        label = lambda b: self._v3_root_owner.get(b) or model.body_id2name(b) or f'body_{b}'
        return {'owners': owners, 'kind': 'finger_on_target' if spell['kind'] == 'finger' else 'contact',
                'why': why, 'door_drawer': door, 'start_physics_step': spell['start'],
                'end_physics_step': spell['last'], 'substeps': spell['n'],
                'max_depth_m': spell['depth'], 'max_force_n': spell['force'],
                'moved': {label(b): {'move_m': t['move'], 'turn_deg': t['turn']} for b, t in moved.items()}}

    def snapshot(self):
        result = super().snapshot()
        v2_keys = ('metric_version', 'scene_collision_count', 'added_obstacle_collision_count',
                   'scene_collision_free', 'added_obstacle_collision_free', 'added_obstacle_distinct_onset_events',
                   'distinct_onset_events', 'colliding_pairs', 'onset_events', 'collision_penetration_threshold_m')
        v2 = {k: result.pop(k) for k in v2_keys if k in result}
        events = list(self.v3_events)
        for spell in list(self._v3_open.values()) + self._v3_pending:   # episode ended inside a spell or its window
            event = self._v3_verdict(spell)
            if event:
                events.append({**event, 'provisional': True})
        scene = len(events)
        obstacle = sum(1 for e in events if self.obstacle_name in e['owners'])
        result.update(
            metric_version=SCENE_V3_METRIC_VERSION, metric_scope='scene_inter_object',
            scene_collision_count=scene, added_obstacle_collision_count=obstacle,
            scene_collision_free=scene == 0, added_obstacle_collision_free=obstacle == 0,
            door_drawer_push_count=sum(1 for e in events if e['door_drawer']), collision_events=events,
            collision_rule={'min_substeps_exceeded': V3_MIN_SUBSTEPS, 'gap_substeps': V3_GAP_SUBSTEPS,
                            'post_window_substeps': V3_POST_SUBSTEPS, 'depth_m': V3_DEPTH_M, 'force_n': V3_FORCE_N,
                            'move_m': V3_MOVE_M, 'turn_deg': V3_TURN_DEG,
                            'destination_support_depth_m': V3_DESTINATION_DEPTH_M},
            scene_contact_v2=v2,
        )
        return result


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


def _aggregate_group(rows):
    if not rows:
        raise ValueError('Cannot summarize an empty episode list')
    success_count = 0
    obstacle_collisions = 0
    scene_collisions = 0
    succ_calls = []
    succ_time_s = []
    for row in rows:
        goal = row.get('raw_goal_success')
        if type(goal) is not bool:
            raise TypeError('Each episode record must contain a bool raw_goal_success')
        obstacle_collisions += _nonneg_int(
            row, 'added_obstacle_collision_count', 'added_obstacle_distinct_onset_events'
        )
        scene_collisions += _nonneg_int(
            row, 'scene_collision_count', 'distinct_onset_events'
        )
        if goal:
            success_count += 1
            calls = row.get('model_calls', row.get('calls'))
            if calls is not None:
                if isinstance(calls, bool) or not isinstance(calls, Real) or not math.isfinite(float(calls)) or float(calls) < 0:
                    raise ValueError('model_calls must be a finite nonnegative number')
                succ_calls.append(float(calls))
            ctrl_s = row.get('control_time_s', row.get('control_s'))
            if ctrl_s is not None:
                if isinstance(ctrl_s, bool) or not isinstance(ctrl_s, Real) or not math.isfinite(float(ctrl_s)) or float(ctrl_s) < 0:
                    raise ValueError('control_time_s must be a finite nonnegative number')
                succ_time_s.append(float(ctrl_s))
    summary = {
        'episode_count': len(rows),
        'success_count': success_count,
        'success_rate': success_count / len(rows),
        'added_obstacle_collision_count': obstacle_collisions,
        'scene_collision_count': scene_collisions,
    }
    if all('door_drawer_push_count' in row for row in rows):
        summary['door_drawer_push_count'] = sum(_nonneg_int(row, 'door_drawer_push_count', 'door_drawer_push_count')
                                                for row in rows)
    if all(type(row.get('success_upright')) is bool for row in rows):
        clean = lambda row, doors_ok: (_nonneg_int(row, 'scene_collision_count', 'distinct_onset_events')
                                       - (row.get('door_drawer_push_count') or 0 if doors_ok else 0)) == 0
        upright = [row for row in rows if row['success_upright']]
        summary['success_upright_count'] = len(upright)
        summary['success_upright_rate'] = len(upright) / len(rows)
        summary['collision_free_upright_success_count'] = sum(1 for row in upright if clean(row, False))
        if 'door_drawer_push_count' in summary:
            summary['collision_free_upright_success_count_doors_allowed'] = sum(
                1 for row in upright if clean(row, True))
    if succ_calls:
        summary['successful_model_calls'] = _optional_stats(succ_calls)
    if succ_time_s:
        summary['successful_control_time_s'] = _optional_stats(succ_time_s)
    return summary


def summarize_suite(records, metric_version=None):
    """Aggregate task success and decoupled total collision counts over a suite.

    metric_version defaults to the records' common ``metric_version`` (else scene-contact-v2). With
    ``success_upright`` on every record (upright-v1), the summary adds the upright success count and the count
    of upright successes with zero scene collisions (also with door/drawer pushes allowed when records carry
    ``door_drawer_push_count``).

    Collision counts (``added_obstacle_collision_count`` and
    ``scene_collision_count``) are summed across *all* evaluated episodes in each
    task and across the suite, independent of ``raw_goal_success``. Efficiency
    metrics (``model_calls`` and ``control_time_s``), when supplied on episode
    records, are summarized over successful episodes only.
    """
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
    versions = {row.get('metric_version') for row in rows}
    if metric_version is None:
        metric_version = versions.pop() if len(versions) == 1 and None not in versions else SCENE_METRIC_VERSION
    result = {
        'metric_version': metric_version,
        'collision_independent_of_success': True,
        'suite': _aggregate_group(rows),
    }
    if by_task:
        result['per_task'] = {
            task: _aggregate_group(task_rows) for task, task_rows in sorted(by_task.items())
        }
    return result
