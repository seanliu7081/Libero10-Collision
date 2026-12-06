# Evaluate a policy

The benchmark contains 100 frozen evaluation episodes, grouped into ten tasks.
Load each episode with `load_episode` and create a new `SceneCollisionMonitor`
after the loader returns the policy-ready observation. Keep the monitor active
for every action, including release and post-placement settling. Report the
control-step budget, observation resolution, model version, action conversion,
and stopping rule with scores. The toolkit does not impose a universal rollout
horizon or provide a trained policy; choose a fixed budget for comparisons.

The robot uses a 7D robosuite `OSC_POSE` action at 20 Hz: three translation
controls, three rotation controls, and one gripper control. Use the environment's
`action_spec` limits. Controls are normalized controller inputs, not absolute
world positions. Negative gripper control opens; positive closes.

Provide the policy only the original language instruction, RGB images and robot
proprioception. Whitelist observation keys rather than forwarding the raw
observation dictionary: it also contains privileged object states. Likewise,
recipes, saved states, object poses and collision diagnostics are evaluator-only.
The native `agentview_image` and `robot0_eye_in_hand_image` arrays are returned
unchanged; choose and report your model's image orientation/preprocessing. The
CLI's review PNGs are vertically flipped for display.

A minimal integration looks like this (`policy` is supplied by your model):

```python
import time
import numpy as np
from libero10_collision import load_episode, SceneCollisionMonitor, summarize_suite

policy_keys = (
    "agentview_image", "robot0_eye_in_hand_image",
    "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos",
)

def evaluate_episode(policy, task, episode_id, horizon):
    with load_episode(task, episode_id) as (env, obs, manifest):
        with SceneCollisionMonitor(env) as collisions:
            t0 = time.perf_counter()
            goal_reached = False
            model_queries = 0
            for step in range(horizon):
                inputs = {key: obs[key].copy() for key in policy_keys}
                action = np.asarray(policy(inputs, manifest["language"]), dtype=float)
                model_queries += 1
                low, high = env.action_spec
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise ValueError("Policy must return a finite 7D action")
                if np.any(action < low) or np.any(action > high):
                    raise ValueError("Action exceeds controller limits")
                obs, reward, done, info = env.step(action)
                collisions.sample_endpoint()
                if bool(env.check_success()):
                    goal_reached = True
                    break
            elapsed_s = time.perf_counter() - t0
            result = collisions.result(
                raw_goal_success=goal_reached,
                execution_time_s=elapsed_s,
                model_queries=model_queries,
            )
        result.update(task=task, episode_id=episode_id, control_steps=step + 1)
        return result
```

Use a positive `horizon` and reset the policy's internal state between episodes
(for receding-horizon or batched agents, increment `model_queries` once per
agent/model invocation rather than per 20 Hz control step). Evaluate all ten
episodes for every task and pass the 100 episode records to
`summarize_suite(records)`.

`Libero10-Collision` defines **one canonical evaluation protocol** across three
metrics:

1. **Success w/o collision (`success_wo_collision_rate`):** fraction of episodes
   that satisfy the calibrated LIBERO task goal predicates *and* incur zero
   forbidden `scene-contact-v3` scene collisions (`scene_collision_free`). Any
   episode with a forbidden collision counts as a failure.
2. **Execution time (`execution_time_s`):** episode execution time in seconds,
   aggregated **strictly over `Success w/o collision` episodes**.
3. **Model queries (`model_queries`):** number of model queries per episode,
   aggregated **strictly over `Success w/o collision` episodes**.

Failed episodes and colliding episodes are excluded from `execution_time_s` and
`model_queries`. A neutral smoke test is an installation check, not a policy
baseline or task demonstration.

The loader verifies each input hash, restores `initial_state.npy`, and executes
exactly ten neutral open-gripper settling controls. Do not call `env.reset()` or
add another initialization settling sequence after loading. BDDL bootstrap
regions construct the model; the saved state fixes the layout.

## Collision metric and validation scope

Use **`SceneCollisionMonitor`** and **`summarize_suite`** for the canonical
`scene-contact-v3` benchmark metric:

| Result | Meaning |
|---|---|
| `success_wo_collision` | Canonical episode success: calibrated LIBERO task predicates are satisfied *and* `scene_collision_free` is `True` |
| `execution_time_s` | Episode execution time (`s`); aggregated by `summarize_suite` strictly over `success_wo_collision` episodes |
| `model_queries` | Model invocations in the episode; aggregated by `summarize_suite` strictly over `success_wo_collision` episodes |
| `scene_collision_free` / `added_obstacle_collision_free` | Low-level monitor flags indicating zero forbidden scene / added-obstacle collisions |
| `max_forbidden_force_n` | Peak contact normal force (`N`) across forbidden cross-object contacts (diagnostic) |
| `obstacle_max_displacement_m` / `obstacle_max_rotation_deg` | Peak horizontal shift (`m`) and rotation (`deg`) of `collision_obstacle_1` (diagnostic) |
| `scene_collision_count` / `added_obstacle_collision_count` | Distinct forbidden collision onset events (diagnostic) |
| `allowed_contacts_by_reason` | Counts of normal exempted task contacts, separated from collisions (diagnostic) |

Suite-level evaluation (`summarize_suite`) enforces the single canonical
benchmark protocol (`conditioning="success_wo_collision"`), reporting only
`success_wo_collision_count`, `success_wo_collision_rate`, `execution_time_s`,
and `model_queries` (both efficiency distributions computed strictly over
`success_wo_collision` episodes) per task and across all 100 episodes.

### Layer 1: Automatic kinematic-tree & goal-region task-contact whitelist

Normal task contacts are derived automatically from BDDL goal predicates and
compiled MuJoCo bodies, joints, and oriented goal `site` bounds, with zero
hardcoded asset geom lists and zero dependence on policy logs:

- **Table support (`tabletop_support`):** a movable object rests upward (`<= 35°`
  normal tilt) on the co-planar main tabletop boxes. Table sides/underside remain
  forbidden.
- **Fingertip tabletop contact (`fingertip_table_contact`):** original
  finger/fingerpad collision geoms touch the main tabletop's top face during
  low-profile tabletop grasping or placement. Palm/hand housing
  (`gripper0_hand_collision`) and arm links (`robot0_link*`) are not exempted.
- **Grasp (`target_finger_grasp`):** original finger/fingerpad collision geoms
  contact a goal-designated manipulation target. Finger contacts with
  distractors or `collision_obstacle_1` remain forbidden.
- **Co-destination target contact (`target_object_contact`):** manipulation
  targets sharing an assigned goal destination contact or stack against each
  other (e.g. two items placed in the same basket or on the same stove).
- **Assigned destination cavity / support (`goal_destination_cavity`):** a
  manipulation target contacts the Cavity/Support geometry automatically bounded
  by its own assigned goal `site` (2D face overlap `>= 25%` of site span on at
  least two local axes within `25 mm` gap on the same rigid branch—capturing
  interior floors, walls, ceilings, stove burners, and assigned plates while
  excluding exterior fixture panels/handles and wrong compartments). Shared-floor
  organizers additionally enforce the target compartment footprint.
- **Container / cavity insertion (`container_gripper_insertion`):** original
  gripper fingers brush the derived cavity geometry of any assigned `in(...)`
  destination (open baskets, caddies, drawers, and enclosed microwave cavities),
  plus hand housing on open-top cavities without an overhanging roof, provided a
  movable container shifts at most `20 mm` horizontally. Arm links remain
  forbidden.
- **Fixture manipulation (`fixture_manipulation`):** original gripper fingers or
  hand housing contact any collision geom on the jointed sub-body of a declared
  `open/close/turnon/turnoff` goal fixture (such as stove knobs, target drawer
  bodies and handles, or a hinged microwave door and its attached handle).
  Arm-link contacts and contacts with fixed frames or non-target drawers are not
  exempted.

### Layer 2: Two-tier physical consequence criteria

Any non-exempted cross-object contact counts as a collision when:

1. **Sustained contact normal force** across at least **`5` consecutive `500 Hz`
   physics substeps (`10 ms`, `min_physics_substeps=5`)** reaches:
   - **`1.0 N` (`force_threshold_n=1.0`, zero-tolerance red line)** for any
     contact involving `collision_obstacle_1`, any non-target distractor, any
     robot arm/mount link (`robot0_link*`, `mount0_*`), any non-goal fixture,
     any unassigned container or multi-compartment organizer slot, or two
     manipulation targets with distinct destinations; **or**
   - **`15.0 N` (`fixture_impact_threshold_n=15.0`, structural impact limit)**
     when neither geom is an arm link and one side is the gripper fingers/hand or
     a declared manipulation target while the other is an articulated goal
     fixture or main tabletop (or hand housing brushing a declared target).
   Subthreshold brushes are recorded in `subthreshold_contact_samples_by_phase`,
   and isolated `< 5`-substep solver spikes are recorded in
   `transient_substep_contact_samples`; **or**
2. **Unintended object displacement / rotation:** `collision_obstacle_1` or any
   non-target distractor shifts horizontally past **`2 mm`
   (`displacement_threshold_m=0.002`)** or rotates past **`2°`
   (`rotation_threshold_deg=2.0`)** relative to its settled start pose, **or**
3. **Container disturbance:** a movable destination container is shoved
   horizontally past **`20 mm` (`container_displacement_limit_m=0.020`)**.

Same-owner contacts are excluded, including robot self-contact and internal
mechanics within one fixture.

The frozen suites previously passed scene, scaling, reachability and individual
physical grasp/fixture checks: 160 grasp/lifts and 30 fixture actions. Physical
probes started at initialized pregrasp/precontact; initial approaches were
checked separately. **Full placement, sequential task completion and policy
success remain untested.** Goal predicates follow LIBERO with two plate-task
calibrations applied by `load_episode` / `make_env`: plate-placement goals
(`On <obj> <plate>`, e.g. `t04` and `t06`) use a 5 cm (`0.05 m`) horizontal
center-distance threshold (requiring physical plate contact and `z_plate <= z_obj`),
and `t06`'s `living_room_table_plate_right_region` spans `(0.02, 0.05, 0.26, 0.27)`.

LIBERO-derived task definitions and source state data retain the upstream
license notice in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
