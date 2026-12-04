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
import numpy as np
from libero10_collision import load_episode, SceneCollisionMonitor, summarize_suite

policy_keys = (
    "agentview_image", "robot0_eye_in_hand_image",
    "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos",
)

def evaluate_episode(policy, task, episode_id, horizon):
    with load_episode(task, episode_id) as (env, obs, manifest):
        with SceneCollisionMonitor(env) as collisions:
            for step in range(horizon):
                inputs = {key: obs[key].copy() for key in policy_keys}
                action = np.asarray(policy(inputs, manifest["language"]), dtype=float)
                low, high = env.action_spec
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise ValueError("Policy must return a finite 7D action")
                if np.any(action < low) or np.any(action > high):
                    raise ValueError("Action exceeds controller limits")
                obs, reward, done, info = env.step(action)
                collisions.sample_endpoint()
                if done:
                    break
            result = collisions.result(raw_goal_success=bool(env.check_success()))
        result.update(task=task, episode_id=episode_id, control_steps=step + 1)
        return result
```

Use a positive `horizon` and reset the policy's internal state between episodes.
Evaluate all ten episodes for every task and pass the 100 episode records to
`summarize_suite(records)`. Report per-task and suite-total LIBERO success rate,
**collision-free success rate**, **episode-level added-obstacle and scene
collision rates**, **physical collision severity** (`max_forbidden_force_n` and
`obstacle_max_displacement_m`), and successful-episode efficiency
(`model_calls` and `control_time_s` when applicable). A neutral smoke test is an
installation check, not a policy baseline or task demonstration.

The loader verifies each input hash, restores `initial_state.npy`, and executes
exactly ten neutral open-gripper settling controls. Do not call `env.reset()` or
add another initialization settling sequence after loading. BDDL bootstrap
regions construct the model; the saved state fixes the layout.

## Collision metric and validation scope

Use **`SceneCollisionMonitor`** and **`summarize_suite`** for the canonical
`scene-contact-v3` benchmark metric:

| Result | Meaning |
|---|---|
| `raw_goal_success` | Calibrated LIBERO task predicates are satisfied |
| `collision_free_success` | `raw_goal_success` and zero forbidden scene collisions (`scene_collision_free`) |
| `scene_collision_free` / `added_obstacle_collision_free` | Whether the episode avoided forbidden scene / added-obstacle collisions |
| `max_forbidden_force_n` | Peak contact normal force (`N`) across all forbidden cross-object contacts |
| `obstacle_max_displacement_m` / `obstacle_max_rotation_deg` | Peak horizontal shift (`m`) and rotation (`deg`) of `collision_obstacle_1` |
| `scene_collision_count` / `added_obstacle_collision_count` | Distinct forbidden collision onset events |
| `allowed_contacts_by_reason` | Counts of normal exempted task contacts, separated from collisions |

Suite-level evaluation (`summarize_suite`) reports `success_rate`,
`collision_free_success_rate`, `scene_collision_episode_rate`,
`added_obstacle_collision_episode_rate`, `collision_severity` (across collision
episodes), and total onset counts over each task and over all 100 episodes.

### Layer 1: Geometric functional task-contact whitelist

Normal task contacts are exempted purely from BDDL goal predicates and compiled
MuJoCo geometry, with zero dependence on policy logs:

- **Table support (`tabletop_support`):** a movable object rests upward (`<= 35°`
  normal tilt) on the co-planar main tabletop boxes. Table sides/underside remain
  forbidden.
- **Fingertip tabletop contact (`fingertip_table_contact`):** original
  finger/fingerpad collision geoms touch the main tabletop's top face during
  low-profile tabletop grasping or placement. Palm/hand housing
  (`gripper0_hand_collision`) and arm links (`robot0_link*`) touching the table
  remain forbidden.
- **Grasp (`target_finger_grasp`):** original finger/fingerpad collision geoms
  contact a goal-designated manipulation target. Palm/arm contacts with targets,
  and finger contacts with distractors or `collision_obstacle_1`, remain
  forbidden.
- **Co-destination target contact (`target_object_contact`):** manipulation
  targets sharing an assigned goal destination contact or stack against each
  other (e.g. two items placed in the same basket or on the same stove).
- **Assigned destination cavity / support (`goal_destination_cavity`):** a
  manipulation target contacts the explicit interior cavity (floor, inner side
  walls, and enclosed cavity ceiling such as `microwave_1_g6`) or upper support
  surface of its *own* assigned destination (and within its compartment footprint
  where applicable). Wrong plates, exterior cabinet faces/handles, upper/middle
  drawers when targeting the bottom drawer, and ramming a basket's outer wall
  from outside remain forbidden.
- **Container insertion (`container_gripper_insertion`):** gripper fingers or
  hand housing brush the rim/inner walls of an assigned open-top container
  (`basket_1`, `desk_caddy_1`) or fingers brush the inner walls of the assigned
  target drawer without shoving (`<= 20 mm`) or tipping (`<= 5°`) the container.
  Arm links remain forbidden.
- **Fixture manipulation (`fixture_manipulation`):** original fingers contact
  the goal fixture's explicit handle/knob geoms, or fingers/hand push the
  goal fixture's movable door panel (`microwave_1_g17`) or drawer front
  faceplate (`white_cabinet_1_g33`, `white_cabinet_1_g35`). Arm-link contacts and
  contacts with fixed cabinet frames or non-target drawers remain forbidden.

### Layer 2: Physical consequence criteria

Any non-exempted cross-object contact counts as a collision when:

1. **Contact normal force** reaches at least **`1.0 N`
   (`force_threshold_n=1.0`)** (sub-1 N zero-consequence brushes are recorded in
   `subthreshold_contact_samples_by_phase`), **or**
2. **Unintended object displacement / rotation:** `collision_obstacle_1` or any
   non-target distractor shifts horizontally past **`2 mm`
   (`displacement_threshold_m=0.002`)** or rotates past **`2°`
   (`rotation_threshold_deg=2.0`)** relative to its settled start pose, **or**
3. **Container disturbance:** a movable destination container is shoved
   horizontally past **`20 mm` (`container_displacement_limit_m=0.020`)** or
   tilted past **`5°` (`container_tilt_limit_deg=5.0`)**.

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
