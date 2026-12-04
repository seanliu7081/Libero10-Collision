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
successful-episode efficiency (`model_calls` and `control_time_s` when
applicable), **total added-obstacle collision count**, and **total scene
collision count** (summed across all episodes in each task/suite, independent of
task success). A neutral smoke test is an installation check, not a policy
baseline or task demonstration.

The loader verifies each input hash, restores `initial_state.npy`, and executes
exactly ten neutral open-gripper settling controls. Do not call `env.reset()` or
add another initialization settling sequence after loading. BDDL bootstrap
regions construct the model; the saved state fixes the layout.

## Collision metric and validation scope

Use **`SceneCollisionMonitorV3`** (`scene-contact-v3`, current), **`UprightTracker`** /
**`release_and_judge`** (`upright-v1`) and **`summarize_suite`**. Task success, upright
success and collision counts are evaluated and reported independently.

### scene-contact-v3 (1.1.0)

MuJoCo contacts in these scenes are rarely deeper than 1 mm even when the arm shoves a
cabinet at 100+ N, so v2's 2 mm penetration test misses most real collisions. v3 groups
the contacts of each owner pair into spells (physics substeps in contact; gaps up to one
20 Hz control step, 25 substeps, are bridged) and counts a non-exempt spell **once** if
any of these holds:

- it reaches **>= 2 mm** penetration;
- it lasts more than **5 substeps** and reaches **>= 1 N** contact normal force;
- it lasts more than 5 substeps and moves a hit body **> 10 mm or > 10 degrees**
  (measured from the start of the spell to 0.5 s after it; robot links, held objects
  and bodies already moving when they joined the spell are not hit bodies).

Exemptions are v2's (below) with these changes: a target resting on its destination's
support surface is exempt up to **5 mm** deep, also outside the goal region's footprint;
finger contact with a target is exempt only if **both fingers hold that target** at some
point of the same spell (touching an already placed target counts); **fingertips on the
tabletop** are exempt. A robot spell that touched only a fixture's jointed parts (a door or
drawer pushed instead of operated by its handle) is counted and also reported as
`door_drawer_push_count`. The v2 result of the same episode is kept under
`scene_contact_v2`. `summarize_suite` adds `door_drawer_push_count`, and with
`success_upright` on every record, `success_upright_count` and
`collision_free_upright_success_count` (zero scene collisions; also with door/drawer pushes
allowed).

### upright-v1

LIBERO's `In`/`On` predicates test one reference point and never orientation. upright-v1
records each movable object's settled start pose (`UprightTracker(env)` right after
`load_episode`) and calls an object fallen when its start up-direction leans more than
**45 degrees** from vertical; this covers y-up assets and flat boxes alike. After
`raw_goal_success`, `release_and_judge` runs a scripted release and settle (open the gripper
0.5 s, raise the hand about 10 cm in 1 s, hold 2 s; OSC_POSE, so a harness that switched
controllers must switch back) and reports `success_upright`: success with no goal target and
no other movable object fallen. Objects inside a basket's contain region may lie down.
Take the collision result before calling it.

### scene-contact-v2

| Result | Meaning |
|---|---|
| `raw_goal_success` | Calibrated LIBERO task predicates are satisfied |
| `added_obstacle_collision_count` | Distinct `>= 2 mm` collision events involving `collision_obstacle_1` |
| `scene_collision_count` | Distinct `>= 2 mm` forbidden cross-object scene collision events (including added-obstacle collisions) |
| `colliding_pairs` / `onset_events` | Involved owners/geometries, contact counts, penetration and first-collision locations |
| `allowed_contacts_by_reason` | Counts of normal exempted task contacts, separated from collisions |

Suite-level evaluation sums `added_obstacle_collision_count` and
`scene_collision_count` over all ten episodes of each task and over all 100
episodes of the suite, regardless of whether an episode achieved
`raw_goal_success`. Only contacts whose simulated penetration reaches at least
**2 mm (`collision_penetration_threshold_m=0.002`)** count as collisions;
sub-2 mm grazes are recorded diagnostically in
`subthreshold_contact_samples_by_phase` without creating collision events.

The following normal task contacts are exempted from collisions:

- **Table support (`tabletop_support`):** a movable object contacts the measured
  main tabletop's top face with an upward normal within `2 mm` penetration. Table
  sides/underside and robot-table contacts (`>= 2 mm`) remain forbidden.
- **Grasp (`target_finger_grasp`):** original finger/fingerpad collision geoms
  contact a goal-designated manipulation target (soft grasp/release pad
  compression is exempted). Palm/arm contacts (`>= 2 mm`) and finger contacts
  with distractors or the added obstacle (`>= 2 mm`) remain forbidden.
- **Target–target contact (`target_object_contact`):** goal-designated
  manipulation targets contact or stack against each other (e.g. two items
  placed into the same basket). Contacts with distractors or the added obstacle
  (`>= 2 mm`) remain forbidden.
- **Fixture operation (`fixture_finger_interaction`):** fingers contact the
  task's explicit drawer/microwave handle or stove-knob geoms within `2 mm`
  penetration. Other fixture surfaces remain forbidden.
- **Goal placement (`goal_destination_support`):** the correct target contacts
  the explicit upper support surface of its designated destination within `2 mm`
  penetration and within the goal region's horizontal footprint where
  applicable. Plates include their actual sloped support facets. Wrong
  destinations and container walls/dividers (`>= 2 mm`) remain forbidden.

Finger–target permission describes a geometric contact category; it does not
infer policy intent or prove a stable grasp.

Support and handle exceptions use a **2 mm simulated penetration** tolerance by
default (`intended_contact_tolerance_m=0.002`), matching
`collision_penetration_threshold_m=0.002`. Upward support uses a 35-degree normal
limit and a contact-point/top-face check. The hook inspects every physics
substep, with optional endpoint samples, without temporal debounce.

Same-owner contacts are excluded, including robot self-contact and internal
mechanics within one fixture. Normal task contacts are classified geometrically;
native goal success alone never exempts an entire target–fixture pair.

`AddedObstacleCollisionMonitor` remains available with its unchanged
`added-obstacle-contact-v1` behavior for historical comparisons. New and old
metrics must be labeled with their versions (`scene-contact-v3`, `scene-contact-v2`,
`scene-contact-v1` / `added-obstacle-contact-v1`).

The frozen suites previously passed scene, scaling, reachability and individual
physical grasp/fixture checks: 160 grasp/lifts and 30 fixture actions. Physical
probes started at initialized pregrasp/precontact; initial approaches were
checked separately. **Full placement, sequential task completion and policy
success remain untested.** Goal predicates follow LIBERO with two plate-task
calibrations applied by `load_episode` / `make_env`: plate-placement goals
(`On <obj> <plate>`, e.g. `t04` and `t06`) use a 5 cm (`0.05 m`) horizontal
center-distance threshold (requiring physical plate contact and `z_plate <= z_obj`),
`t06`'s `living_room_table_plate_right_region` spans `(0.02, 0.05, 0.26, 0.27)`, and
`t05`'s `desk_caddy_1_back_contain_region` is lowered by 2 cm: LIBERO's `desk_caddy.xml`
shrank the left, right and back regions to half-height 0.06046 but lowered only the
left/right centres (0.08558 to 0.06558), leaving the back box bottom 11.3 mm above the
compartment floor. LIBERO tests the book's body origin, at its bottom face, so a book
standing on the floor failed while a book held near the caddy rim passed.

LIBERO-derived task definitions and source state data retain the upstream
license notice in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
