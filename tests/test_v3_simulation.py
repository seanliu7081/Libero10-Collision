"""scene-contact-v3 and the t05 caddy calibration on actual frozen scenes; run with pytest --simulation."""

import numpy as np
import pytest

from libero10_collision import SceneCollisionMonitorV3, load_episode
from libero10_collision.runtime import HOLD

pytestmark = pytest.mark.simulation


def put(env, name, position):
    joint = env.env.objects_dict[name].joints[0]
    pose = np.array(env.sim.data.get_joint_qpos(joint)).copy()
    pose[:3] = position
    env.sim.data.set_joint_qpos(joint, pose)


def test_v3_counts_the_arm_shoving_the_obstacle_that_v2_ignores():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        core, sim = env.env, env.sim
        robot = core.robots[0]
        bottle = np.array(sim.data.body_xpos[core.obj_body_id["collision_obstacle_1"]])

        def move(target, steps):                     # OSC_POSE delta actions, gripper closed
            for _ in range(steps):
                hand = np.array(sim.data.site_xpos[robot.eef_site_id])
                env.step([*np.clip((np.asarray(target) - hand) / 0.05, -1, 1), 0, 0, 0, 1.0])

        with SceneCollisionMonitorV3(env) as monitor:
            move(bottle + [-0.15, 0.0, 0.12], 60)    # beside the bottle, at mid height
            move(bottle + [0.08, 0.0, 0.12], 60)     # through where the bottle stands
            result = monitor.result(raw_goal_success=False)
        assert result["metric_version"] == "scene-contact-v3"
        assert result["scene_contact_v2"]["scene_collision_count"] == 0     # the shove never sinks 2 mm
        event = next(e for e in result["collision_events"] if set(e["owners"]) == {"robot", "collision_obstacle_1"})
        assert "force" in event["why"] and event["max_force_n"] >= 1.0 and event["max_depth_m"] < 0.002
        assert result["added_obstacle_collision_count"] >= 1


def test_v3_keeps_target_target_contacts_exempt():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        put(env, "alphabet_soup_1", [.28, -.30, .75])
        put(env, "tomato_sauce_1", [.295, -.30, .75])
        env.sim.forward()
        with SceneCollisionMonitorV3(env) as monitor:
            for _ in range(10):
                env.step(HOLD)
            result = monitor.result(raw_goal_success=False)
        assert not any(set(e["owners"]) == {"alphabet_soup_1", "tomato_sauce_1"} for e in result["collision_events"])


def test_t05_book_standing_on_the_back_compartment_floor_meets_the_goal():
    with load_episode("t05", 0, render_size=128) as (env, _, _):
        name = "desk_caddy_1_back_contain_region"
        sim, core = env.sim, env.env
        site = np.array(sim.data.get_site_xpos(name))
        size = np.abs(np.array(sim.data.get_site_xmat(name)) @ core.object_sites_dict[name].size)
        put(env, "black_book_1", [site[0], site[1], 0.8986])     # book origin = its bottom face, on the floor
        sim.forward()
        assert env.check_success()
        assert not (0.8986 > site[2] - size[2] - 0.01)            # LIBERO's own (unlowered) box misses it
        put(env, "black_book_1", [site[0], site[1], 1.03])       # held with its bottom near the caddy rim
        sim.forward()
        assert not env.check_success()
        assert site[2] - size[2] - 0.01 < 1.03 < site[2] + size[2]  # ... which LIBERO's own box accepted
