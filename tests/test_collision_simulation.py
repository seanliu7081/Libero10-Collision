"""Regression checks on actual frozen scenes; run with pytest --simulation.

The contact and displacement probes modify in-memory simulation state only.
"""

import numpy as np
import pytest

from libero10_collision import load_episode
from libero10_collision.collision import SceneCollisionMonitor
from libero10_collision.runtime import HOLD, obs_hash

pytestmark = pytest.mark.simulation


def put(env, name, position):
    joint = env.env.objects_dict[name].joints[0]
    pose = np.array(env.sim.data.get_joint_qpos(joint)).copy()
    pose[:3] = position
    env.sim.data.set_joint_qpos(joint, pose)


def pair_present(result, first, second):
    return any(set(row["owners"]) == {first, second} for row in result["colliding_pairs"])


def test_target_pair_exempted_while_force_and_displacement_collisions_accumulate():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        first, second = "alphabet_soup_1", "tomato_sauce_1"
        put(env, first, [.28, -.30, .75])
        put(env, second, [.295, -.30, .75])
        env.sim.forward()
        previous = env.sim.step
        # Two manipulation targets sharing basket_1 are exempted.
        with SceneCollisionMonitor(env) as target_pair_monitor:
            tp_result = target_pair_monitor.result(raw_goal_success=False)
            assert tp_result["metric_version"] == "scene-contact-v3"
            assert tp_result["scene_collision_free"]
            assert tp_result["scene_collision_count"] == 0
            assert tp_result["added_obstacle_collision_count"] == 0
            assert tp_result["allowed_contacts_by_reason"]["target_object_contact"]["initial"] >= 1
        assert env.sim.step == previous

        # Overlap first target with a distractor so MuJoCo contact force exceeds 1 N.
        put(env, second, [.45, -.30, .75])
        distractor = "cream_cheese_1"
        put(env, distractor, [.285, -.30, .75])
        env.sim.forward()
        with SceneCollisionMonitor(env) as monitor:
            result = monitor.result(raw_goal_success=False)
            assert result["metric_version"] == "scene-contact-v3"
            assert not result["scene_collision_free"]
            assert result["scene_collision_count"] == 1
            assert result["added_obstacle_collision_count"] == 0
            assert result["added_obstacle_collision_free"]
            assert result["max_forbidden_force_n"] >= 1.0
            assert pair_present(result, first, distractor)
            for _ in range(3):
                monitor.sample_endpoint()
            repeated = monitor.result(raw_goal_success=False)
            assert repeated["scene_collision_count"] == 1
            repeated["colliding_pairs"].clear()
            assert monitor.snapshot()["colliding_pairs"]
            # Move distractor back to its settled initial pose to avoid > 2 mm displacement trigger, then re-collide.
            init_p = monitor._initial_object_poses[distractor][0].copy()
            put(env, first, [.45, .10, .75])
            put(env, distractor, init_p)
            monitor.sample_endpoint()
            assert monitor.result(raw_goal_success=False)["scene_collision_count"] == 1
            put(env, first, init_p + np.array([.005, 0., 0.]))
            monitor.sample_endpoint()
            assert monitor.result(raw_goal_success=False)["scene_collision_count"] == 2
        assert env.sim.step == previous
        with pytest.raises(RuntimeError):
            monitor.attach()


def test_added_obstacle_force_and_sub_newton_displacement_both_count():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        # 1) Sub-newton displacement: shifting collision_obstacle_1 by 5 mm horizontally without active overlap
        with SceneCollisionMonitor(env) as disp_monitor:
            obs_init = disp_monitor._initial_object_poses["collision_obstacle_1"][0].copy()
            put(env, "collision_obstacle_1", obs_init + np.array([0.005, 0.0, 0.0]))
            disp_monitor.sample_endpoint()
            disp_res = disp_monitor.result(raw_goal_success=True, execution_time_s=12.5, model_queries=3)
        assert not disp_res["added_obstacle_collision_free"]
        assert not disp_res["scene_collision_free"]
        assert not disp_res["success_wo_collision"]
        assert not disp_res["collision_free_success"]
        assert disp_res["execution_time_s"] == pytest.approx(12.5)
        assert disp_res["model_queries"] == pytest.approx(3.0)
        assert disp_res["added_obstacle_collision_count"] == 1
        assert disp_res["obstacle_max_displacement_m"] == pytest.approx(0.005, abs=1e-5)

        # 2) Direct overlap force collision
        target = "alphabet_soup_1"
        put(env, target, [.28, -.30, .75])
        put(env, "collision_obstacle_1", [.285, -.30, .75])
        env.sim.forward()
        with SceneCollisionMonitor(env) as monitor:
            result = monitor.result(raw_goal_success=False)
        assert not result["added_obstacle_collision_free"]
        assert not result["scene_collision_free"]
        assert result["added_obstacle_collision_count"] == 1
        assert result["scene_collision_count"] == 1
        assert result["max_obstacle_force_n"] >= 1.0
        assert pair_present(result, target, "collision_obstacle_1")


def test_container_rocking_within_20mm_is_allowed_while_shoving_past_20mm_counts():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        joint = env.env.objects_dict["basket_1"].joints[0]
        with SceneCollisionMonitor(env) as monitor:
            pose = np.array(env.sim.data.get_joint_qpos(joint)).copy()
            # Rock basket by ~8 deg with 8 mm horizontal shift (<= 20 mm) clear of table penetration: allowed.
            angle = np.deg2rad(8.0)
            dq = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
            w1, x1, y1, z1 = dq
            w2, x2, y2, z2 = pose[3:7]
            pose[0] += 0.008
            pose[2] += 0.020
            pose[3:7] = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ])
            env.sim.data.set_joint_qpos(joint, pose)
            monitor.sample_endpoint()
            assert monitor.result(raw_goal_success=True)["scene_collision_free"]

            # Shove basket horizontally past 20 mm (25 mm): counts as container_disturbed.
            pose[0] += 0.017
            env.sim.data.set_joint_qpos(joint, pose)
            monitor.sample_endpoint()
            shoved = monitor.result(raw_goal_success=True)
            assert not shoved["scene_collision_free"]
            assert not shoved["success_wo_collision"]
            assert any(e.get("trigger") == "container_disturbed" for e in shoved["onset_events"])


def test_transient_physics_substep_spikes_are_filtered_until_sustained():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="min_physics_substeps"):
                SceneCollisionMonitor(env, min_physics_substeps=bad)

        obs_init = np.array(env.sim.data.get_joint_qpos(env.env.objects_dict["collision_obstacle_1"].joints[0])).copy()
        target_init = np.array(env.sim.data.get_joint_qpos(env.env.objects_dict["alphabet_soup_1"].joints[0])).copy()

        # A transient 3-substep (6 ms < 10 ms) force overlap that clears without displacing the obstacle is ignored.
        overlap_pos = obs_init[:3] + np.array([0.0, 0.0, 0.05])
        clear_pos = np.array([0.28, -0.30, 0.85])
        with SceneCollisionMonitor(env) as monitor:
            for step_idx in range(25):
                put(env, "alphabet_soup_1", overlap_pos if step_idx in (4, 5, 6) else clear_pos)
                env.sim.data.set_joint_qpos(env.env.objects_dict["collision_obstacle_1"].joints[0], obs_init)
                env.sim.forward()
                monitor.physics_steps += 1
                monitor._inspect("physics")
            monitor.sample_endpoint()
            transient_res = monitor.result(raw_goal_success=True)
        assert transient_res["scene_collision_free"]
        assert transient_res["success_wo_collision"]
        assert transient_res["transient_substep_contact_samples"] >= 3

        # A sustained 5-substep (10 ms) force overlap counts as a forbidden collision.
        env.sim.data.set_joint_qpos(env.env.objects_dict["collision_obstacle_1"].joints[0], obs_init)
        env.sim.data.set_joint_qpos(env.env.objects_dict["alphabet_soup_1"].joints[0], target_init)
        env.sim.forward()
        with SceneCollisionMonitor(env) as monitor:
            for step_idx in range(25):
                put(env, "alphabet_soup_1", overlap_pos if 10 <= step_idx < 15 else clear_pos)
                env.sim.data.set_joint_qpos(env.env.objects_dict["collision_obstacle_1"].joints[0], obs_init)
                env.sim.forward()
                monitor.physics_steps += 1
                monitor._inspect("physics")
            monitor.sample_endpoint()
            sustained_res = monitor.result(raw_goal_success=True)
        assert not sustained_res["scene_collision_free"]
        assert not sustained_res["success_wo_collision"]
        assert sustained_res["added_obstacle_collision_count"] == 1
        assert sustained_res["scene_collision_count"] == 1
        assert sustained_res["physics_contact_samples"] >= 5


def test_monitor_preserves_dynamics_observations_and_solver_warmstart():
    trajectory = []
    with load_episode("t01", 0, render_size=128) as (env, _, _):
        for _ in range(4):
            observation, _, _, _ = env.step(HOLD)
            trajectory.append((np.asarray(env.sim.get_state().flatten()).copy(),
                               obs_hash(observation), env.sim.data.qacc_warmstart.copy()))
    with load_episode("t01", 0, render_size=128) as (env, _, _):
        previous = env.sim.step
        with SceneCollisionMonitor(env) as monitor:
            assert monitor.result(raw_goal_success=False)["scene_collision_free"]
            for expected_state, expected_obs, expected_warmstart in trajectory:
                observation, _, _, _ = env.step(HOLD)
                before = np.asarray(env.sim.get_state().flatten()).copy()
                warmstart = env.sim.data.qacc_warmstart.copy()
                monitor.sample_endpoint()
                assert np.array_equal(np.asarray(env.sim.get_state().flatten()), before)
                assert np.array_equal(env.sim.data.qacc_warmstart, warmstart)
                assert np.array_equal(before, expected_state)
                assert obs_hash(observation) == expected_obs
                assert np.array_equal(warmstart, expected_warmstart)
            result = monitor.result(raw_goal_success=False)
            assert result["physics_steps"] == 100
            assert result["inspections_by_phase"] == {"initial": 1, "physics": 100, "endpoint": 4}
            assert result["scene_collision_free"]
        assert env.sim.step == previous
        with pytest.raises(ValueError, match="deliberate"):
            with SceneCollisionMonitor(env):
                raise ValueError("deliberate context exception")
        assert env.sim.step == previous
