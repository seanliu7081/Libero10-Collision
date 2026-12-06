"""Controlled contacts against the real compiled scene geometry.

Exercises the scene-contact-v3 automatic kinematic-tree and goal-site geometric
whitelist (tabletop support, fingertip tabletop contact, target finger grasp,
co-destination target-target contact, assigned destination cavity/support,
unified container/cavity gripper insertion, and jointed-body fixture
manipulation) and the two-tier force boundaries (1.0 N red-line vs 15.0 N
compliant fixture/tabletop impact limit).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from libero10_collision import load_episode
from libero10_collision.collision import SceneCollisionMonitor

pytestmark = pytest.mark.simulation


def assert_classification(env, first, second, *, allowed, reason=None,
                          subthreshold=False, distance=-.001, margin=0.,
                          normal_force_n=None, normal=(0, 0, 1), point=None):
    if normal_force_n is None:
        normal_force_n = 0.5 if subthreshold else 5.0
    model, data = env.sim.model, env.sim.data
    ids = [model.geom_name2id(g) if isinstance(g, str) else g for g in (first, second)]
    contact = SimpleNamespace(geom1=ids[0], geom2=ids[1], dist=distance,
                              includemargin=margin, normal_force_n=normal_force_n,
                              frame=np.r_[normal, [0.] * 6],
                              pos=np.array(point if point is not None else [0., 0., 0.]))

    class DataProxy:
        ncon = 1

        def __getattr__(self, key):
            return getattr(data, key)

    proxy_data = DataProxy()
    proxy_data.contact = [contact]
    monitor = SceneCollisionMonitor(env)
    monitor.sim = SimpleNamespace(model=model, data=proxy_data, step=lambda: None)
    with monitor:
        result = monitor.result(raw_goal_success=False)
    assert result["metric_version"] == "scene-contact-v3"
    assert result["scene_collision_free"] is allowed
    assert result["scene_collision_count"] == (0 if allowed else 1)
    if reason is not None:
        assert result["allowed_contacts_by_reason"].get(reason, {}).get("initial", 0) == 1
    if subthreshold:
        assert result["subthreshold_contact_samples_by_phase"]["initial"] == 1
    if not allowed:
        assert result["initial_contact_samples"] == 1
        assert result["distinct_onset_events"] == 1


def top_point(env, geom):
    gid = env.sim.model.geom_name2id(geom) if isinstance(geom, str) else geom
    rotation = env.sim.data.geom_xmat[gid].reshape(3, 3)
    axis = int(np.argmax(abs(rotation[2])))
    sign = 1 if rotation[2, axis] > 0 else -1
    return env.sim.data.geom_xpos[gid] + rotation[:, axis] * env.sim.model.geom_size[gid, axis] * sign


def test_table_fingertip_grasp_container_and_force_boundaries():
    with load_episode("t00", 0, render_size=128) as (env, _, _):
        monitor = SceneCollisionMonitor(env)
        finger = next(iter(monitor._finger_geoms))
        hand = next(iter(monitor._hand_geoms))
        arm = next(g for g, item in monitor.geometry.items()
                   if item["owner"] == "robot" and g not in monitor._finger_geoms and g not in monitor._hand_geoms)
        target = "alphabet_soup_1_g1"
        second_target = "tomato_sauce_1_g1"
        distractor = "cream_cheese_1_g1"
        obstacle = next(g for g, item in monitor.geometry.items()
                        if item["owner"] == "collision_obstacle_1")
        table = next(iter(monitor._table_geoms))
        top = top_point(env, table)

        # Tabletop support for movable objects, and fingertip-only tabletop exemption.
        # Hand/target grazing tabletop < 15 N is compliant subthreshold; >= 15 N impact or any >= 1 N arm hit is forbidden.
        assert_classification(env, table, target, allowed=True, reason="tabletop_support", point=top)
        assert_classification(env, target, table, allowed=True, reason="tabletop_support",
                              point=top, normal=(0, 0, -1))
        assert_classification(env, table, finger, allowed=True, reason="fingertip_table_contact", point=top,
                              normal_force_n=25.0)
        assert_classification(env, table, hand, allowed=True, subthreshold=True, point=top, normal_force_n=5.0)
        assert_classification(env, table, hand, allowed=False, point=top, normal_force_n=20.0)
        assert_classification(env, table, arm, allowed=False, point=top, normal_force_n=2.0)
        assert_classification(env, table, target, allowed=True, subthreshold=True,
                              point=top, normal=(1, 0, 0), normal_force_n=5.0)
        assert_classification(env, table, target, allowed=False, point=top, normal=(1, 0, 0), normal_force_n=20.0)

        # Finger grasp on target and co-destination target-target contact are exempted;
        # hand brushing target < 15 N is subthreshold, >= 15 N is forbidden; arm on target >= 1 N is forbidden.
        assert_classification(env, finger, target, allowed=True, reason="target_finger_grasp", normal_force_n=25.0)
        assert_classification(env, hand, target, allowed=True, subthreshold=True, normal_force_n=5.0)
        assert_classification(env, hand, target, allowed=False, normal_force_n=20.0)
        assert_classification(env, arm, target, allowed=False, normal_force_n=2.0)
        assert_classification(env, target, second_target, allowed=True,
                              reason="target_object_contact", normal_force_n=10.0)

        # Benign gripper insertion into basket_1 is allowed for finger/hand, forbidden for arm links.
        assert_classification(env, finger, "basket_1_g2", allowed=True,
                              reason="container_gripper_insertion", normal_force_n=20.0)
        assert_classification(env, hand, "basket_1_g2", allowed=True,
                              reason="container_gripper_insertion", normal_force_n=20.0)
        assert_classification(env, arm, "basket_1_g2", allowed=False, normal_force_n=2.0)

        # Zero-tolerance red-line force boundary (1.0 N) on obstacle and distractors.
        assert_classification(env, finger, obstacle, allowed=True, subthreshold=True, normal_force_n=0.6)
        assert_classification(env, target, distractor, allowed=True, subthreshold=True, normal_force_n=0.99)
        assert_classification(env, finger, obstacle, allowed=False, normal_force_n=1.0)
        assert_classification(env, finger, distractor, allowed=False, normal_force_n=2.0)
        assert_classification(env, target, distractor, allowed=False, normal_force_n=1.5)

        for invalid in [-0.1, float("nan"), float("inf"), True]:
            with pytest.raises(ValueError):
                SceneCollisionMonitor(env, force_threshold_n=invalid)
            with pytest.raises(ValueError):
                SceneCollisionMonitor(env, fixture_impact_threshold_n=invalid)
            with pytest.raises(ValueError):
                SceneCollisionMonitor(env, displacement_threshold_m=invalid)
        with pytest.raises(ValueError, match="fixture_impact_threshold_n"):
            SceneCollisionMonitor(env, force_threshold_n=5.0, fixture_impact_threshold_n=4.0)


def test_only_correct_plate_and_co_destination_targets_are_allowed():
    with load_episode("t04", 0, render_size=128) as (env, _, _):
        mug1, mug2 = "porcelain_mug_1_g1", "white_yellow_mug_1_g1"
        left, right = "plate_1_g1", "plate_2_g1"
        top_left = top_point(env, left)
        assert_classification(env, left, mug1, allowed=True, reason="goal_destination_cavity", point=top_left)
        assert_classification(env, right, mug1, allowed=False, point=top_point(env, right), normal_force_n=3.0)
        # In t04 the two mugs have distinct destinations (plate_1 vs plate_2), so colliding them is forbidden.
        assert_classification(env, mug1, mug2, allowed=False, normal_force_n=3.0)


def test_caddy_support_respects_destination_compartment():
    with load_episode("t05", 0, render_size=128) as (env, _, _):
        target, floor = "black_book_1_g1", "desk_caddy_1_g1"
        site = env.sim.model.site_name2id("desk_caddy_1_back_contain_region")
        point = env.sim.data.site_xpos[site].copy()
        point[2] = top_point(env, floor)[2]
        assert_classification(env, floor, target, allowed=True, reason="goal_destination_cavity", point=point)
        assert_classification(env, floor, target, allowed=False, point=point + [.09, 0, 0], normal_force_n=3.0)


def test_enclosed_cavities_and_fixture_manipulation_rules():
    # t09 microwave:
    # - interior cavity (g3..g7) derived automatically while exterior keypad panel (g8) is excluded;
    # - finger inside cavity g6 is exempted (container_gripper_insertion), whereas hand on enclosed ceiling g6 is not;
    # - finger AND hand on jointed door body (door g17 + handle g14..g16) are exempted (fixture_manipulation);
    # - compliant (< 15 N) door nudge on mug or graze on g8 is subthreshold; structural (>= 15 N) impact is forbidden;
    # - arm link on door g17 stays on the 1.0 N red line.
    with load_episode("t09", 0, render_size=128) as (env, _, _):
        monitor = SceneCollisionMonitor(env)
        finger = next(iter(monitor._finger_geoms))
        hand = next(iter(monitor._hand_geoms))
        arm = next(g for g, item in monitor.geometry.items()
                   if item["owner"] == "robot" and g not in monitor._finger_geoms and g not in monitor._hand_geoms)
        mug = "white_yellow_mug_1_g1"
        assert_classification(env, mug, "microwave_1_g6", allowed=True, reason="goal_destination_cavity", normal_force_n=20.0)
        assert_classification(env, mug, "microwave_1_g7", allowed=True,
                              reason="goal_destination_cavity", normal=(1, 0, 0), normal_force_n=20.0)
        assert_classification(env, mug, "microwave_1_g8", allowed=False, normal_force_n=20.0)
        assert_classification(env, mug, "microwave_1_g17", allowed=True, subthreshold=True, normal_force_n=3.4)
        assert_classification(env, mug, "microwave_1_g17", allowed=False, normal_force_n=20.0)
        assert_classification(env, finger, "microwave_1_g6", allowed=True,
                              reason="container_gripper_insertion", normal_force_n=20.0)
        assert_classification(env, hand, "microwave_1_g6", allowed=False, normal_force_n=20.0)
        assert_classification(env, finger, "microwave_1_g14", allowed=True, reason="fixture_manipulation", normal_force_n=20.0)
        assert_classification(env, hand, "microwave_1_g14", allowed=True, reason="fixture_manipulation", normal_force_n=20.0)
        assert_classification(env, finger, "microwave_1_g17", allowed=True, reason="fixture_manipulation", normal_force_n=20.0)
        assert_classification(env, hand, "microwave_1_g17", allowed=True, reason="fixture_manipulation", normal_force_n=20.0)
        assert_classification(env, hand, "microwave_1_g8", allowed=True, subthreshold=True, normal_force_n=5.0)
        assert_classification(env, hand, "microwave_1_g8", allowed=False, normal_force_n=20.0)
        assert_classification(env, arm, "microwave_1_g17", allowed=False, normal_force_n=2.0)

    # t08 stove: moka pot touching burner / base at oblique angle or off-center is allowed; distractor is forbidden.
    with load_episode("t08", 0, render_size=128) as (env, _, _):
        monitor = SceneCollisionMonitor(env)
        pot = next(g for g, item in monitor.geometry.items() if item["owner"] == "moka_pot_1")
        assert_classification(env, pot, "flat_stove_1_collision_burner", allowed=True,
                              reason="goal_destination_cavity", normal=(1, 0, 0), normal_force_n=20.0)
        assert_classification(env, pot, "flat_stove_1_base", allowed=True,
                              reason="goal_destination_cavity", normal=(1, 0, 0), normal_force_n=20.0)

    # t03 cabinet:
    # - bowl/finger in bottom drawer (g33..g38) and finger/hand on bottom drawer jointed body (g33..g42) exempted;
    # - compliant (< 15 N) grazes on upper/middle drawers (g18, g29) or cabinet roof (g9) are subthreshold,
    #   while structural (>= 15 N) impacts are forbidden;
    # - non-goal fixture (wine_rack_1) stays on the 1.0 N red line.
    with load_episode("t03", 0, render_size=128) as (env, _, _):
        monitor = SceneCollisionMonitor(env)
        finger = next(iter(monitor._finger_geoms))
        hand = next(iter(monitor._hand_geoms))
        bowl = "akita_black_bowl_1_g1"
        wine_rack = next(g for g, item in monitor.geometry.items() if item["owner"] == "wine_rack_1")
        assert_classification(env, bowl, "white_cabinet_1_g35", allowed=True, reason="goal_destination_cavity", normal_force_n=20.0)
        assert_classification(env, bowl, "white_cabinet_1_g18", allowed=True, subthreshold=True, normal_force_n=8.0)
        assert_classification(env, bowl, "white_cabinet_1_g18", allowed=False, normal_force_n=20.0)
        assert_classification(env, bowl, "white_cabinet_1_g29", allowed=True, subthreshold=True, normal_force_n=8.0)
        assert_classification(env, bowl, "white_cabinet_1_g29", allowed=False, normal_force_n=20.0)
        assert_classification(env, finger, "white_cabinet_1_g33", allowed=True,
                              reason="container_gripper_insertion", normal_force_n=20.0)
        assert_classification(env, hand, "white_cabinet_1_g40", allowed=True,
                              reason="fixture_manipulation", normal_force_n=20.0)
        assert_classification(env, finger, "white_cabinet_1_g9", allowed=True, subthreshold=True, normal_force_n=8.0)
        assert_classification(env, finger, "white_cabinet_1_g9", allowed=False, normal_force_n=20.0)
        assert_classification(env, finger, "white_cabinet_1_g11", allowed=False, normal_force_n=20.0)
        assert_classification(env, finger, wine_rack, allowed=False, normal_force_n=2.0)
