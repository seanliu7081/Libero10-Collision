"""Static checks of the upright rule (upright-v1) and the suite summary's upright/door fields."""

import numpy as np
import pytest

from libero10_collision.collision import summarize_suite
from libero10_collision.upright import tilt_deg, up_axis, verdict


def rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_upright_axis_comes_from_the_start_pose():
    start = rx(90)                      # a y-up asset standing: body y up, body z horizontal
    axis = up_axis(start)
    assert np.allclose(axis, [0, 1, 0])
    assert tilt_deg(start, axis) == pytest.approx(0, abs=1e-6)
    assert tilt_deg(rz(73) @ start, axis) == pytest.approx(0, abs=1e-6)
    assert tilt_deg(rx(30) @ start, axis) == pytest.approx(30)
    assert tilt_deg(rx(90) @ start, axis) == pytest.approx(90)
    assert tilt_deg(rx(180) @ start, axis) == pytest.approx(180)    # a flat box upside down has fallen


def test_verdict_reasons_and_basket_exemption():
    obj = lambda label, role, fallen, basket=False: {"label": label, "role": role, "fallen": fallen, "in_basket": basket}
    assert verdict(True, [obj("soup", "target", True, basket=True), obj("milk", "object", False)]) == (True, [])
    ok, reasons = verdict(True, [obj("mug", "target", True), obj("wine bottle (added obstacle)", "added obstacle", True)])
    assert not ok and reasons == ["target fallen: mug", "object fallen: wine bottle (added obstacle)"]
    assert verdict(False, [obj("pot", "target", False)]) == (False, ["LIBERO goal not reached"])


def test_summary_adds_upright_and_door_counts():
    rows = [
        {"task": "t09", "raw_goal_success": True, "success_upright": True, "scene_collision_count": 2,
         "added_obstacle_collision_count": 0, "door_drawer_push_count": 2, "metric_version": "scene-contact-v3"},
        {"task": "t09", "raw_goal_success": True, "success_upright": False, "scene_collision_count": 0,
         "added_obstacle_collision_count": 0, "door_drawer_push_count": 0, "metric_version": "scene-contact-v3"},
        {"task": "t09", "raw_goal_success": True, "success_upright": True, "scene_collision_count": 0,
         "added_obstacle_collision_count": 0, "door_drawer_push_count": 0, "metric_version": "scene-contact-v3"},
    ]
    suite = summarize_suite(rows)
    assert suite["metric_version"] == "scene-contact-v3"
    s = suite["suite"]
    assert s["success_count"] == 3 and s["success_upright_count"] == 2 and s["door_drawer_push_count"] == 2
    assert s["collision_free_upright_success_count"] == 1
    assert s["collision_free_upright_success_count_doors_allowed"] == 2
