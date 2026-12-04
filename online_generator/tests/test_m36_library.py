"""覆盖真实 Roban 动作数据契约，以及完整步事件驱动的平滑时间匹配。"""

from dataclasses import replace

import numpy as np
import pytest

from roban_motion.gait import SwingEvent
from roban_motion.m36_library import (DEFAULT_LIBRARY, MotionLibrary, PhaseAlignmentError,
                                      align_motion, contact_events, phase_time_map, schedule_arrays)
from roban_motion.robot import RobanModel


def test_phase_mapping_matches_events_and_has_continuous_derivatives():
    original = (SwingEvent("left", .28, .82, 0), SwingEvent("right", 1.18, 1.68, 1))
    target = (SwingEvent("left", .36, .98, 0), SwingEvent("right", 1.34, 1.82, 1))
    source_time = np.arange(101)*.02
    target_time = np.linspace(0., 2., 40001)
    actual = phase_time_map(source_time, original, target_time, target)
    target_knots = [0., .36, .98, 1.34, 1.82, 2.]
    indices = np.round(np.asarray(target_knots)*20000).astype(int)
    np.testing.assert_allclose(actual[indices], [0., .28, .82, 1.18, 1.68, 2.], atol=1e-14)
    assert np.all(np.diff(actual) > 0)
    step = target_time[1]-target_time[0]
    middle = indices[1:-1]
    left_speed = (actual[middle]-actual[middle-1])/step
    right_speed = (actual[middle+1]-actual[middle])/step
    np.testing.assert_allclose(left_speed, right_speed, atol=2e-6, rtol=0)
    def acceleration(offset):
        return (actual[middle+2*offset]-2*actual[middle+offset]+actual[middle])/(step*offset)**2

    left_acceleration = 2*acceleration(-1)-acceleration(-2)
    right_acceleration = 2*acceleration(1)-acceleration(2)
    np.testing.assert_allclose(left_acceleration, right_acceleration, atol=1e-3, rtol=0)


def test_mismatched_phase_sequence_is_explicit():
    time = np.arange(101)*.02
    events = (SwingEvent("left", .40, 1.20, 0),)
    with pytest.raises(PhaseAlignmentError, match="phase_alignment_failed"):
        phase_time_map(time, events, time, (replace(events[0], foot_id="right"),))
    contacts, weights = schedule_arrays(time, events)
    assert contact_events(time, contacts) == events
    assert np.all(weights[~contacts] == 0)
    contacts[50, 1] = False
    with pytest.raises(PhaseAlignmentError, match="无可靠支撑"):
        contact_events(time, contacts)


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "dataset_manifest.json").is_file(), reason="未挂载 PMT 动作库")
def test_library_reads_real_named_fk_motion_and_keeps_contact_events():
    robot = RobanModel()
    library = MotionLibrary(robot)
    clip = library.load("forward_012")
    assert len(clip.events) == 4 and clip.events[0].foot_id == "left"
    assert clip.metadata["contact_origin"] == "library_planned_labels"
    assert clip.metadata["category"] == "forward_walking"
    assert np.all((clip.phase >= 0) & (clip.phase < 1))
    assert clip.metadata["source_fk_foot_error_m"] < 2e-5
    assert clip.metadata["joint_margin_min_rad"] > 0
    np.testing.assert_array_equal(align_motion(clip, clip.time, clip.events, robot).joint_position, clip.joint_position)
    selector = library.select("in_place_turning", yaw_rate=-.08, event_count=4, first_swing="left")
    assert selector.metadata["yaw_rate"] < 0
    assert selector.metadata["category"] == "in_place_turning"
