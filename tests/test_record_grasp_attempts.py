import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from record_grasp_attempts import make_record

T = [0., 1., 2., 3.]
XYZ = np.array([[0, 0, .03], [0, 0, .03], [0, 0, .09], [0, 0, .09]])


def record(meta):
    return make_record(meta, T, XYZ, [False, True, False], 'test')


def test_completed_attempt_distinguishes_proxy_and_obstruction():
    meta = {'scenario': 'cube', 'grasp_candidate': 'center', 'result': {'task_success': True},
            'recovery_events': [{'state': 'grasp_candidate', 'candidate': 'center', 'target_xyz_m': [1, 2, .02]},
                                {'state': 'closing', 'time_s': 1.},
                                {'state': 'gripper_check', 'reason': 'after_lift', 'time_s': 2.},
                                {'state': 'gripper_check', 'reason': 'after_transport', 'plausible': False}]}
    row = record(meta)
    assert row['outcome']['lift_proxy']['label'] == 1
    assert row['outcome']['post_transport_obstruction_plausible'] is False
    assert row['outcome']['task_success'] is True
    assert row['context']['observed_target_xyz_m'] == [1, 2, .02]


def test_planning_rejection_and_interruption_are_not_grasp_failures():
    meta = {'grasp_candidate': 'low', 'viewer_closed': True, 'result': {'task_success': False},
            'recovery_events': [{'state': 'aborted', 'reason': 'no IK solution with validated pose'}]}
    row = record(meta)
    assert row['outcome']['planning'] == 'rejected_before_candidate'
    assert row['outcome']['lift_proxy']['label'] is None
    assert row['outcome']['task_success'] is None


def test_mismatched_candidate_rejected():
    with pytest.raises(ValueError, match='differ'):
        record({'grasp_candidate': 'low', 'recovery_events': [{'state': 'grasp_candidate', 'candidate': 'high'}]})
