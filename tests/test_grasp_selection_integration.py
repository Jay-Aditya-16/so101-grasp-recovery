import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import phase2_controller as module


def setup(monkeypatch, feasible_heights):
    common, ik, robot_module = ModuleType('common'), ModuleType('common.ik'), ModuleType('common.robot')
    robot_module.ARM_JOINTS, robot_module.SITE, robot_module.DOWN = [], 'site', np.array([0.,0.,-1.])
    ik.solve_ik = lambda m, d, site, target, direction, joints: (np.array([target[2],0,0,0,0]), 0.)
    monkeypatch.setitem(sys.modules, 'common', common)
    monkeypatch.setitem(sys.modules, 'common.ik', ik)
    monkeypatch.setitem(sys.modules, 'common.robot', robot_module)
    monkeypatch.setattr(module.mujoco, 'MjData', lambda m: SimpleNamespace(qpos=np.zeros(5)))
    monkeypatch.setattr(module, 'check_pose', lambda robot, q, target, min_direction_dot: {
        'valid': round(float(q[0]),3) in feasible_heights, 'site_xyz_m': target.tolist(),
        'position_error_m': 0., 'downward_axis_dot': 1.})
    monkeypatch.setattr(module, 'inspect_path', lambda *a, **k: {'first_penetration': None})
    return SimpleNamespace(q_arm=np.zeros(5), arm_qadr=np.arange(5),
        model=SimpleNamespace(key_qpos=np.zeros((1,5))), data=SimpleNamespace(qpos=np.zeros(5), time=1.))


def test_bandit_receives_only_screened_candidates(monkeypatch):
    robot = setup(monkeypatch, {.015, .025})
    calls = []
    memory = SimpleNamespace(rank=lambda pose, names: (calls.append((pose,names)) or (['high','low'], {})))
    c = module.RecoveryController(robot, grasp_selection='bandit', grasp_memory=memory)
    c.xy = np.array([.2,-.03]); moves=[]
    c.move = lambda *args, **kwargs: moves.append(args)
    c.select_grasp()
    assert calls[0][1] == ['low','high']
    assert c.grasp_candidate == 'high'
    assert moves[0][0][0] == .025
    assert c.grasp_selection_record['feasible'] == ['low','high']


def test_no_feasible_candidate_abstains(monkeypatch):
    robot = setup(monkeypatch, set())
    c = module.RecoveryController(robot, grasp_selection='random')
    c.xy = np.array([.2,-.03]); c.select_grasp()
    assert c.state == 'aborted'
    assert c.grasp_selection_record is None


def test_random_never_selects_rejected_candidate(monkeypatch):
    robot = setup(monkeypatch, {.02})
    c = module.RecoveryController(robot, grasp_selection='random')
    c.xy = np.array([.2,-.03]); c.move = lambda *a, **k: None
    c.select_grasp()
    assert c.grasp_candidate == 'center'


def test_simulator_reward_censors_interrupted_and_incomplete_trials():
    from grasp_bandit import simulator_task_reward
    selection = {'candidate': 'low'}
    lifted = [{'state': 'gripper_check', 'reason': 'after_lift'}]
    assert simulator_task_reward(selection, lifted, 'moving', None) is None
    assert simulator_task_reward(selection, [], 'aborted', {'task_success': False}) is None
    assert simulator_task_reward(selection, lifted, 'moving', {'task_success': False}) is None
    assert simulator_task_reward(selection, lifted, 'aborted', {'task_success': False}) == 0
    assert simulator_task_reward(selection, lifted, 'done', {'task_success': True}) == 1


def test_memory_stores_training_seed_and_rejects_invalid(tmp_path):
    from grasp_bandit import GraspBandit
    memory = GraspBandit(tmp_path / 'memory.json', ('low','center','high'))
    memory.update('one', 'cube', 'low', 1, verified=True, evidence='sim', seed=42)
    assert memory.records[0]['seed'] == 42
    with pytest.raises(ValueError, match='seed'):
        memory.update('two', 'cube', 'low', 1, verified=True, evidence='sim', seed=True)
    assert len(memory.records) == 1


def test_result_checkpoint_preserves_interruption(tmp_path):
    import json
    from live_act_eval import write_results
    path = tmp_path / 'results.json'
    rows = [{'task_success': True}, {'task_success': None, 'interrupted': True}]
    write_results(path, rows)
    assert json.loads(path.read_text()) == rows


def test_candidate_screen_includes_fixed_controller_ik_fallback(monkeypatch):
    robot = setup(monkeypatch, set())
    ik = sys.modules['common.ik']
    ik.solve_ik = lambda m, d, site, target, direction, joints: (np.array([target[2], int(direction is None), 0, 0, 0]), 0.)
    monkeypatch.setattr(module, 'check_pose', lambda robot, q, target, min_direction_dot: {
        'valid': q[0] == .025 and q[1] == 1 and min_direction_dot == .90,
        'site_xyz_m': target.tolist(), 'position_error_m': 0., 'downward_axis_dot': .95})
    c = module.RecoveryController(robot, grasp_selection='random')
    c.xy = np.array([.2,-.03]); c.move = lambda *a, **k: None
    c.select_grasp()
    assert c.grasp_candidate == 'high'
    assert c.grasp_selection_record['feasible'] == ['high']
