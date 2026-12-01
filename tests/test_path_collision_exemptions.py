"""Cube contact must not hide collisions with the rest of the arm."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import phase2_planner as planner


def fake_robot(monkeypatch, robot_body):
    model = SimpleNamespace(nbody=5, body_parentid=[0, 0, 1, 1, 0],
                            jnt_bodyid=[1], geom_bodyid=[4, robot_body],
                            joint=lambda name: SimpleNamespace(id=0))
    contact = SimpleNamespace(geom1=0, geom2=1, dist=-.01)
    monkeypatch.setattr(planner.mujoco, 'MjData', lambda m: SimpleNamespace(qpos=np.zeros(5), contact=[contact]))
    monkeypatch.setattr(planner.mujoco, 'mj_forward', lambda *args: None)
    monkeypatch.setattr(planner.mujoco, 'mj_name2id', lambda m, t, n: {'gripper': 2, 'moving_jaw_so101_v1': 3}.get(n, -1))
    monkeypatch.setattr(planner.mujoco, 'mj_id2name', lambda m, t, i: str(i))
    return SimpleNamespace(model=model, data=SimpleNamespace(qpos=np.zeros(5)), arm_qadr=np.arange(5), cube_id=4)


def test_cube_contact_only_exempts_jaws(monkeypatch):
    upper_arm = fake_robot(monkeypatch, 1)
    assert planner.inspect_path(upper_arm, np.zeros(5), np.zeros(5), allow_cube_contact=True)['first_penetration'] is not None
    jaw = fake_robot(monkeypatch, 2)
    assert planner.inspect_path(jaw, np.zeros(5), np.zeros(5), allow_cube_contact=True)['first_penetration'] is None
    assert planner.inspect_path(jaw, np.zeros(5), np.zeros(5), allow_cube_contact=False)['first_penetration'] is not None


def test_empty_or_invalid_path_never_passes(monkeypatch):
    robot = fake_robot(monkeypatch, 1)
    for samples in (0, 1, -1):
        with pytest.raises(ValueError):
            planner.inspect_path(robot, np.zeros(5), np.zeros(5), samples=samples)
    with pytest.raises(ValueError):
        planner.inspect_path(robot, np.full(5, np.nan), np.zeros(5))
