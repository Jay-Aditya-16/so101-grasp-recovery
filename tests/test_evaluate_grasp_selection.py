import hashlib
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grasp_bandit import GraspBandit
from evaluate_grasp_selection import evaluate


def fixture(tmp_path):
    path=tmp_path/'memory.json'; m=GraspBandit(path,('low','center','high'))
    m.update('train','cube','low',1,verified=True,evidence='sim',seed=1)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    def row(mode):
        return {'seed':2,'episode':1,'start_xy':[.2,.1],'scenario':'cube','checkpoint_sha256':'hash','horizon_s':25,
                'task_success':True,'grasp_selection':mode,'grasp_frozen':mode=='bandit',
                'grasp_memory_sha256_before':digest,'grasp_memory_sha256_after':digest,'recovery_events':[]}
    return path,{mode:[row(mode)] for mode in ('fixed','random','bandit')}


def test_compares_frozen_heldout_trials(tmp_path):
    path,groups=fixture(tmp_path);result=evaluate(groups,path)
    assert result['conditions']['bandit']['successes']==1
    assert result['training_seeds']==[1]


def test_rejects_leakage_and_modified_memory(tmp_path):
    path,g=fixture(tmp_path)
    for rows in g.values(): rows[0]['seed']=1
    with pytest.raises(ValueError,match='overlaps'): evaluate(g,path)
    path,g=fixture(tmp_path / 'other');g['bandit'][0]['grasp_memory_sha256_after']='bad'
    with pytest.raises(ValueError,match='frozen'): evaluate(g,path)


def test_reports_unscored_pair(tmp_path):
    path,g=fixture(tmp_path);g['random'][0]['task_success']=None
    result=evaluate(g,path)
    assert result['censored_pairs']==[[2,1]]
    assert result['conditions']['fixed']['completed_matched']==0
