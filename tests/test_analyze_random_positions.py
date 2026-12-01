import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_random_positions import analyze


def trial(episode, success):
    return {'episode': episode, 'seed': 3, 'start_xy': [.2, .1], 'scenario': 'cube',
            'checkpoint_sha256': 'abc', 'horizon_s': 25, 'task_success': success}


def test_paired_counts_and_statistics():
    r = analyze([trial(1, False), trial(2, True)], [trial(1, True), trial(2, True)])
    assert r['paired_counts']['recovery_only'] == 1
    assert r['paired_counts']['both_success'] == 1
    assert r['difference_percentage_points'] == 50
    assert r['mcnemar_exact_two_sided_p'] == 1


def test_refuses_unmatched_or_duplicate():
    a, b = trial(1, False), trial(1, True)
    b['start_xy'] = [.1, .2]
    with pytest.raises(ValueError, match='position|start_xy'):
        analyze([a], [b])
    with pytest.raises(ValueError, match='duplicate'):
        analyze([a, a], [a, a])
