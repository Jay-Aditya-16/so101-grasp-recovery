"""Validate and compare matched fixed/random/frozen-bandit simulated trials."""
import argparse
import hashlib
import json
from pathlib import Path
from analyze_random_positions import wilson
from grasp_bandit import GraspBandit

MODES = ('fixed', 'random', 'bandit')


def evaluate(groups, memory_path):
    memory_path = Path(memory_path)
    if not memory_path.is_file():
        raise ValueError('frozen memory missing')
    memory = GraspBandit(memory_path, ('low', 'center', 'high'), frozen=True)
    if not memory.records or any(type(r.get('seed')) is not int for r in memory.records):
        raise ValueError('training seed provenance missing')
    training_seeds = {r['seed'] for r in memory.records}
    digest = hashlib.sha256(memory_path.read_bytes()).hexdigest()
    if set(groups) != set(MODES) or not all(groups[m] for m in MODES):
        raise ValueError('all three nonempty conditions required')
    indexed = {}
    for mode in MODES:
        indexed[mode] = {}
        for row in groups[mode]:
            key = (row.get('seed'), row.get('episode'))
            if type(key[0]) is not int or type(key[1]) is not int or key in indexed[mode]:
                raise ValueError('invalid or duplicate trial key')
            if key[0] in training_seeds:
                raise ValueError('evaluation seed overlaps training memory')
            if not row.get('interrupted') and row.get('grasp_selection') != mode:
                raise ValueError('selection mode mismatch')
            if mode == 'bandit' and not row.get('interrupted') and (row.get('grasp_frozen') is not True or row.get('grasp_memory_sha256_before') != digest or row.get('grasp_memory_sha256_after') != digest):
                raise ValueError('frozen memory mismatch')
            indexed[mode][key] = row
    keys = set(indexed['fixed'])
    if any(set(indexed[m]) != keys for m in MODES):
        raise ValueError('missing paired trial')
    complete, censored = [], []
    for key in sorted(keys):
        rows = [indexed[m][key] for m in MODES]
        for field in ('scenario', 'checkpoint_sha256', 'horizon_s', 'start_xy'):
            if rows[0].get(field) is None or any(r.get(field) != rows[0][field] for r in rows[1:]):
                raise ValueError(f'mismatched {field}')
        if any(type(r.get('task_success')) is not bool or r.get('interrupted') for r in rows):
            censored.append(list(key))
        else:
            complete.append(rows)
    summary = {}
    for i, mode in enumerate(MODES):
        n = len(complete)
        success = sum(r[i]['task_success'] for r in complete)
        selected = sum(any(e.get('state') == 'grasp_selection' for e in r[i].get('recovery_events', [])) for r in complete)
        summary[mode] = {'successes': success, 'completed_matched': n, 'rate': success/n if n else None,
                         'wilson_95': wilson(success,n) if n else None, 'selection_events': selected}
    return {'planned_or_recorded_pairs': len(keys), 'censored_pairs': censored, 'conditions': summary,
            'training_seeds': sorted(training_seeds), 'frozen_memory_sha256': digest,
            'limitations': 'Common complete cases only; report censored cases. Grouped order, one cube, small sample; simulator task outcome is not grasp retention.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for mode in MODES: p.add_argument('--'+mode, type=Path, required=True)
    p.add_argument('--memory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); groups={m:json.loads(getattr(a,m).read_text()) for m in MODES}
    r=evaluate(groups,a.memory);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))

if __name__ == '__main__': main()
