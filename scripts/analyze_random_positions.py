"""Audit matched ACT/recovery results; no claims about unseen seeds or memory."""
import argparse
import json
import math
from pathlib import Path


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z*z/n
    mid = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [max(0., mid-half), min(1., mid+half)]


def analyze(baseline, recovery):
    if not baseline or len(baseline) != len(recovery):
        raise ValueError('incomplete or unmatched batches')
    counts = {'both_success': 0, 'baseline_only': 0, 'recovery_only': 0, 'both_fail': 0}
    seen = set()
    for a, b in zip(baseline, recovery):
        key = (a.get('seed'), a.get('episode'))
        if key in seen or key != (b.get('seed'), b.get('episode')):
            raise ValueError('duplicate or mismatched trial identifiers')
        seen.add(key)
        for field in ('start_xy', 'scenario', 'checkpoint_sha256', 'horizon_s'):
            if a.get(field) is None or a.get(field) != b.get(field):
                raise ValueError(f'paired {field} mismatch')
        if type(a.get('task_success')) is not bool or type(b.get('task_success')) is not bool:
            raise ValueError('unscored trial')
        pair = (a['task_success'], b['task_success'])
        counts[{(True,True):'both_success',(True,False):'baseline_only',
                (False,True):'recovery_only',(False,False):'both_fail'}[pair]] += 1
    n = len(baseline)
    a = counts['both_success'] + counts['baseline_only']
    b = counts['both_success'] + counts['recovery_only']
    discordant = counts['baseline_only'] + counts['recovery_only']
    lo = min(counts['baseline_only'], counts['recovery_only'])
    p = min(1., 2 * sum(math.comb(discordant, i) for i in range(lo+1)) / 2**discordant) if discordant else 1.
    return {'n': n, 'paired_counts': counts,
            'baseline': {'successes': a, 'rate': a/n, 'wilson_95': wilson(a,n)},
            'recovery': {'successes': b, 'rate': b/n, 'wilson_95': wilson(b,n)},
            'difference_percentage_points': 100*(b-a)/n,
            'mcnemar_exact_two_sided_p': p,
            'scope': 'Exploratory matched simulator trials; order not randomized. Does not isolate memory or establish external validity.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('recovery', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.baseline.read_text()), json.loads(args.recovery.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
