"""Build auditable grasp-attempt records from saved simulator captures (offline only)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_grasp_outcomes import extract


def make_record(meta, time, xyz, contacts, digest):
    events = meta.get('recovery_events', [])
    candidates = [e for e in events if e.get('state') == 'grasp_candidate']
    if len(candidates) > 1:
        raise ValueError('multiple grasp candidates in one capture are not supported')
    candidate = candidates[0] if candidates else None
    requested = meta.get('grasp_candidate')
    if requested is not None and requested not in ('low', 'center', 'high'):
        raise ValueError('unknown grasp candidate')
    if candidate and requested is not None and candidate.get('candidate') != requested:
        raise ValueError('requested and executed candidates differ')
    abort = next((e.get('reason') for e in events if e.get('state') == 'aborted'), None)
    planning_failure = isinstance(abort, str) and (abort.startswith('no IK solution') or abort.startswith('sampled path collision'))
    closed = any(e.get('state') == 'closing' for e in events)
    interrupted = bool(meta.get('viewer_closed'))
    lift = extract(meta, time, xyz, contacts)
    result = meta.get('result') or {}
    checks = {e.get('reason'): e.get('plausible') for e in events if e.get('state') == 'gripper_check'}
    return {
        'capture_sha256': digest, 'seed': meta.get('seed'), 'episode': meta.get('episode'),
        'scenario': meta.get('scenario'), 'checkpoint_sha256': meta.get('checkpoint_sha256'),
        'context': {'observed_target_xyz_m': candidate.get('target_xyz_m') if candidate else None,
                    'object_class': 'red_cube_assumed' if meta.get('scenario') == 'cube' else None},
        'candidate': {'requested': requested, 'planned': candidate.get('candidate') if candidate else None},
        'outcome': {'planning': ('rejected_after_candidate' if candidate else 'rejected_before_candidate')
                    if planning_failure else 'candidate_accepted' if candidate else 'unknown',
                    'gripper_closed': closed, 'interrupted': interrupted, 'abort_reason': abort,
                    'lift_proxy': lift, 'post_transport_obstruction_plausible': checks.get('after_transport'),
                    'task_success': result.get('task_success') if not interrupted else None},
        'provenance': {'target': 'controller observation and planned target',
                       'lift_proxy': 'privileged simulator positions and contacts; offline only',
                       'task_success': 'simulator task scorer',
                       'obstruction': 'controller heuristic; not verified retention'},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('captures', nargs='+', type=Path)
    args = parser.parse_args()
    records = []
    for path in args.captures:
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data['metadata'].item())
            record = make_record(meta, data['time'], data['cube_xyz'], data['bilateral_contact'], digest)
        record['source'] = str(path)
        records.append(record)
    if len({r['capture_sha256'] for r in records}) != len(records):
        parser.error('duplicate capture detected')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {len(records)} records to {args.output}')


if __name__ == '__main__':
    main()
