# Grasp-attempt records

`scripts/record_grasp_attempts.py` turns recorded simulator NPZ captures into one JSON record per episode. Each record contains the requested and planned low/center/high grasp, the controller's candidate target when available, capture hash, episode and checkpoint identifiers, planning rejection, closure, interruption, lift proxy, post-transport obstruction heuristic and task result. Object class is explicitly assumed for the original cube scene. Unknown values stay null. Planning rejection before grasp and rejection after a grasp candidate are distinct; neither is automatically a failed grasp.

The lift proxy uses privileged simulator object positions and bilateral contact at any point during the window; it does not prove sustained holding. The obstruction check is a controller heuristic, not verified retention. Task success is the simulator scorer. These records are offline evidence, not a reward signal connected to online learning. This script supports at most one candidate per capture and rejects duplicates and mismatched requested/planned candidates. It does not infer an unobserved object position or an outcome after interruption.

Example, from the repository root using the environment described in `phase3-grasp-bandit-study.md`:

```sh
python scripts/record_grasp_attempts.py --output outputs/attempt-records.json datasets/local-rollouts/borges-1030-*.npz
```

`reports/phase3-grasp-study/attempt-records.json` contains records derived from the six existing 1030/1031 candidate captures. All six satisfy the lift proxy; five completed the task. This small development sample contains no verified missed-lift examples and is not a general success estimate. Capture paths refer to local files; the large archives remain outside Git. No new simulation was run to generate these records.
