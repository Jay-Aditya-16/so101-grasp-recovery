# Phase III audit and existing-data ablation

## Collision check correction

`inspect_path(..., allow_cube_contact=True)` previously discarded *all* contacts involving the cube, including penetration between the cube and a non-jaw arm link. It now exempts only contacts between the cube and the two named jaw bodies; invalid endpoints and fewer than two samples are rejected. Regression tests use synthetic contacts to verify that upper-arm/cube penetration is reported even when jaw/cube contact is permitted. The names were checked against the local SO-101 MuJoCo model. This remains a discrete kinematic check: it does not track the carried cube's swept volume, contact forces, torques, dynamic slip, or real-world clearances. It is not authorization to operate hardware.

The 20-pose recovery results in `reports/random-positions-20261128/` were generated **before** this change. They are historical results and cannot establish performance of the corrected collision check. Rerun on a fresh, predeclared set with saved trajectories and randomized condition order before using an updated success-rate claim.

## Existing-data ablation

`scripts/analyze_random_positions.py` validates matching seed/episode, starting position, checkpoint, horizon and scenario before computing paired outcomes. The full output is `reports/random-positions-20261128/paired-analysis.json`.

| Pair outcome | Count of 20 |
| --- | ---: |
| Both complete | 1 |
| Only ACT completes | 0 |
| Only recovery completes | 17 |
| Neither completes | 2 |

ACT: 1/20, Wilson 95% interval 0.9%–23.6%; recovery: 18/20, Wilson 95% interval 69.9%–97.2%. These are individual binomial intervals, not an interval on the paired difference. The exact two-sided McNemar p-value is about 0.0000153 under its paired-test assumptions. The order was fixed, the scene and object were fixed, and the study was exploratory; p-values do not establish generalization. The result compares entire controller configurations, not the effects of memory, verifier, IK fallback or depth individually. The verifier was shadow-only and no grasp-bandit selection was enabled. Retry-only was interrupted after two episodes and is not a valid 20-trial baseline. Raw trajectories were not saved for this batch.

## Phase III completion status

The grasp bandit still replays privileged simulator labels offline. There is no demonstrated live bandit-selected grasp, reliable observation-based success reward, or matched held-out comparison among fixed, random-feasible and learned choices. Existing verifier holdout cases lack negatives. More independent missed-grasp and lost-object examples are needed, followed by candidate feasibility validation and a held-out, matched learning evaluation with explicit abstentions, collision checks and compute/latency reporting. The provided hardware outcomes do not establish online memory learning. Do not describe Phase III as complete on this evidence.

BORGES is a related [exploratory grasping method](https://proceedings.mlr.press/v155/danielczuk21a.html) that relies on pose recognition, feasible grasps, outcome identification and pose transitions; our offline Beta memory does not implement the full method. Multimodal failure detection and occlusion are discussed in [failure handling with vision and proprioception](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2021.570507/full). Neither source verifies our controller.

## Lift-proxy timing correction

The offline grasp extractor had included the transition *after* the `after_lift` observation when searching for bilateral contact. Contact occurring only in that later transition could produce a false positive. It now stops before that transition, and a regression test covers the boundary. Re-extracting the six original 1030/1031 grasp captures leaves all six stored lift labels unchanged. Other derived historical labels were not revalidated by that check. The proxy still permits lift and contact at different times within its window and is not evidence of stable retention.
