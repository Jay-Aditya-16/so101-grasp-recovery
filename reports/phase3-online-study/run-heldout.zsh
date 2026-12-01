#!/bin/zsh
set -eu
cd /Users/jayaditya/so101-recovery
export PYTHONPATH=/private/tmp/so101-lerobot-public061
export HF_HOME=/private/tmp/so101-dataset-validation
export HF_HUB_OFFLINE=1
runner=/Users/jayaditya/so101-lerobot-juxi/.venv/bin/mjpython
out=outputs/phase3-online-study
for mode in random fixed bandit; do
  result="$out/heldout-v2-$mode.json"
  if [[ -e "$result" ]]; then print -u2 "Refusing to overwrite $result"; exit 1; fi
  extra=(--grasp-selection "$mode")
  if [[ "$mode" == bandit ]]; then extra+=(--grasp-memory "$out/training-1030.json" --grasp-frozen); fi
  "$runner" scripts/live_act_eval.py --tutorial ../so101-physicalai-tutorial --checkpoint checkpoints/single-cube-020000.VdbmMp/pretrained_model --seed 1200 --episodes 20 --seconds 25 --recovery --recover-unknown-empty --recover-unknown-stationary --experimental-cone-ik --capture-dir datasets/local-rollouts/phase3-heldout-v2 --results "$result" "${extra[@]}" > "$out/heldout-v2-$mode.log" 2>&1
  /usr/bin/python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert len(r)==20 and all(x.get("interrupted") is not True for x in r), "incomplete batch"' "$result"
done
"$runner" scripts/evaluate_grasp_selection.py --fixed "$out/heldout-v2-fixed.json" --random "$out/heldout-v2-random.json" --bandit "$out/heldout-v2-bandit.json" --memory "$out/training-1030.json" --output "$out/heldout-v2-analysis.json" > "$out/heldout-v2-analysis.log" 2>&1
