#!/usr/bin/env bash
# Run from a local tmux session. Any failed stage stops its dependents.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
run=results/training/submission
raw=results/raw/submission
analysis=results/summaries/submission
ev=project_evidence
exec > >(tee -a "$ev/training_logs/production.log") 2>&1
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
if [[ ! -e "$run/configuration.json" ]]; then
    mkdir -p "$ev/model_information"
    git rev-parse HEAD > "$ev/model_information/revision.txt"
    tar czf "$ev/model_information/source-at-launch.tar.gz" --exclude=__pycache__ main.py traffic_control configs scripts tests requirements.txt intersection
    "$py" -c 'from importlib.metadata import distributions; print("\n".join(sorted(d.name+"=="+d.version for d in distributions())))' > "$ev/model_information/packages.txt"
    args=()
else
    args=(--resume)
fi
# Refresh the catalog during long runs. This uses only local artifact metadata.
(while sleep 60; do "$py" scripts/evidence_index.py; done) &
catalog_pid=$!
trap 'kill "$catalog_pid" 2>/dev/null || true' EXIT
if [[ ! -e "$run/selection.json" ]] || ! "$py" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["status"]!="complete")' "$run/status.json"; then
    "$py" main.py train --device cpu --output "$run" --gui --gui-episodes 1,2,3,4,5,6,60,120 --delay-ms 20 --evidence "$ev" "${args[@]}" "$@"
fi
"$py" main.py compare --model "$run/best" --output "$raw"
"$py" scripts/release_check.py
"$py" main.py analyze --runs "$raw/runs.csv" --output "$analysis" --label 'Production • 60 held-out pairs'
"$py" main.py visualize --analysis "$analysis" --training "$run/episodes.csv" --output "$ev/graphs" --pdf
"$py" scripts/evidence_index.py
bundle=( "$raw"/inputs/testing/moderate-asymmetric/* )
for controller in fixed-time greedy-dqn; do
    model=()
    if [[ $controller == greedy-dqn ]]; then model=(--model "$run/best"); fi
    "$py" main.py demo --scenario "${bundle[0]}" "${model[@]}" --evidence "$ev" --frequency-s 1400
done
"$py" scripts/evidence_index.py
