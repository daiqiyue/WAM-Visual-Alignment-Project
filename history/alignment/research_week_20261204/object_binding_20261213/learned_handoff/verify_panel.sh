#!/bin/bash
# Run only after all four fixed continuation slots are complete.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../contact_deadline${PYTHONPATH:+:$PYTHONPATH}"
probes=(runs/probe_7736178 runs/probe_7736249 runs/probe_7736250
        runs/probe_7736251 runs/probe_7736252 runs/probe_7736472)
continuations=(runs/causal_7736283 runs/causal_7736395 runs/causal_7736397)
for job in "$@"; do
    [[ "$job" =~ ^[0-9]+$ ]]
    path="runs/causal_$job"
    if test -s "$path/results.jsonl"; then
        continuations+=("$path")
    fi
done
python3 -B analyze_causal.py --probes "${probes[@]}" --continue-runs "${continuations[@]}" --out report.json
python3 -B describe_results.py report.json closure_readback.json
python3 -B make_figure.py report.json learned_handoff.pdf
