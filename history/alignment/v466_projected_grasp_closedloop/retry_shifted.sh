#!/bin/bash
# This retry is limited to the documented zero-action reset failure 7251858.
set -euo pipefail

root=alignment/v466_projected_grasp_closedloop
ledger="$root/submission.tsv"
exec 9>"$root/submit.lock"
flock -n 9 || exit 0
if rg -q '^measure_retry[[:space:]]+shifted_region[[:space:]]+' "$ledger"; then
    exit 0
fi
[[ $(sacct -X -Pn -j 7251858 --format=State,ExitCode) == 'FAILED|1:0' ]]
python3 - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) / 'development' / 'shifted_region'
status = json.loads((root / 'shard0' / 'GPU_7251858' / 'status.json').read_text())
assert status['status'] == 'infrastructure_error' and status['phase'] == 'reset' and status['results'] == []
assert 'Canonical renderer reset mismatch' in status['error']
assert not list(root.glob('private_rollouts/rollouts/*/*/actions.npy'))
PY
cap=$(sacctmgr -n -P show qos coe-ice format=MaxSubmitJobsPU)
used=$(squeue -u "$USER" -h -O QOS:24 | awk '$1=="coe-ice"{n++} END{print n+0}')
if [[ "$used" -ge "$cap" ]]; then
    printf 'PACE jobs %s/%s, waiting to retry the zero-action reset failure.\n' "$used" "$cap"
    exit 0
fi
node=compute-node
job=$(sbatch --parsable --job-name=cosmos-grasp-region-shifted-retry --nodelist="$node" "$root/GPU.sbatch" shifted_region)
printf 'measure_retry\tshifted_region\t%s\t%s\n' "${job%%;*}" "$node" | tee -a "$ledger"
