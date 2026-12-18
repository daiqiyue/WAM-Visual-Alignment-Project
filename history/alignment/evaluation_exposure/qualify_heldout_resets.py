"""Repeat representative physical resets on the locked candidate cases, with no policy."""
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from v33.common import digest, now, sha, write

from .heldout_candidates import OUTPUT, state_rows
from .inventory import OUT, ROOT
from .smoke_layout_reset import digest_array, reset_case


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    manifest = json.loads(OUTPUT.read_text())
    assert digest({k: v for k, v in manifest.items() if k != 'identity_sha256'}) == manifest['identity_sha256']
    readback = json.loads((OUT / 'heldout_candidate_state_readback.json').read_text())
    assert readback['candidate_manifest_sha256'] == sha(OUTPUT)
    vendor = ROOT / 'alignment/vendor/LIBERO-plus'
    sys.path.insert(0, str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
    selected = []
    for task_index, category in enumerate(sorted(manifest['category_counts'])):
        selected.append(next(row for row in manifest['ood'] if row['category'] == category and row['task_index'] == task_index))
    selected.append(next(row for row in manifest['clean'] if row['task_index'] == 9))
    reports = []
    for row in selected:
        bddl, state_path = Path(row['bddl']), Path(row['state_path'])
        assert sha(bddl) == row['bddl_sha256'] and sha(state_path) == row['state_file_sha256']
        states = state_rows(state_path, row.get('state_resolution') == 'variant_layout')
        state = states[row['init_state_id']]
        assert digest(state.tolist()) == row['state_row_sha256']
        virtual = bddl.with_name(row['name'] + '.bddl') if 'name' in row else bddl
        raw = np.asarray(state, dtype=np.float64)
        record = dict(task_index=row['task_index'], category=row['category'], official_id=row.get('official_id'),
                      init_state_id=row['init_state_id'], raw_sha256=digest_array(raw))
        try:
            first = reset_case(env_wrapper.ControlEnv, virtual, raw)
            second = reset_case(env_wrapper.ControlEnv, virtual, raw)
            assert first == second, (row['category'], row.get('official_id'), first, second)
            record.update(repeated_reset_exact=True, result=first)
        except Exception:
            record.update(repeated_reset_exact=False, error=traceback.format_exc())
        reports.append(record)
        print(json.dumps(reports[-1]), flush=True)
    job = os.environ['SLURM_JOB_ID']
    passed = sum(row['repeated_reset_exact'] for row in reports)
    write(OUT / f'heldout_resets_CPU_{job}.json', dict(utc=now(), CPU_job=job,
        status='finished_representative_reset_inventory', passed=passed, manifest_sha256=sha(OUTPUT),
        environment_source_sha256=sha(env_wrapper.__file__), cases=reports,
        scopes='One selected candidate per official disturbance category plus one clean; no render, no policy.',
        policy_actions=0, policy_rollouts=0, rendered_RGB=0))


if __name__ == '__main__':
    main()
