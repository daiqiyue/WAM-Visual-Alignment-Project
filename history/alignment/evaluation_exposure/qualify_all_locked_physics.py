"""Check official physical initialization for every locked candidate, without a policy."""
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


def read(path):
    return json.loads(path.read_text())


def identity(row):
    return row['category'], row['task_index'], row.get('official_id'), row['init_state_id']


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    shard = int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert 0 <= shard < 4
    manifest = read(OUTPUT)
    state_proof = read(OUT / 'heldout_candidate_state_readback.json')
    assert state_proof['candidate_manifest_sha256'] == sha(OUTPUT)
    install_path = OUT / 'heldout_assets_install_CPU_7186331.json'
    install = read(install_path)
    assert install['status'] == 'all_locked_scene_closure_entries_verified' and install['existing_assets_replaced'] == 0
    old_path = OUT / 'heldout_resets_CPU_7186256.json'
    old = read(old_path)
    assert old['manifest_sha256'] == sha(OUTPUT)
    reusable = {identity(row): row for row in old['cases'] if row['repeated_reset_exact']}
    assert len(reusable) == 5
    all_cases = manifest['clean'] + manifest['ood']
    assert len(all_cases) == 160 and len(set(map(identity, all_cases))) == 160
    cases = all_cases[40 * shard:40 * (shard + 1)]

    vendor = ROOT / 'alignment/vendor/LIBERO-plus'
    sys.path.insert(0, str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)

    class NoisePhysicsOnly(env_wrapper.ControlEnv):
        # Official noise is applied to rendered pixels after physics. For this
        # no-camera check call the same underlying simulator step directly.
        def step(self, action):
            return self.env.step(action)

    job = os.environ['SLURM_JOB_ID']
    output = OUT / f'heldout_all_physics_{job}.json'
    assert not output.exists()
    report = dict(utc=now(), status='running', shard=shard, CPU_job=job,
                  manifest_sha256=sha(OUTPUT), asset_install_sha256=sha(install_path),
                  representative_proof_sha256=sha(old_path), cases=[], policy_rollouts=0, rendered_RGB=0)
    write(output, report)
    for row in cases:
        key = identity(row)
        bddl, state_path = Path(row['bddl']), Path(row['state_path'])
        assert sha(bddl) == row['bddl_sha256'] and sha(state_path) == row['state_file_sha256']
        states = state_rows(state_path, row.get('state_resolution') == 'variant_layout')
        state = states[row['init_state_id']]
        assert digest(state.tolist()) == row['state_row_sha256']
        raw = np.asarray(state, dtype=np.float64)
        record = dict(category=key[0], task_index=key[1], official_id=key[2], init_state_id=key[3],
                      raw_sha256=digest_array(raw), reused_exact_prior_evidence=key in reusable)
        try:
            if key in reusable:
                assert reusable[key]['raw_sha256'] == record['raw_sha256']
                first = reusable[key]['result']
            else:
                path = bddl.with_name(row['name'] + '.bddl') if 'name' in row else bddl
                env_type = NoisePhysicsOnly if row['category'] == 'Sensor Noise' else env_wrapper.ControlEnv
                first = reset_case(env_type, path, raw)
                second = reset_case(env_type, path, raw)
                assert first == second, (first, second)
            record.update(repeated_reset_exact=True, physical_reset=first)
        except Exception:
            record.update(repeated_reset_exact=False, error=traceback.format_exc())
        report['cases'].append(record)
        write(output, report)
        print(json.dumps({k: record[k] for k in ('category', 'official_id', 'repeated_reset_exact')}), flush=True)
    report.update(status='checked_full_physical_shard', passed=sum(row['repeated_reset_exact'] for row in report['cases']),
                  finished_utc=now())
    write(output, report)


if __name__ == '__main__':
    main()
