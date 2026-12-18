"""Capture first observations on fixed nodes; no policy/model or rollout result."""
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import torch
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent


class CapturedWithoutPolicy(Exception):
    pass


def child(label, row):
    output = SHARED / 'assets/cosmos_visual_alignment/v42_startguard_diagnosis_20261116' / label / row['failed_first_case']
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    torch.zeros(1, device='cuda').add_(1)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(ROOT / 'phase1/vendor/LIBERO'))
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(output)
    from bind_egl_cuda import bind_egl_to_current_cuda
    bind_egl_to_current_cuda(output / 'binding')
    from run_diagnostic import rollout
    canonical = json.loads(Path(row['canonical_path']).read_text())

    class Capture:
        name = 'no_policy_start_capture'
        replan_steps = 8

        def action(self, current, seed):
            assert seed == 7
            state = np.load(output / 'initial_sim_state.npy', allow_pickle=False)
            h = lambda value: __import__('hashlib').sha256(np.asarray(value).tobytes()).hexdigest()
            actual = dict(image_sha256=h(current.image), wrist_sha256=h(current.wrist_image),
                          proprio_sha256=h(current.proprio), instruction=current.instruction,
                          post_warmup_simulator_state_sha256=h(state))
            for name, value in [('image', current.image), ('wrist', current.wrist_image), ('proprio', current.proprio)]:
                np.save(output / (name + '.npy'), value)
            try:
                from OpenGL import GL
                gl = {name: str(GL.glGetString(value)) for name, value in [('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION)]}
            except Exception:
                gl = {'unavailable': traceback.format_exc()}
            write(output / 'captured_start.json', dict(status='completed_observation_capture_not_policy',
                utc=now(), GPU_job=os.environ['SLURM_JOB_ID'], node=os.environ['SLURM_JOB_NODELIST'],
                case_id=row['failed_first_case'], expected=canonical, actual=actual,
                differing_fields=[key for key in canonical if canonical[key] != actual[key]], GL=gl,
                policy_model_loaded=False, policy_actions=0, policy_rollouts=0,
                ten_native_warmup_noops_only=True, raw_arrays_saved=True))
            raise CapturedWithoutPolicy('Expected stop after capturing first observation; no policy action generated')

    try:
        rollout(Capture(), canonical['instruction'], output, initialization_seed=7, init_state_id=7, record_video=True)
        raise AssertionError('Capture unexpectedly continued past first observation')
    except CapturedWithoutPolicy:
        metadata = json.loads((output / 'metadata.json').read_text())
        assert metadata['steps'] == 0 and metadata['success'] is None
        assert np.load(output / 'actions.npy').size == 0
        assert (output / 'captured_start.json').exists()
        # The native helper labels an intentional stop as failed; retain it and
        # explicitly distinguish this diagnostic from evaluated policy trials.
        write(output / 'diagnostic_scope.json', dict(expected_capture_stop=True,
              native_helper_metadata_is_not_policy_outcome=True, new_policy_rollouts=0))


def main():
    allocation()
    label = sys.argv[1]
    plan = json.loads((BASE / 'execution_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert label in plan['capture_nodes'] and os.environ['SLURM_JOB_NODELIST'] == plan['capture_nodes'][label]
    safe_storage.BASE = BASE
    safe_storage.storage_check(100_000_000)
    rows = json.loads((BASE / 'diagnosis.json').read_text())['records']
    context = multiprocessing.get_context('spawn')
    for row in rows:
        process = context.Process(target=child, args=(label, row))
        process.start()
        process.join(600)
        if process.is_alive():
            write(BASE / f'capture_{label}_running_child.json', dict(pid=process.pid, case=row['failed_first_case'],
                  note='Still live after observation wait; do not restart it'))
            process.join()
        assert process.exitcode == 0, (row['failed_first_case'], process.exitcode)
    write(BASE / f'capture_{label}_completed.json', dict(status='completed_no_policy_start_capture', utc=now(),
          GPU_job=os.environ['SLURM_JOB_ID'], cases=2, policy_actions=0, policy_rollouts=0))


if __name__ == '__main__':
    main()
