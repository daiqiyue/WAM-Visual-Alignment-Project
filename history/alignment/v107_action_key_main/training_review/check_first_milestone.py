"""Read actual first5000 state on CPU; never construct or execute a policy."""
import hashlib
import json
import os
from pathlib import Path
import torch

from v33.common import ROOT, now, sha, write
from v34.verify_training import same_values
from v92_checkpoint_io.checkpoint import decompress, stream_sha
from v107_action_key_main.common import BASE as MAIN, ASSETS, plan

BASE = Path(__file__).parent


def read(receipt):
    path = Path(receipt['path'])
    assert path.stat().st_size == receipt['bytes'] and sha(path) == receipt['sha256']
    with path.open('rb') as source:
        raw = decompress(source)
    assert raw.getbuffer().nbytes == receipt['uncompressed_bytes']
    assert stream_sha(raw) == receipt['uncompressed_sha256']
    result = torch.load(raw, map_location='cpu', weights_only=False)
    raw.close()
    return result


def parameter_fingerprint(parameters):
    h = hashlib.sha256()
    for name, value in parameters.items():
        h.update(name.encode())
        h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2)
    p = plan()
    jobs = json.loads((MAIN/'jobs.json').read_text())
    job = jobs['valid_execution_handles_by_arm']['none']['raw_job']
    out = ASSETS/'none'/('GPU_' + job)
    receipt_path = out/'checkpoint_05000_receipt.json'
    record = json.loads(receipt_path.read_text())
    assert record['step'] == 5000 and record['role'] == 'milestone'
    assert record['roundtrip'] == dict(passed=True, parameters_optimizer_RNG_exact=True, physical_actions_exact=True)
    state = read(record['receipt'])
    assert state['step'] == 5000 and state['plan_sha256'] == p['identity_sha256'] and state['sources'] == p['sources']
    assert state['exact_training_resume_available'] and state['optimizer'] is not None
    assert len(state['parameters']) == 336
    assert all(value.dtype == torch.float32 and bool(torch.isfinite(value).all()) for value in state['parameters'].values())
    assert parameter_fingerprint(state['parameters']) == record['parameter_sha256']
    names = [name for group in state['optimizer_parameter_names'] for name in group]
    assert len(names) == len(set(names)) == 336 and set(names) == set(state['parameters'])
    optimizer_steps = []
    for value in state['optimizer']['state'].values():
        assert value['exp_avg'].dtype == value['exp_avg_sq'].dtype == torch.float32
        assert bool(torch.isfinite(value['exp_avg']).all()) and bool(torch.isfinite(value['exp_avg_sq']).all())
        optimizer_steps.append(int(value['step']))
    assert optimizer_steps and min(optimizer_steps) == max(optimizer_steps) == 5000
    qualification = json.loads((ROOT/p['qualification_completed']).read_text())
    prefix = next(r['coverage'] for r in qualification['results'] if r['arm'] == 'none')
    updates = [json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines() if line]
    updates = [r for r in updates if r['step'] <= 5000]
    assert [r['step'] for r in updates] == list(range(17, 5001))
    windows = set(prefix['windows']) | {r['sample'] for r in updates}
    episodes = {int(value.split(':')[0].removeprefix('episode')) for value in windows}
    assert windows == set(state['coverage']['windows']) and episodes == set(state['coverage']['episodes'])
    assert len(windows) == state['coverage']['unique_windows'] == 4877
    assert len(episodes) == state['coverage']['unique_episodes'] == 308

    old_pointer_path = ROOT/'alignment/v99_native_relation_main/none_completed.json'
    old_pointer = json.loads(old_pointer_path.read_text())
    assert sha(old_pointer['result']) == old_pointer['sha256']
    old_result = json.loads(Path(old_pointer['result']).read_text())
    old_record = next(r for r in old_result['checkpoints'] if r['step'] == 5000)
    old = read(old_record['receipt'])
    same_parameters = same_values(state['parameters'], old['parameters'])
    same_optimizer = same_values(state['optimizer'], old['optimizer'])
    old_validation_path = Path(old_pointer['result']).parent/'validation_full_05000.json'
    old_validation = json.loads(old_validation_path.read_text())
    validation_path = out/'validation_full_05000.json'
    validation = json.loads(validation_path.read_text())
    signature = lambda v: [(r['index'], r['sample'], r['episode_index'], r['task_index']) for r in v['samples']]
    assert signature(validation) == signature(old_validation)
    same_action_points = [r['action_FM'] for r in validation['samples']] == [r['action_FM'] for r in old_validation['samples']]
    result = dict(utc=now(), status='completed_first5000_checkpoint_CPU_integrity_and_coverage_review',
        CPU_job=os.environ['SLURM_JOB_ID'], training_GPU_job=job, step=5000,
        science_plan_sha256=p['identity_sha256'], verifier_source_sha256=sha(__file__),
        actual_checkpoint=record, checkpoint_receipt_path=str(receipt_path), checkpoint_receipt_sha256=sha(receipt_path),
        compressed_and_uncompressed_SHA_verified=True, actual_trainable_tensors=336,
        all_saved_trainables_and_AdamW_moments_FP32_finite=True, optimizer_step_min=min(optimizer_steps),
        optimizer_step_max=max(optimizer_steps), actual_training_episodes=308, distinct_training_windows=4877,
        saved_coverage_matches_actual_main_log_plus_qualified16=True,
        validation=dict(path=str(validation_path), sha256=sha(validation_path), windows=validation['windows'],
                        episodes=validation['episodes'], action_FM=validation['mean_action_loss']),
        old_native_none5000_comparison=dict(parameters_exact=same_parameters, optimizer_exact=same_optimizer,
            all142_actionFM_values_exact=same_action_points, old_checkpoint=old_record['receipt'],
            old_validation=str(old_validation_path), old_validation_sha256=sha(old_validation_path),
            inference='This is the same deterministic baseline prefix if parameters match, not a new method or an independent training seed. Old rollout scores are not relabeled or pooled; the current run still proceeds to its locked20000budget and validation selection.'),
        new_training_updates_by_review=0, new_rollouts=0, entire_main_training_completed=False,
        new_clean_or_OOD_control='unmeasured')
    target = BASE/('first5000_completed_' + os.environ['SLURM_JOB_ID'] + '.json')
    assert not target.exists()
    write(target, result)
    write(BASE/'first5000_latest.json', dict(result=str(target), sha256=sha(target)))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
