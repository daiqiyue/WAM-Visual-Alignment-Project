"""Admit a new full run only after real restoration, no-leakage and small-fit evidence."""
import json
import os
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from .common import BASE, now, plan, location, sha, write


def main():
    identity = plan(); torch.set_num_threads(1)
    assert json.loads((BASE / 'preflight.json').read_text())['status'] == 'completed'
    calibration = json.loads((BASE / 'calibration.json').read_text())
    assert calibration['status'] == 'completed' and calibration['train_only']
    assert all(r['delta_norm'] > 0 and r['action_plus_video_norm'] > 0 for r in calibration['calibration_windows'])
    reference = torch.load(identity['reference_models']['patch']['checkpoint'], map_location='cpu', weights_only=False)
    parameter_names = set(reference['parameters']); del reference
    ids, proofs, initial, paired_parameters = set(), [], set(), {}
    for arm, stage, target in [('zero','smoke16',16),('delta','smoke16',16),('delta','smallfit512',512)]:
        folder = location(arm, stage); status = json.loads((folder / 'status.json').read_text())
        assert status['status'] == 'completed' and status['updates_completed'] == target
        assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
        assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8))*4
        assert json.loads((folder / 'all_state_restore.json').read_text())['passed']
        assert json.loads((folder / 'inference_no_label_teacher.json').read_text())['teacher_never_called']
        locked = folder / f'step_{target:05d}_locked.pt'
        selected = torch.load(locked, map_location='cpu', weights_only=False)
        latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == latest['step'] == target
        for field in ['parameters','optimizer','rng','coverage','initialization','sources']:
            assert same_values(selected[field], latest[field]), field
        assert selected['sources'] == source_identity()
        assert set(selected['parameters']) == parameter_names
        assert selected['initialization']['v44_plan_sha256'] == identity['identity_sha256']
        assert selected['initialization']['teacher_alignment_layer'] == 17
        assert all(torch.isfinite(p).all() for p in selected['parameters'].values())
        init = json.loads((folder / 'initial_trainable_identity.json').read_text())
        first = json.loads((folder / 'updates.jsonl').read_text().splitlines()[0])
        assert first['diagnostics']['action_H17_gradient_norm'] > 0
        if first['delta_details']['valid_future']:
            assert first['diagnostics']['delta_video_gradient_norm'] > 0
        assert first['diagnostics']['delta_action_LoRA_gradient_is_None']
        initial.add(init['sha256']); ids.add(str(status['job_id']))
        if arm == 'zero': assert json.loads((folder / 'prefix_exact.json').read_text())['passed']
        if stage == 'smoke16': paired_parameters[arm] = selected['parameters']
        if stage == 'smallfit512':
            before = json.loads((folder / 'train_probe_00000.json').read_text())
            after = json.loads((folder / 'train_probe_00512.json').read_text())
            assert after['mean_delta_loss'] < before['mean_delta_loss']
            assert after['mean_delta_loss'] < after['mean_zero_change_loss'], 'Did not beat the no-change target predictor'
            small_fit = dict(initial_delta=before['mean_delta_loss'], final_delta=after['mean_delta_loss'],
                zero_change=after['mean_zero_change_loss'], action_initial=before['mean_action_loss'],
                action_final=after['mean_action_loss'], heldout=json.loads((folder / 'validation_00512.json').read_text()))
        endpoint = json.loads((folder / 'locked_endpoint.json').read_text()); assert endpoint['sha256'] == sha(locked)
        proofs.append(dict(arm=arm, stage=stage, checkpoint=str(locked), sha256=endpoint['sha256'], tensors=len(selected['parameters'])))
    assert len(initial) == 1
    differences = {'video_LoRA': 0., 'action_LoRA': 0., 'reader': 0., 'projector': 0.}
    assert paired_parameters['zero'].keys() == paired_parameters['delta'].keys()
    for name, first in paired_parameters['zero'].items():
        second = paired_parameters['delta'][name]
        group = 'reader' if name.startswith('action_model.bridge.') else 'action_LoRA' if name.startswith('action_model.') else 'projector' if 'projector' in name else 'video_LoRA'
        differences[group] += float((second.float() - first.float()).square().sum())
    differences = {name: value**.5 for name, value in differences.items()}
    assert differences['video_LoRA'] > 0, 'Additional loss did not change any deployed video parameter'
    raw = subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    states = {p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states) == ids and all(v['state']=='COMPLETED' and v['exit_code']=='0:0' for v in states.values())
    write(BASE / 'qualification_verified.json', dict(status='completed', utc=now(), plan_sha256=identity['identity_sha256'],
        CPU_job=os.environ['SLURM_JOB_ID'], proofs=proofs, initial_trainable_sha256=initial.pop(),
        zero_extra_loss_reproduces_old_control=True, teacher_future_loss_only=True,
        actual_video_gradient_nonzero=True, native_sampling_and_all_state_restore=True,
        small_fit=small_fit, scheduler=states, main20k_not_yet_completed=True, new_rollouts=0))
    write(BASE / 'smoke_parameter_differences.json', dict(status='completed',
        zero_vs_delta16_parameter_L2=differences, deployed_video_parameters_differ=True,
        interpretation='Mechanism check only, not a control or robustness benefit'))


if __name__ == '__main__': main()
