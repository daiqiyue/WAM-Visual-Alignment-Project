"""Independently inspect real checkpoint moments and fresh-runtime replay proof."""
import json
from pathlib import Path
import torch
from v33.common import ROOT,sha,write,now
from .core import BASE,plan


def main():
    p=plan();receipt=json.loads((BASE/'qualification_GPU_completed.json').read_text());out=Path(receipt['results'])
    assert sha(out/'completed.json')==receipt['source_sha256'];d=json.loads((out/'completed.json').read_text())
    assert d['retained_updates']==16 and d['total_actual_optimizer_step_calls']==18 and d['additional_replay_updates_executed']==2
    assert d['plan_sha256']==p['identity_sha256'] and d['fresh_Runtime_constructed'] and d['full_parameter_optimizer_RNG_next_update_exact']
    assert d['native_head_parameters_changed'] and d['video_LoRA_parameters_changed'] and d['new_rollouts']==0
    path=Path(d['checkpoint']['path']);assert sha(path)==d['checkpoint']['sha256']
    x=torch.load(path,map_location='cpu',weights_only=False)
    assert x['step']==16 and x['exact_training_resume_available'] and x['optimizer'] is not None
    assert x['initialization']['interface']=='learned32' and x['initialization']['head_scope']=='reference_full'
    groups={g['name']:g for g in x['optimizer']['param_groups']}
    assert groups['native_head']['lr']==groups['video_LoRA']['lr']==1e-5 and groups['state_and_supervision']['lr']==1e-4
    assert d['optimizer_group_settings'][0]['parameters']==163548680
    assert len(x['parameters'])==d['compared_parameter_tensors']
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x['parameters'].values())
    states=x['optimizer']['state'];assert len(states)==d['compared_optimizer_parameter_states']>0
    steps=[]
    for value in states.values():
        assert value.keys()>={'step','exp_avg','exp_avg_sq'}
        assert torch.isfinite(value['exp_avg']).all() and torch.isfinite(value['exp_avg_sq']).all()
        steps.append(int(value['step']))
    assert min(steps)>=1 and max(steps)==16
    lines=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in lines]==list(range(1,17))
    assert all(not row['condition_input_contains_real_future'] for row in lines)
    assert all(row['sample']==p['train_samples'][str(p['train_indices'][i])]['key'] for i,row in enumerate(lines))
    proof=dict(status='completed_GPU_CPU_verified',utc=now(),GPU_job=d['GPU_job'],plan_sha256=p['identity_sha256'],
        result_source_sha256=receipt['source_sha256'],checkpoint=d['checkpoint'],retained_updates=16,total_actual_optimizer_step_calls=18,
        fresh_Runtime_nonzero_optimizer_replay_exact=True,initial_video_LoRA_sha256=d['initial_video_LoRA_sha256'],
        initial_non_head_trainables_sha256=d['initial_non_head_trainables_sha256'],
        actual_parameter_tensors=len(x['parameters']),actual_AdamW_parameter_states=len(states),moment_step_range=[min(steps),max(steps)],
        train_before=d['validation_before']['train']['mean_action_FM_loss'],train_after=d['validation_after']['train']['mean_action_FM_loss'],
        validation_before=d['validation_before']['validation']['mean_action_FM_loss'],validation_after=d['validation_after']['validation']['mean_action_FM_loss'],
        retained_coverage=d['retained_coverage'],new_rollouts=0,old_model_continuation=False,results=str(out))
    write(out/'CPU_verified.json',proof);write(BASE/'qualification_completed.json',proof)
    print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
