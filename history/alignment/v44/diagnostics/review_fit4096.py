"""Audit the real extended fit; never silently convert the failed512 gate to a pass."""
from pathlib import Path
import json
import os
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from v44.common import BASE,now,sha,write
from v44.restore_contract_v2 import location


def main():
    torch.set_num_threads(1)
    folder=BASE/'outputs/delta_smallfit4096_duration2/warm_theia/seed0'
    status=json.loads((folder/'status.json').read_text())
    if status['status']!='completed':
        write(BASE/'fit4096_review_not_run.json',dict(status='not_run',utc=now(),reason='GPU extension not completed',source_status=status));return
    assert status['target']==4096 and status['new_updates']==2048 and status['updates_completed']==4096
    assert status['restore_passed'] and status['native_teacher_free_repeat']
    assert json.loads((folder/'resume_exact.json').read_text())['both_source_probes_exact']
    restore=json.loads((folder/'all_state_restore.json').read_text());assert restore['all_parameters_optimizer_RNG_nextupdate_exact']
    locked=folder/'step_04096_locked.pt';endpoint=json.loads((folder/'locked_endpoint.json').read_text())
    assert sha(locked)==endpoint['sha256']==status['checkpoint_sha256']
    selected=torch.load(locked,map_location='cpu',weights_only=False)
    latest=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
    assert selected['step']==latest['step']==4096 and selected['sources']==source_identity()
    for field in ['parameters','optimizer','rng','coverage','initialization','sources']:assert same_values(selected[field],latest[field]),field
    assert selected['coverage']['unique_windows']==4 and len(selected['coverage']['episodes'])==4
    assert len(selected['parameters'])==restore['trainable_tensors']==340
    assert all(torch.isfinite(x).all() for x in selected['parameters'].values())
    old=location('delta','smallfit512');middle=BASE/'outputs/delta_smallfit2048_duration1/warm_theia/seed0';previous=torch.load(middle/'step_02048_locked.pt',map_location='cpu',weights_only=False)
    assert selected['initialization']==previous['initialization']
    assert all(g['lr']==1e-5 for g in selected['optimizer']['param_groups'])
    rows=[json.loads(x) for x in (folder/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(2049,4097))
    oldrows=[json.loads(x) for x in (old/'updates.jsonl').read_text().splitlines()]
    samples=[r['sample'] for r in oldrows[:4]]
    coefficient=json.loads((BASE/'calibration.json').read_text())['coefficient']
    for row in rows:
        assert row['sample']==samples[(row['step']-1)%4] and row['delta_weight']==coefficient
    first=rows[0];assert first['diagnostics']['delta_video_gradient_norm']>0
    assert first['diagnostics']['action_H17_gradient_norm']>0 and first['diagnostics']['delta_action_LoRA_gradient_is_None']
    # The causal16-update comparison isolates the additional loss; later changes include all objectives.
    pair={arm:torch.load(location(arm,'smoke16')/'step_00016_locked.pt',map_location='cpu',weights_only=False)['parameters'] for arm in ['zero','delta']}
    video=[n for n in pair['zero'] if 'lora_' in n and not n.startswith('action_model.')]
    assert len(video)==json.loads((BASE/'calibration.json').read_text())['calibration_windows'][0]['video_LoRA_parameters']
    video_difference=sum(float((pair['zero'][n].float()-pair['delta'][n].float()).square().sum()) for n in video)**.5
    assert video_difference>0
    points=[]
    for step in [0,256,512,1024,2048,3072,4096]:
        source=old if step<=512 else middle if step<=2048 else folder;entry={'step':step}
        for kind in ['train_probe','validation']:
            value=json.loads((source/f'{kind}_{step:05d}.json').read_text())
            assert value['windows']==(4 if kind=='train_probe' else 20)
            entry[kind]={k:v for k,v in value.items() if k!='samples'}
        points.append(entry)
    final=points[-1];passes=final['train_probe']['mean_delta_loss']<final['train_probe']['mean_zero_change_loss']
    raw=subprocess.check_output(['sacct','-j',str(status['job']),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    primary=next(x.split('|') for x in raw.splitlines() if x.split('|')[0]==str(status['job']))
    assert primary[1:3]==['COMPLETED','0:0']
    write(BASE/'fit4096_review.json',dict(status='completed_requires_agent_review',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        GPU_job=status['job'],allocated_extension_GPU_seconds=int(primary[3]),checkpoint=str(locked),checkpoint_sha256=endpoint['sha256'],
        unchanged_init_optimizer_LR_coefficient_data=True,all340_parameters_optimizer_RNG_nextupdate_verified=True,
        zero_vs_positive16_video_LoRA_L2=video_difference,video_LoRA_tensors=len(video),points=points,
        extended_train_delta_below_null=passes,original512_qualification_failed=True,
        main_training_not_admitted=True,teacher_native_execution_label_free=True,
        no_OOD_outcomes_used=True,new_rollouts=0,interpretation='Whether extendedfit is sufficient and whether to admit a new independentC0 fullrun needs review; this file does not bypass512 qualification or prove control robustness.'))


if __name__=='__main__':main()
