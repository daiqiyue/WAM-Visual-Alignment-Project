"""Independent CPU accounting, source, coverage, parameter and restoration audit."""
import argparse,json,os,subprocess
import torch
from v34.verify_training import same_values
from v6.checkpoint import source_identity
from v6.data import Windows
from .common import BASE,ARMS,plan,sources,location,now,write,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--qualification',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);identity=plan();sources(identity);out=location(a.arm,a.target,a.qualification)
    proof=json.loads((out/'GPU_completed.json').read_text());job=str(proof['GPU_job'])
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
    acct=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==job);assert acct[1:3]==['COMPLETED','0:0'],raw
    assert proof['restoration']['parameters_optimizer_RNG_nextupdate_exact'] and proof['sampler']['teacher_and_supervision_heads_removed_exact']
    assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
    state=torch.load(proof['checkpoint'],map_location='cpu',weights_only=False)
    assert state['step']==a.target and state['initialization']['arm']==a.arm and state['initialization']['experiment_plan_sha256']==identity['identity_sha256']
    assert state['sources']==source_identity()
    assert len(state['parameters'])==proof['restoration']['all_trainable_tensors']
    assert all(torch.isfinite(v).all() for v in state['parameters'].values())
    assert any('predictor' in n for n in state['parameters']) and any('state_heads' in n for n in state['parameters'])
    assert any('backbone_interface' in n and 'lora_' in n for n in state['parameters'])
    rows=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()]
    start=0 if a.qualification else a.target-5000
    assert [r['step'] for r in rows]==list(range(start+1,a.target+1))
    assert all(r['innovation_weight']==0 and r['alignment_weight']==proof['alignment_weight'] for r in rows)
    checks=next(r['diagnostics'] for r in rows if r['diagnostics'])
    assert all(v>0 for v in checks['action_to_selected_layers'].values())
    if a.arm!='none':assert checks['representation_to_video_LoRA']>0
    train,val=Windows('train'),Windows('validation');train_ids={e['episode_index'] for e in train.episodes};val_ids={e['episode_index'] for e in val.episodes}
    assert len(train_ids)==308 and len(val_ids)==71 and not train_ids&val_ids
    expected={f"episode{train.spec(i)['episode_index']}:frame{train.spec(i)['frame']}" for i in range(a.target)}
    assert set(state['coverage']['windows'])==expected
    if not a.qualification:
        assert set(state['coverage']['episodes'])==train_ids
        if not start:assert json.loads((out/'positive16_prefix_exact.json').read_text())['passed']
        for path in out.glob('validation_*.json'):
            value=json.loads(path.read_text());assert value['windows']==142 and value['episodes']==71
    result=dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],GPU_job=job,allocated_GPU_seconds=int(acct[3]),
        arm=a.arm,target=a.target,plan_sha256=identity['identity_sha256'],checkpoint=proof['checkpoint'],checkpoint_sha256=proof['checkpoint_sha256'],
        initial_all_trainables_sha256=proof['initial_all_trainables_sha256'],all_parameters_optimizer_RNG_exact=True,
        native_sampler_teacher_and_heads_removed=True,train_episodes=state['coverage']['unique_episodes'],train_windows=len(expected),
        teacher_cost=proof['teacher_cost'],innovation_weight=0,new_rollouts=0)
    write(BASE/(f'{a.arm}_qualification_verified.json' if a.qualification else f'{a.arm}_{a.target}_verified.json'),result)
    print('Verified real GPU endpoint',a.arm,a.target,flush=True)
if __name__=='__main__':main()
