"""CPU audit of actual updates, complete checkpoint and heldout validation."""
import argparse,json,subprocess,math
import torch
from v33.common import write,sha,now
from v6.checkpoint import source_identity
from v6.data import Windows
from .core import BASE,ARMS
from .main import execution_plan,location

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);parser.add_argument('--target',type=int,required=True);args=parser.parse_args()
    torch.set_num_threads(1);p=execution_plan();out=location(args.arm,args.target)
    proof=json.loads((out/'GPU_completed.json').read_text());job=str(proof['GPU_job'])
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    row=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==job);assert row[1:3]==['COMPLETED','0:0'],raw
    assert proof['main_plan_sha256']==p['identity_sha256'] and proof['target']==args.target and proof['arm']==args.arm
    assert proof['restoration']['parameters_optimizer_RNG_nextupdate_exact'] and proof['deployment']['teacher_and_frozen_readout_removed_actions_exact']
    assert proof['frozen_readout_unchanged'] and sha(proof['checkpoint'])==proof['checkpoint_sha256']
    state=torch.load(proof['checkpoint'],map_location='cpu',weights_only=False)
    assert state['step']==args.target and state['sources']==source_identity()
    assert state['initialization']['arm']==args.arm and state['initialization']['experiment_plan_sha256']==p['experiment_plan_sha256']
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state['parameters'].values())
    assert not any('anchor_readout' in n for n in state['parameters'])
    assert all(g['lr']==1e-5 for g in state['optimizer']['param_groups']) and all(float(v['step'])==args.target for v in state['optimizer']['state'].values())
    train,val=Windows('train'),Windows('validation');tids={e['episode_index'] for e in train.episodes};vids={e['episode_index'] for e in val.episodes}
    assert len(tids)==308 and len(vids)==71 and not tids&vids
    expected={f"episode{train.spec(i)['episode_index']}:frame{train.spec(i)['frame']}" for i in range(args.target)}
    assert set(state['coverage']['windows'])==expected and set(state['coverage']['episodes'])==tids
    rows=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(proof['start']+1,args.target+1))
    assert all(r['innovation_weight']==0 and r['alignment_weight']==p['alignment_weight'] for r in rows)
    assert all(math.isfinite(r[k]) for r in rows for k in ['action_loss','representation_loss','grad_norm'])
    if not proof['start']:assert json.loads((out/'positive16_prefix_exact.json').read_text())['passed']
    windows=[f"episode{val.spec(i)['episode_index']}:frame{val.spec(i)['frame']}" for i in range(142)]
    points=[]
    for f in sorted(out.glob('validation_*.json')):
        v=json.loads(f.read_text());assert v['windows']==142 and v['episodes']==71 and [r['sample'] for r in v['samples']]==windows
        assert abs(sum(x['action_loss'] for x in v['samples'])/142-v['mean_action_loss'])<1e-12
        points.append(dict(step=int(f.stem.split('_')[-1]),mean_action_loss=v['mean_action_loss'],mean_representation_loss=v['mean_representation_loss']))
    required={proof['start'],args.target}|{i for i in range(proof['start'],args.target+1) if i%1000==0}
    assert {x['step'] for x in points}==required
    write(BASE/f'{args.arm}_{args.target}_verified.json',dict(status='completed',utc=now(),GPU_job=int(job),
        allocated_GPU_seconds=int(row[3]),allocation=row[4],main_plan_sha256=p['identity_sha256'],
        arm=args.arm,target=args.target,checkpoint=proof['checkpoint'],checkpoint_sha256=proof['checkpoint_sha256'],
        train_episodes=308,validation_episodes=71,validation_windows=142,train_windows=len(expected),points=points,
        teacher_readout_frozen=True,parameters_optimizer_RNG_nextupdate_exact=True,teacher_free_deployment_exact=True,new_rollouts=0))
    print('Verified actual main endpoint',args.arm,args.target,flush=True)
if __name__=='__main__':main()
