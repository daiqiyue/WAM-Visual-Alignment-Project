"""CPU-only independent admission of all three actual GPU qualifications."""
import json,subprocess
import torch
from v33.common import write,now,sha
from v6.checkpoint import source_identity
from v6.data import Windows
from .core import BASE,ARMS,plan

def main():
    torch.set_num_threads(1);p=plan()
    j=json.loads((BASE/'qualification_completed.json').read_text());job=str(j['GPU_job'])
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    row=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==job)
    assert row[1:3]==['COMPLETED','0:0'],raw
    assert j['plan_sha256']==p['identity_sha256'] and set(j['arms'])==set(ARMS)
    train,val=Windows('train'),Windows('validation')
    tids={e['episode_index'] for e in train.episodes};vids={e['episode_index'] for e in val.episodes}
    assert len(tids)==308 and len(vids)==71 and not tids&vids
    expected={f"episode{train.spec(i)['episode_index']}:frame{train.spec(i)['frame']}" for i in range(16)}
    initial=j['common_initial_trainables_sha256'];arms={};initial_actions=[];initial_videos=[];initial_validation=[]
    for arm in ARMS:
        result=j['arms'][arm];out=BASE/'qualification_attempt0'/arm
        assert result['status']=='completed' and result['initial_trainables_sha256']==initial
        assert result['native_C0_parity']['normalized_actions_bitexact'] and result['native_C0_parity']['native_memory_all_eight_exact']
        assert result['restoration']['parameters_optimizer_RNG_nextupdate_exact']
        assert result['deployment']['teacher_and_frozen_readout_removed_actions_exact']
        assert result['frozen_readout_unchanged'] and sha(result['checkpoint'])==result['checkpoint_sha256']
        state=torch.load(result['checkpoint'],map_location='cpu',weights_only=False)
        assert state['step']==16 and state['sources']==source_identity()
        assert state['initialization']['arm']==arm and state['initialization']['experiment_plan_sha256']==p['identity_sha256']
        assert state['initialization']['anchor_sha256']==p['readout_sha256']
        params=state['parameters'];assert len(params)==result['restoration']['all_trainable_tensors']
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in params.values())
        assert not any('anchor_readout' in n for n in params)
        assert any('bridge' in n for n in params) and any('backbone_interface' in n and 'lora_' in n for n in params)
        assert set(state['coverage']['windows'])==expected
        assert all(g['lr']==1e-5 and tuple(g['betas'])==(.9,.95) for g in state['optimizer']['param_groups'])
        assert all(float(v['step'])==16 for v in state['optimizer']['state'].values())
        rows=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,17))
        initial_actions.append(rows[0]['action_loss']);initial_videos.append(rows[0]['video_loss'])
        initial_validation.append(result['validation_before'])
        checks=rows[0]['diagnostics'];assert checks['routing']==list(range(8))
        assert all(v>0 for v in checks['action_to_each_memory'])
        assert all(s==[1,784,2048] for s in checks['memory_shapes'])
        if arm!='none':
            assert all(v>0 for v in checks['alignment_to_each_memory']) and checks['alignment_to_video_LoRA']>0
        assert all(r['innovation_weight']==0 and r['alignment_weight']==j['alignment_weight'] for r in rows)
        arms[arm]=dict(passed=True,trainable_tensors=len(params),train_windows=len(expected),
            actual_optimizer_steps=16,verification_lookahead_updates=2,checkpoint_sha256=result['checkpoint_sha256'])
    assert len(set(initial_actions))==len(set(initial_videos))==len(set(initial_validation))==1
    write(BASE/'qualification_verified.json',dict(status='completed',utc=now(),GPU_job=int(job),allocated_GPU_seconds=int(row[3]),
        allocation=row[4],plan_sha256=p['identity_sha256'],common_initial_trainables_sha256=initial,
        arms=arms,all_trainables_FP32=True,clean_episode_disjoint=True,teacher_readout_frozen_and_not_action_input=True,
        initial_action_video_and_validation_exact_between_arms=True,
        baseline_reuse='not admitted merely by matching architecture; requires independent contract and actual prefix/state check'))
    print('All actual16-update GPU qualifications independently verified on CPU',flush=True)
if __name__=='__main__':main()
