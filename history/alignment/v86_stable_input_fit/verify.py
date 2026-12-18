"""Verify all raw fitting observations without choosing favourable checkpoints."""
import json,csv
from pathlib import Path
from v33.common import ROOT,sha,write,now
BASE=ROOT/'alignment/v86_stable_input_fit'


def main():
    p=json.loads((BASE/'plan.json').read_text());results={};rows=[]
    for name in p['conditions']:
        receipt=json.loads((BASE/(name+'_GPU_completed.json')).read_text());out=Path(receipt['results'])
        assert sha(out/'completed.json')==receipt['source_sha256'];d=json.loads((out/'completed.json').read_text())
        assert d['retained_updates']==512 and d['plan_sha256']==p['identity_sha256'] and d['new_rollouts']==0
        assert not d['alignment_loss_applied'] and d['checkpoint']['exact_training_resume_available']
        assert d['checkpoint_optimizer_loaded'] and d['checkpoint_actions_repeat_exact']
        updates=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in updates]==list(range(1,513))
        for index,row in enumerate(updates):
            expected=p['train_samples'][str(p['train_indices'][index%len(p['train_indices'])])]['key']
            assert row['sample']==expected and not row['condition_input_contains_real_future']
            assert row['video_objective_backpropagated']==(name=='joint_reference')
        assert [r['step'] for r in d['offline_measurements']]==p['offline_checkpoints']
        if name!='joint_reference':assert d['frozen_nonhead_unchanged']
        results[name]=d
        for item in d['offline_measurements']:
            for split in ['train','validation']:
                rows.append(dict(condition=name,step=item['step'],split=split,mean_action_FM_loss=item[split]['mean_action_FM_loss'],windows=item[split]['windows']))
    assert len({r['initial_nonhead_sha256'] for r in results.values()})==1
    reference=[results[k] for k in p['conditions'] if k!='fixed_nonhead_random']
    assert reference[0]['initial_head_sha256']==reference[1]['initial_head_sha256']
    out=Path(p['result_summary_directory']);out.mkdir(parents=True,exist_ok=False)
    with (out/'offline_losses.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    proof=dict(status='completed_all_GPU_CPU_verified',utc=now(),plan_sha256=p['identity_sha256'],
        results={k:{key:d[key] for key in ['checkpoint','retained_updates','coverage','fixed_nonhead','frozen_nonhead_unchanged','GPU_job','initial_head_sha256','initial_nonhead_sha256','offline_measurements']} for k,d in results.items()},
        total_retained_optimizer_updates=1536,new_rollouts=0,summary_directory=str(out),
        limitations='Fixed20 clean training windows/20episodes and20val windows/10episodes, one seed; not full training coverage or a control-success result')
    write(out/'completed.json',proof);write(BASE/'completed.json',proof)
    print(json.dumps({k:{'train_final':r['offline_measurements'][-1]['train']['mean_action_FM_loss'],'validation_final':r['offline_measurements'][-1]['validation']['mean_action_FM_loss']} for k,r in results.items()}),flush=True)

if __name__=='__main__':main()
