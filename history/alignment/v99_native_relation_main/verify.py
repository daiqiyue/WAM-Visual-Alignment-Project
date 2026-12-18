"""Independent completed model/source/coverage/checkpoint audits; no new runs."""
import json,os,gzip,hashlib
from pathlib import Path
from v33.common import ROOT,sha,write,now,digest

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    results=[]
    for arm in p['arms']:
        rec=json.loads((BASE/(arm+'_completed.json')).read_text());assert sha(rec['result'])==rec['sha256']
        r=json.loads(Path(rec['result']).read_text())
        assert r['updates']==5000 and r['arm']==arm and r['plan_sha256']==p['identity_sha256']
        assert r['coverage']['unique_episodes']==308 and r['coverage']['unique_windows']==p['planned_coverage']['windows']
        assert r['teacher_removed_actions_exact'] and r['new_rollouts']==0 and r['selected_evaluation_step']==5000
        if arm=='none' and p['baseline_reuse']['admitted']:
            assert r['new_training_updates']==0 and r['checkpoint_restore_physical_actions_exact']
            assert r['real_parameter_copy_exact']
            assert all(x['original_full142_action_loss_bitwise_reproduced'] for x in r['validation_points'])
            for cp in r['reused_checkpoints']:assert sha(cp['path'])==cp['sha256']
        else:
            assert r['new_training_updates']==5000 and r['cold_prefix16']['fresh_C0_first16_all_parameters_optimizer_RNG_exact']
            assert {c['step'] for c in r['checkpoints']}=={1000,2500,5000}
            for c in r['checkpoints']:
                cp=c['receipt'];assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
                h=hashlib.sha256();size=0
                with gzip.open(cp['path'],'rb') as f:
                    for block in iter(lambda:f.read(8<<20),b''):h.update(block);size+=len(block)
                assert h.hexdigest()==cp['uncompressed_sha256'] and size==cp['uncompressed_bytes']
                assert c['roundtrip']['passed'] and c['roundtrip']['physical_actions_exact']
                assert cp['exact_training_resume_available']==(c['step']==5000)
                if c['step']==5000:assert c['roundtrip']['optimizer_RNG_exact']
        results.append(r)
    assert len({r['common_initial_trainables_sha256'] for r in results})==1
    write(BASE/'completed.json',dict(status='completed_all3_native_relation5000_CPU_verified',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        results=results,plan_sha256=p['identity_sha256'],baseline_reused=p['baseline_reuse']['admitted'],
        newly_trained_models=sum(r['new_training_updates']>0 for r in results),
        new_training_updates=sum(r['new_training_updates'] for r in results),model_updates_each=5000,
        new_rollouts=0,control_or_OOD_success='unmeasured',next='Review learning and deploy fixed5000 clean first; no automatic extension or evaluation.'))
    print('ALL3_NATIVE_RELATION5000_CPU_VERIFIED',flush=True)


if __name__=='__main__':main()
