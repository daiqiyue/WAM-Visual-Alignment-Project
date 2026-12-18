"""Predeclare both endpoints and all20 validation windows before gradient results."""
import ast
import os
import json
from datetime import datetime,timezone
from pathlib import Path
from v25.common import gate,sha,digest,ROOT,HERE as BASE,read

HERE=Path(__file__).resolve().parent

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (HERE/'evidence/plan.json').exists()
    training,old=gate();protocol=read(BASE/'outputs/adversarial5000_attempt0/domain_adversarial/seed0/protocol.json')
    manifest=read(ROOT/'dataset_split_v3.json')
    train={e['episode_index'] for e in manifest['episodes'] if e['split']=='train' and e['length']>=9}
    val={e['episode_index'] for e in manifest['episodes'] if e['split']=='validation' and e['length']>=9}
    assert len(train)==308 and len(val)==71 and not train&val
    sources=dict(training['sources'])
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='fixed_read_only_no_training_or_rollouts',CPU_preflight_job=os.environ['SLURM_JOB_ID'],
        created_UTC=datetime.now(timezone.utc).isoformat(),training_plan_sha256=training['identity_sha256'],
        checkpoints=[500,5000],validation_indices=protocol['validation_indices'],validation_windows=20,validation_episode_groups=10,
        domains=['background','official_optical'],
        coefficient='same already-locked training coefficient at checkpoint_step-1',
        gradient_losses=dict(action='.5cleanFM+.5augFM',domain='.5cleanCE+.5augCE,feature GRL only',video='original clean valid future videoFM, weight1'),
        model_mode='original training modes to enable actual policy-used video gradients; no optimizer step',
        seed_rule='same fixed validation image/future-noise/FM seeds900+i and video1190900+i',
        statistics='actual FP32 trainable parameter vectors: auxiliary/action and auxiliary/(action+video) norm ratio, cosine, plus H17 current/future gradient energy',
        pairing='same current observations, noised action input and FM time within each clean/aug pair',
        teacher_inputs='no new teacher; real actions/video futures only in original supervised losses',
        inference_or_control_claim=False,new_training_updates=0,new_rollouts=0,
        selection='both fixed checkpoints, all original20 validation windows; no loss/outcome selection',sources=sources,goal_achieved=False)
    assert len(plan['validation_indices'])==20
    plan['identity_sha256']=digest(plan)
    (HERE/'evidence/plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print({k:v for k,v in plan.items() if k not in ['sources','gradient_losses','statistics']})

if __name__=='__main__':main()
