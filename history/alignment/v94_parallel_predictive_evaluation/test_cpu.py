"""Read-only real protocol/source verification, no simulator or GPU."""
import ast
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    source=ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json'
    p=json.loads(source.read_text())
    raw={k:v for k,v in p.items() if k!='identity_sha256'}
    assert hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':')).encode()).hexdigest()==p['identity_sha256']
    assert p['selected_checkpoint_step']==5000 and p['arms']==['none','current','future']
    cases=p['cases'];assert len(cases)==140 and len({c['case_id'] for c in cases})==140
    counts=Counter((c['suite'],c['category']) for c in cases)
    assert counts=={('clean','Clean'):20,('plus','Light Conditions'):40,('plus','Background Textures'):40,('plus','Sensor Noise'):40}
    for case in cases:
        path=Path(case['canonical_start_reference'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==case['canonical_reference_sha256']
        fields=json.loads(path.read_text())
        assert set(fields)=={'image_sha256','wrist_sha256','proprio_sha256','instruction','post_warmup_simulator_state_sha256'}
        assert case['spec']['policy_seed']==7 and case['spec']['init_state_id'] in [7,8]
        assert case['variant_previously_exposed']
    per_task=Counter(c['task_index'] for c in cases);assert set(per_task)==set(range(10)) and set(per_task.values())=={14}
    sources={}
    for path in BASE.glob('*.py'):
        ast.parse(path.read_text());sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    # The deployment reader has no1000/latest fallback. Actual model restore is
    # deliberately not called on CPU or before the all-three5000 proof exists.
    r=dict(status='completed_CPU_real140case_protocol_contract',CPU_job=os.environ.get('SLURM_JOB_ID'),
        cases=140,clean=20,Plus=120,task_count=10,per_task_cases=14,models=3,max_new_rollouts=420,
        selected_checkpoint_step=5000,all140_canonical_reference_hashes_match=True,
        policy_seed=7,init_rows=[7,8],scope=p['scope'],sources=sources,
        actual_GPU_checkpoint_restore='not run',IPC='not run',renderer_input_qualification='not run',
        new_rollouts=0,new_training_updates=0,evaluation_submitted=False,
        protocol_sha256=p['identity_sha256'])
    (BASE/'CPU_completed.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)


if __name__=='__main__':main()
