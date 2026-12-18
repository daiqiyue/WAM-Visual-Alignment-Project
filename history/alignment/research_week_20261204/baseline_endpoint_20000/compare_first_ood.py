"""Compare the first complete OOD shard against the common v184 initialization."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]
BASE=ALIGN/'teacher_mean_alignment'
DEV=BASE/'evaluations/mean_none/development'
def load(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=load(DEV/'plan.json')
proof_path=DEV/'verified_shard1.json'
proof=load(proof_path)
status=load(DEV/'shard1'/('GPU_'+proof['job'])/'status.json')
assert status['status']=='completed' and status['reset']['all_four_exact'] and status['IPC']['bitwise_equal_physical_actions']
assert proof['eval_plan_sha256']==p['identity_sha256']==status['eval_plan_sha256']
ids=p['cases'][20:40]
assert len(set(ids))==20 and [r['case_id'] for r in proof['rows']]==ids
assert [r['case_id'] for r in status['results']]==ids
parent_path=ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
history_path=ALIGN/'native_kv_alignment_followup/development/summary.json'
assert sha(parent_path)==load(history_path)['parent_receipt_sha256']
parent=load(parent_path)
manifest=load(HERE.parent/'research_manifest.json')
assert parent['checkpoints']['candidate']==manifest['existing_fixed_experiment']['common_initialization']['receipt']['sha256']
previous={r['case_id']:r for r in parent['rows']}
rows=[]
for r in proof['rows']:
    h=previous[r['case_id']]
    assert r['checkpoint_sha256']==p['point']['receipt']['sha256'] and r['arm']=='mean_none'
    assert all(r[k]==h[k] for k in ('task_index','suite','category','perturbation','init_state_id','policy_seed','protocol_sha256'))
    hp=Path(h['candidate_video']).parent
    np=Path(r['metadata']).parent
    for guard in ('canonical_start_guard.json','raw_initial_state_guard.json'):
        a,b=load(hp/guard),load(np/guard)
        assert a['passed'] and b['passed']
        key='actual' if guard.startswith('canonical') else 'canonical_float64_sha256'
        assert a[key]==b[key]
    hm=load(hp/'metadata.json')
    assert hm['success']==h['candidate'] and hm['checkpoint_sha256']==parent['checkpoints']['candidate']
    assert sha(np/'metadata.json')==r['metadata_sha256'] and sha(np/'actions.npy')==r['executed_action_array_sha256']
    rows.append(dict(case_id=r['case_id'],task_index=r['task_index'],category=r['category'],parent_success=h['candidate'],
                     continued_success=r['success'],parent_steps=h['candidate_steps'],continued_steps=r['steps'],
                     termination=r['termination_reason'],parent_video=h['candidate_video'],continued_video=r['video']))
out=HERE/'first_ood_shard'
out.mkdir()
with (out/'cases.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
groups={}
for cat in ['All','Light Conditions','Background Textures','Sensor Noise']:
    selected=[r for r in rows if cat=='All' or r['category']==cat]
    groups[cat]=dict(n=len(selected),parent=sum(r['parent_success'] for r in selected),
                     continued=sum(r['continued_success'] for r in selected),
                     wins=[r['case_id'] for r in selected if r['continued_success']>r['parent_success']],
                     losses=[r['case_id'] for r in selected if r['continued_success']<r['parent_success']])
result=dict(arm='mean_none',job=proof['job'],groups=groups,task_coverage=dict(Counter(r['task_index'] for r in rows)),
            sources={str(q):sha(q) for q in (DEV/'plan.json',proof_path,parent_path,history_path)},
            scope='First fixed 20 of 120 exposed Plus cases only; task 0 all visual categories, task 1 light and background.')
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['groups']),flush=True)
