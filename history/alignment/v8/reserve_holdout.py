"""CPU-only precommit of new evaluation cases; never executes a policy."""
import hashlib
import json
from pathlib import Path
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
CATEGORIES=['Light Conditions','Background Textures','Sensor Noise']
HISTORICAL=['development_protocol_v3.json','final_protocol_v3.json','formal_results_v3.json',
    'alignment/evaluation_manifest.json','alignment/formal_protocol.json',
    'alignment/v5/plan.json','alignment/v7/evidence/pilot2000_plan.json']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    torch.set_num_threads(1)
    target=BASE/'evidence/heldout_protocol.json'
    assert not target.exists(),'Never overwrite a reserved protocol'
    development=json.loads((ROOT/'development_protocol_v3.json').read_text())
    tasks=[x['base_task_name'] for x in development['clean']]
    historical_names=set();used={task:set() for task in tasks}
    def visit(value):
        if isinstance(value,list):
            for v in value:visit(v)
        elif isinstance(value,dict):
            for key in ['name','Plus_name']:
                if isinstance(value.get(key),str):historical_names.add(value[key])
            task=value.get('base_task_name')
            if task in used:used[task].add(int(value.get('init_state_id',0)))
            for v in value.values():visit(v)
    for path in HISTORICAL:visit(json.loads((ROOT/path).read_text()))
    registry=ROOT/'alignment/vendor/LIBERO-plus/libero/libero/benchmark/task_classification.json'
    records=json.loads(registry.read_text())['libero_10']
    cleanroot=ROOT/'phase1/vendor/LIBERO/libero/libero'
    plusroot=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
    cases=[];sources={p:sha(ROOT/p) for p in HISTORICAL};sources[str(registry.relative_to(ROOT))]=sha(registry)
    audit=[]
    for task_index,task in enumerate(tasks):
        statefiles=[root/'init_files/libero_10'/(task+'.pruned_init') for root in [cleanroot,plusroot]]
        arrays=[torch.load(p,map_location='cpu',weights_only=False) for p in statefiles]
        available=[i for i in range(min(map(len,arrays))) if i not in used[task]]
        assert len(available)>=2,(task,'Not enough unused actual initialization states')
        selected=available[:2]
        for p in statefiles:sources[str(p.relative_to(ROOT))]=sha(p)
        state_evidence=[]
        for j,initial in enumerate(selected):
            state_evidence.append(dict(index=initial,clean_state_sha256=hashlib.sha256(arrays[0][initial].numpy().tobytes() if torch.is_tensor(arrays[0][initial]) else arrays[0][initial].tobytes()).hexdigest(),
                plus_state_sha256=hashlib.sha256(arrays[1][initial].numpy().tobytes() if torch.is_tensor(arrays[1][initial]) else arrays[1][initial].tobytes()).hexdigest()))
            cases.append(dict(case_id=f'clean_t{task_index:02d}_i{initial:02d}',suite='clean',task_index=task_index,
                category='Clean',spec=dict(base_task_name=task,policy_seed=7,init_state_id=initial),
                exposure='new initialization index by recorded protocols; not assumed unseen to training/C0'))
        for category in CATEGORIES:
            candidates=[r for r in records if r['category']==category and r['name'].startswith(task+'_')]
            assert candidates,(task,category)
            unused=[r for r in candidates if r['name'] not in historical_names]
            rank=lambda r:canonical(['v8_heldout_without_scores',task,category,r['name']])
            selected_variants=sorted(unused,key=rank)[:2]
            if len(selected_variants)<2:
                remaining=[r for r in candidates if r not in selected_variants]
                selected_variants+=sorted(remaining,key=rank)[:2-len(selected_variants)]
            assert len(selected_variants)==2
            for variant_index,r in enumerate(selected_variants):
                physical_bddl=plusroot/'bddl_files/libero_10'/(r['name'].split('_view_')[0]+'.bddl')
                assert physical_bddl.exists(),physical_bddl
                sources[str(physical_bddl.relative_to(ROOT))]=sha(physical_bddl)
                for initial in selected:
                    spec={**r,'base_task_name':task,'suite_index':r['id']-1,'policy_seed':7,'trials':1,'init_state_id':initial}
                    cases.append(dict(case_id=f'plus_t{task_index:02d}_c{CATEGORIES.index(category)}_v{variant_index}_i{initial:02d}',
                        suite='plus',task_index=task_index,category=category,spec=spec,
                        variant_previously_exposed=r['name'] in historical_names,
                        exposure='exposed variant, new initialization' if r['name'] in historical_names else 'new variant name and initialization by recorded protocols'))
            audit.append(dict(task_index=task_index,task=task,category=category,official_variants=len(candidates),
                unused_variants=len(unused),selected_names=[r['name'] for r in selected_variants],states=state_evidence,
                excluded_historical_init_indices=sorted(used[task])))
    assert len(cases)==140 and sum(c['suite']=='clean' for c in cases)==20
    assert len({c['case_id'] for c in cases})==len(cases)
    value=dict(status='reserved_not_evaluated',selection_rule='hash-rank unused official variant names; lowest2 unused actual state indices; predeclared exposed-variant fallback only if fewer2 unused names',
        scope='LIBERO10/Long three-category subset; not full LIBERO-Plus; C0 saw libero_all',
        cases_per_model=140,clean=20,OOD=120,training_seeds='not yet selected/executed',
        repeated_initializations_are_clustered_not_independent_task_demonstrations=True,
        final_use_gate='only after development configuration/checkpoint lock; no outcome-driven protocol edits',
        historical_sources=sources,inventory=audit,cases=cases,new_rollouts=0,
        limitations=['Previously evaluated protocols define exposure, not all possible human knowledge.',
            'One light stratum has no unused variant names and uses exposed variants with held-out state indices.',
            'New state indices do not guarantee different numeric physical states; raw state hashes are retained.',
            'This reservation is not an approval or submission of large formal experiments.'])
    value['identity_sha256']=canonical(value)
    target.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(status=value['status'],cases=140,identity_sha256=value['identity_sha256'],
        exposed_variant_cases=sum(c.get('variant_previously_exposed',False) for c in cases))))

if __name__=='__main__':main()
