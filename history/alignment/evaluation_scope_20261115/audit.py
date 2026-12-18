"""CPU metadata audit; run the exact official resolver against a recording fake loader."""
from pathlib import Path
from types import SimpleNamespace
import ast
import collections
import copy
import csv
import json
import os
import re
from v33.common import ROOT,now,sha,write

BASE=Path(__file__).resolve().parent
VENDOR=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'


def main():
    classification=VENDOR/'benchmark/task_classification.json'
    registry=VENDOR/'benchmark/libero_suite_task_map.py'
    benchmark=VENDOR/'benchmark/__init__.py'
    rows=json.loads(classification.read_text())['libero_10']
    assignment=next(n for n in ast.parse(registry.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='libero_task_map' for t in n.targets))
    names=ast.literal_eval(assignment.value)['libero_10']
    assert len(names)==len(rows)==2519 and len(set(names))==2519
    assert [r['name'] for r in rows]==names and [r['id'] for r in rows]==list(range(1,2520))
    current=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
    bases=[r['base_task_name'] for r in current['clean']];assert len(set(bases))==10
    benchmark_class=next(n for n in ast.parse(benchmark.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Benchmark')
    resolver=copy.deepcopy(next(n for n in benchmark_class.body if isinstance(n,ast.FunctionDef) and n.name=='get_task_init_states'))
    module=ast.fix_missing_locations(ast.Module(body=[resolver],type_ignores=[]))
    requests=[]
    class FakeStates:
        def __init__(self,path):self.path=Path(path);self.reshape_required=False
        def reshape(self,*shape):assert shape==(1,-1);self.reshape_required=True;return self
    def fake_load(path):requests.append(str(path));return FakeStates(path)
    namespace={'os':os,'re':re,'torch':SimpleNamespace(load=fake_load),'get_libero_path':lambda kind:str(VENDOR/'init_files')}
    exec(compile(module,str(benchmark)+'::CPU_resolution_only','exec'),namespace)
    fn=namespace['get_task_init_states'];availability={};records=[]
    for row in rows:
        matches=[base for base in bases if row['name'].startswith(base+'_')]
        assert len(matches)==1,(row['name'],matches)
        base=matches[0]
        state=fn(SimpleNamespace(tasks=[SimpleNamespace(problem_folder='libero_10',init_states_file=row['name']+'.pruned_init')]),0)
        bddl=VENDOR/'bddl_files/libero_10'/(row['name'].split('_view_')[0]+'.bddl')
        for path in [state.path,bddl]:
            if str(path) not in availability:availability[str(path)]=path.is_file()
        records.append(dict(suite_index=row['id']-1,official_id=row['id'],name=row['name'],category=row['category'],difficulty_level=row['difficulty_level'],
            base_task_index=bases.index(base),base_task_name=base,
            bddl=str(bddl),bddl_exists=availability[str(bddl)],official_initial_states=str(state.path),
            official_initial_states_exists=availability[str(state.path)],official_reshape_one_state=state.reshape_required,
            base_state_shortcut_matches_official=state.path==VENDOR/'init_files/libero_10'/(base+'.pruned_init')))
    path=ROOT/'alignment/v34/training_plan.json'
    value=json.loads(path.read_text());dev=value['evaluation']['cases']
    assert len(dev)==140
    actual=list(csv.DictReader((ROOT/'alignment/v35/all_seven_results/rollouts.csv').open()))
    assert len(actual)==980 and {r['case_id'] for r in actual}=={r['case_id'] for r in dev}
    selected={r.get('spec',{}).get('name') for r in dev if r.get('suite')=='plus'}
    categories=[]
    for cat in sorted({r['category'] for r in records}):
        values=[r for r in records if r['category']==cat]
        categories.append(dict(category=cat,official_Long_variants=len(values),known_v34_distinct_variants=sum(r['name'] in selected for r in values),
            missing_BDDL_variants=sum(not r['bddl_exists'] for r in values),missing_official_init_variants=sum(not r['official_initial_states_exists'] for r in values),
            variant_specific_initial_states=sum(not r['base_state_shortcut_matches_official'] for r in values)))
    BASE.mkdir(exist_ok=True)
    with (BASE/'long_variants_inventory.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (BASE/'category_coverage.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(categories[0]));w.writeheader();w.writerows(categories)
    write(BASE/'audit.json',dict(status='completed_CPU_metadata_only',utc=now(),official_Long_variants=2519,categories=categories,
        registry_and_ID_order_exact=True,base_task_mapping_exact=True,official_resolver_executed_with_fake_loader=True,
        real_initial_state_arrays_not_loaded=True,unique_resolved_paths=len(availability),missing_unique_files=[p for p,exists in availability.items() if not exists],
        sources={str(p):sha(p) for p in [Path(__file__),classification,registry,benchmark,ROOT/'alignment/evaluation_manifest.json',path,ROOT/'alignment/v35/all_seven_results/rollouts.csv']},
        current_development_manifest=str(path),current_development_manifest_exists=path.exists(),
        no_training_or_GPU_rendering=True,new_rollouts=0,downloads=0,old_results_modified=False,
        not_a_new_unseen_final_manifest=True,scope='FullLong inventory only; oldexposedcases overlap. OtherLIBERO-Plussuites excluded per LIBERO10/Long project scope.',
        remaining_requirements=['actual array shape/state validation','scene/mesh/texture transitive availability','category-specific simulator contract and language handling','separate visual-equality guards from intended physical layout changes','freeze future evaluation decisions before viewing new final outcomes']))
    print(json.dumps(categories,indent=2))


if __name__=='__main__':main()
