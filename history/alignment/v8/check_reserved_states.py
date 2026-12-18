"""CPU-only numeric-state uniqueness check; no simulator or policy execution."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]

def main():
    torch.set_num_threads(1)
    plan=json.loads((BASE/'evidence/heldout_protocol.json').read_text())
    tasks={r['task']:r for r in plan['inventory']}
    suites={'clean':ROOT/'phase1/vendor/LIBERO/libero/libero',
            'plus':ROOT/'alignment/vendor/LIBERO-plus/libero/libero'}
    rows=[]
    for task,record in tasks.items():
        selected=[s['index'] for s in record['states']]
        old=record['excluded_historical_init_indices']
        for suite,root in suites.items():
            source=root/'init_files/libero_10'/(task+'.pruned_init')
            relative=str(source.relative_to(ROOT))
            assert hashlib.sha256(source.read_bytes()).hexdigest()==plan['historical_sources'][relative]
            values=torch.load(source,map_location='cpu',weights_only=False)
            def numeric(index):
                array=np.asarray(values[index],dtype=np.float64)
                assert array.ndim==1 and np.isfinite(array).all()
                return array
            for index in selected:
                value=numeric(index)
                old_matches=[i for i in old if np.array_equal(value,numeric(i))]
                selected_matches=[i for i in selected if i!=index and np.array_equal(value,numeric(i))]
                rows.append(dict(task_index=record['task_index'],task=task,suite=suite,index=index,
                    prior_indices_checked=old,exact_prior_state_matches=old_matches,
                    exact_other_reserved_state_matches=selected_matches,
                    canonical_float64_state_sha256=hashlib.sha256(value.tobytes()).hexdigest(),
                    state_dimension=int(value.size),source=relative))
    duplicates=[r for r in rows if r['exact_prior_state_matches'] or r['exact_other_reserved_state_matches']]
    result=dict(status='completed',passed_no_exact_numeric_duplicates=not duplicates,
        states_checked=len(rows),tasks=len(tasks),protocol_sha256=plan['identity_sha256'],
        rows=rows,duplicates=duplicates,new_rollouts=0,new_GPU_computation=False,
        scope='raw official states against recorded previously evaluated indices, not post-warmup simulator states',
        limitations=['Does not establish absence from C0 pretraining or post-training demonstrations.',
            'Does not establish independence between multiple images/perturbations of one state.',
            'Actual paired first simulator-state/observation hashes remain required when evaluation runs.'])
    (BASE/'evidence/reserved_state_numeric_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','duplicates']}))

if __name__=='__main__':main()
