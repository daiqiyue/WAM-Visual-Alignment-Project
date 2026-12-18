"""Freeze unchanged cases and per-model endpoint binding before any v14 control."""
import datetime
import json
from .common import HERE, BASE, ROOT, MODES, sha, digest, original_protocol


def main():
    parent = original_protocol()
    assert not (HERE/'protocol.json').exists()
    assert not (BASE/'evaluation/selected_plan.json').exists()
    assert not (BASE/'outputs/native_eval2000_attempt0').exists()
    sources = dict(parent['sources'])
    for path in sorted(list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))):
        sources[str(path.relative_to(ROOT))] = sha(path)
    value = {k:v for k,v in parent.items() if k not in ['identity_sha256','models','status','created_UTC']}
    value.update(status='frozen_scheduling_only_amendment_before_any_v14_control_outcome',
                 created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 protocol_sha256=parent['identity_sha256'], sources=sources,
                 models=[dict(mode=mode, training_seed=0, step=2000,
                              checkpoint=str(BASE/f'outputs/native2000_attempt0/{mode}/seed0/step_02000_locked.pt'),
                              admission=str(BASE/f'full_{mode}_admission.json')) for mode in MODES],
                 checkpoint_hashes='Each actual fixed2000 checkpoint and full CPU certificate bound immutably before its own first trial',
                 selection='all three fixed2000 endpoints; no score selection; all training remains frozen until complete',
                 scheduling='Each model evaluates after its own completed training admission; overlap other models training',
                 original_CPU_dispatcher_to_cancel='6888965', user_GPU_hour_cap=None,
                 unchanged=['all training sources, C0, updates, data and validation', 'all40 cases and random-number rules',
                            'all policy and renderer functions', 'all120 rollouts regardless early successes/failures'],
                 execution_identity='The fixed protocol binds case/source/config descriptors; native trial contract additionally binds the model weight and admission hashes')
    value['identity_sha256'] = digest(value)
    (HERE/'protocol.json').write_text(json.dumps(value,indent=2)+'\n')
    for name in ['jobs','bindings']:(HERE/name).mkdir(exist_ok=True)
    print(json.dumps(dict(protocol_sha256=value['identity_sha256'],original_protocol_sha256=parent['identity_sha256'],
                          sources=len(sources),cases=len(value['cases']),new_policy_rollouts=0),indent=2))


if __name__ == '__main__':main()
