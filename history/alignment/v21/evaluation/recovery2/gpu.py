"""Two native one-case evaluations; canonical source cases, no policy change."""
import argparse
import json
import os
import sys
from .common import HERE, gate, read, case_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    from v21.resource import allocation
    allocation()
    plan = gate()
    assert 'torch' not in sys.modules
    proof = read(HERE / 'CPU_qualification.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    from v21.training_common import completed
    completed(proof['CPU_job'])
    if args.check_only:
        print('All80 audited; exactly two noncanonical starts selected before new outcomes', flush=True)
        return
    from v21.evaluation import evaluator as native
    import numpy as np
    original_plan, original_base = native.selected_plan, native.BASE
    result = []
    try:
        native.BASE = HERE
        for slot in plan['slots']:
            def subset(shard, slot=slot):
                assert shard == slot['shard']
                selected = original_plan(shard)
                cases = [c for c in selected['cases'] if c['case_id'] == slot['case_id']]
                assert len(cases) == 1
                return dict(selected, cases=cases, trials_per_model=1)
            native.selected_plan = subset
            native.run(slot['mode'], slot['shard'], resume=False)
            folder = case_out(slot) / slot['suite'] / slot['case_id']
            reference = __import__('pathlib').Path(slot['reference_case_directory'])
            status = read(case_out(slot) / 'status.json')
            first_exact = read(folder / 'first_input.json') == read(reference / 'first_input.json')
            physics_exact = np.array_equal(np.load(folder / 'initial_sim_state.npy'), np.load(reference / 'initial_sim_state.npy'))
            result.append(dict(mode=slot['mode'], case_id=slot['case_id'], out=str(case_out(slot)),
                completed=status['status'] == 'completed' and status['completed_trials'] == 1,
                first_input_exact=first_exact, initial_physics_exact=physics_exact,
                checkpoint_restore=read(case_out(slot) / 'checkpoint_restore_exact.json'),
                latency=status.get('neural_chunk_latency_seconds'),
                success=read(folder / 'metadata.json')['success']))
    finally:
        native.selected_plan, native.BASE = original_plan, original_base
    proof = dict(passed=all(r['completed'] and r['first_input_exact'] and r['initial_physics_exact'] for r in result),
        GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'], cases=result,
        policy_change=False, new_training_updates=0, no_outcome_based_repeat=True)
    with (HERE / 'GPU_result.json').open('x') as f: f.write(json.dumps(proof, indent=2) + '\n')
    assert proof['passed'], 'Do not retry or aggregate noncanonical starts'
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == '__main__': main()
