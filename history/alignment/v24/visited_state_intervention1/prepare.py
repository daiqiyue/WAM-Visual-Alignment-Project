"""Lock all10 background cases, prefix128, two models and two conditions before action inference."""
import csv
import datetime
from pathlib import Path
import numpy as np
from .common import HERE, ROOT, read, sha, digest, write_new


def main():
    from v24.replay_clean_qualification6.common import gate as replay_gate
    replay = replay_gate()
    assert read(ROOT/'alignment/v24/replay_clean_qualification6/evidence/completed.json')['passed']
    assert read(ROOT/'alignment/v24/replay_clean_qualification6/evidence/AI_image_review.json')['actually_AI_viewed']
    from v24.evaluation.common import source_gate
    training, old, _ = source_gate()
    models = [m for m in read(ROOT/'alignment/v24/native_stage_quality1/evidence/plan.json')['models']
              if m['setting'] in ['uniform_memory', 'velocity_memory']]
    assert {m['setting'] for m in models} == {'uniform_memory', 'velocity_memory'}
    rows = list(csv.DictReader((ROOT/'alignment/v24/evaluation/by_case.csv').open()))
    cases = []
    files = []
    for model in models:
        selected = sorted([r for r in rows if r['setting'] == model['setting'] and r['category'] == 'Background Textures'],
                          key=lambda r:int(r['task_index']))
        assert [int(r['task_index']) for r in selected] == list(range(10))
        for r in selected:
            directory = Path(r['metadata']).parent
            actions = np.load(directory/'actions.npy', allow_pickle=False)
            assert actions.shape == (int(r['steps']),7) and len(actions) > 128 and np.isfinite(actions).all()
            trace = [__import__('json').loads(line) for line in (directory/'action_trace.jsonl').read_text().splitlines()]
            assert len(trace) == (len(actions)+7)//8
            assert all(t['chunk'] == i and t['video_seed'] == 7+i and t['action_seed'] == 8+i
                       for i,t in enumerate(trace))
            spec = next(c for c in old['evaluation_cases'] if c['case_id'] == r['case_id'])['spec']
            native = ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
            observed = native/'bddl_files/libero_10'/(spec['name']+'.bddl')
            canonical = native/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')
            initial = native/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init')
            case = dict(setting=model['setting'], task_index=int(r['task_index']), case_id=r['case_id'], spec=spec,
                        source_directory=str(directory), observed_bddl=str(observed), canonical_bddl=str(canonical),
                        initial_file=str(initial), source_steps=len(actions), source_success=r['success'])
            cases.append(case)
            files += [directory/n for n in ['metadata.json','actions.npy','action_trace.jsonl','initial_sim_state.npy','first_input.json']]
            files += [observed,canonical,initial]
    names = ['common.py','prepare.py','worker.py','run.sbatch','admit.py','admit.sbatch']
    files += [HERE/n for n in names]
    files += [ROOT/'alignment/v24/replay_clean_qualification6/evidence/completed.json',
              ROOT/'alignment/v24/replay_clean_qualification6/evidence/AI_image_review.json',
              ROOT/'alignment/v24/replay_clean_qualification6/sensor_probe.py',
              ROOT/'alignment/v24/replay_clean_qualification6/full_data.py',
              ROOT/'alignment/v24/replay_clean_qualification6/worker.py',
              ROOT/'alignment/v3/evaluate.py', ROOT/'alignment/v6/runtime.py',
              ROOT/'alignment/scripts/bind_egl_cuda.py', ROOT/'alignment/v24/evaluation/evaluator.py',
              ROOT/'alignment/v21/evaluation/evaluator.py', ROOT/'alignment/scripts/stage_robot.py']
    plan = dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), state='planned',
                role='New privileged current-RGB development diagnostic, not a deployable alignment method or formal score',
                training_plan_sha256=training['identity_sha256'], replay_qualification_sha256=replay['identity_sha256'],
                models=models,cases=cases,sources={str(p.resolve()):sha(p) for p in files},
                selection='All10 existing background cases ordered by task index; smoke first task0 for both models, regardless of native/intervention success.',
                prefix_steps=128,absolute_horizon=520,replan_steps=8,policy_seed=7,
                conditions=['native','canonical_current'], planned_conditional_rollouts=40, smoke_conditional_rollouts=4,
                expansion_gate='Only after both task0 native branches reproduce every remaining historical raw chunk hash and all executed commands, paired physical prefixes/RNG match, and canonical geometry/probe checks pass. Gate never depends on canonical task success.',
                intervention='Only current external/wrist RGB passed to unchanged native runtime. Original OOD physics/proprio/instruction retained. Same Plus camera model and native sensor times. No real future enters policy.',
                branch_pairing='Fresh identical recorded-action prefix for each condition; actual physical states and RNG at128 must match. Subsequent trajectories may diverge naturally.',
                counters='Reset trial cache and RNG, then set counter128/8=16; native video seeds23+suffix_chunk and action seeds24+suffix_chunk. No replayed prefix policy calls.',
                original_data_read_only=True,training_updates=0,formal_or_reserved=False,goal_achieved=False)
    plan['identity_sha256'] = digest(plan)
    write_new(HERE/'evidence/plan.json',plan)
    archive=HERE/'evidence/source_snapshot';archive.mkdir()
    import shutil
    for n in names:shutil.copyfile(HERE/n,archive/n)
    print(dict(plan_sha256=plan['identity_sha256'],cases=len(cases),smoke_rollouts=4,total_if_admitted=40))


if __name__ == '__main__':main()
