"""CPU: same native body/renderer order, all80 old artifacts, no new rollout."""
import ast
import datetime
import json
import os
import sys
from .common import ROOT, HERE, MODES, read, sha, source_gate


def function(path, name):
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, source = source_gate()
    assert 'torch' not in sys.modules
    sentinel = object()
    sys.modules['torch'] = sentinel
    try:
        assert source_gate()[0] == training
    finally:
        del sys.modules['torch']
    target = HERE / 'CPU_preflight.json'
    assert not target.exists()
    path = ROOT / 'alignment/v7/evaluate.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_model')
    native = ''.join(path.read_text().splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
    adapt = function(ROOT / 'alignment/v18/evaluation/evaluator.py', 'adapt_native_source')
    shard = function(ROOT / 'alignment/v18/evaluation_sharded/evaluator.py', 'adapt_shard_source')
    ast.parse(shard(adapt(native)))
    own = ast.parse((HERE / 'evaluator.py').read_text())
    run = next(n for n in own.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    assignment = next(n for n in run.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'source' for t in n.targets))
    assert ast.unparse(assignment.value) == 'adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))'
    probe = read(ROOT / 'alignment/v18/evaluation_sharded/render_probe_summary.json')
    previous = read(ROOT / 'alignment/v18/evaluation_sharded/source_plan.json')
    assert probe['status'] == 'completed_all40_reordered_initial_observations_and_physics_exact'
    assert len(probe['cases']) == 40 and probe['policy_actions'] == probe['neural_policy_calls'] == 0
    assert all(c['initial_physics_exact'] and c['initial_RGB_proprio_instruction_exact'] for c in probe['cases'])
    assert source['shards'] == previous['shards']
    from v13.orchestration.audit import audit_case, paired
    from v16.evaluation.common import selected_plan as old_plan
    old = old_plan()
    assert old['cases'] == training['evaluation_cases']
    records, values = [], {}
    for model in old['models']:
        mode = model['mode']
        assert mode in MODES
        out = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0' / mode / 'seed0'
        assert read(out / 'checkpoint_restore_exact.json')['tensors'] == 336
        for case in old['cases']:
            row, value = audit_case(old, model, out, case)
            records.append(dict(metadata=row['metadata'], metadata_sha256=sha(row['metadata'])))
            values[mode, case['case_id']] = value
    for case in old['cases']:
        paired(values[MODES[0], case['case_id']], values[MODES[1], case['case_id']], case, 'old_aug')
    assert len(records) == 80
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_plan_sha256=source['identity_sha256'], training_plan_sha256=training['identity_sha256'],
        pure_source_gate_works_before_and_after_Torch=True,
        native_body_uses_exact_previous_adapters=True, policy_run_trial_renderer_RNG_unchanged=True,
        all40_cases_same_previous_four_shards=True, actual_render_order_proof_reused=True,
        reused_valid_reference_trials=80, original_references_all40_paired_starts_exact=True,
        reference_metadata=records, new_GPU_jobs=0, new_rollouts=0, no_new_final_or_reserved=True)
    with target.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'reference_metadata'}, indent=2))


if __name__ == '__main__':
    main()
