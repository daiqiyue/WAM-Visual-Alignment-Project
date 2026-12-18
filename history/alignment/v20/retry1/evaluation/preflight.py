"""Reuse completed40 render-order proof; verify native evaluation source on CPU."""
import ast
import datetime
import json
import os
from .common import ROOT, HERE, source_gate, read


def function(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, source = source_gate()
    from v20.retry1.training_common import load_plan
    assert training == load_plan()
    import sys
    assert 'torch' not in sys.modules
    sentinel = object(); sys.modules['torch'] = sentinel
    try:
        pure_training, _ = source_gate()
        assert pure_training == training
    finally:
        del sys.modules['torch']
    target = HERE / 'CPU_preflight.json'
    assert not target.exists()
    path = ROOT / 'alignment/v7/evaluate.py'
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_model')
    native = ''.join(path.read_text().splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
    adapt = function(ROOT / 'alignment/v18/evaluation/evaluator.py', 'adapt_native_source')
    shard = function(ROOT / 'alignment/v18/evaluation_sharded/evaluator.py', 'adapt_shard_source')
    ast.parse(shard(adapt(native)))
    own = ast.parse((HERE / 'evaluator.py').read_text())
    run = next(n for n in own.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    source_assignment = next(n for n in run.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'source' for t in n.targets))
    assert ast.unparse(source_assignment.value) == 'adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))'
    old = read(ROOT / 'alignment/v18/evaluation_sharded/CPU_preflight.json')
    probe = read(ROOT / 'alignment/v18/evaluation_sharded/render_probe_summary.json')
    assert old['passed'] and old['native_policy_and_run_trial_unchanged']
    assert probe['status'] == 'completed_all40_reordered_initial_observations_and_physics_exact'
    assert len(probe['cases']) == 40 and probe['policy_actions'] == probe['neural_policy_calls'] == 0
    assert all(c['initial_physics_exact'] and c['initial_RGB_proprio_instruction_exact'] for c in probe['cases'])
    previous = read(ROOT / 'alignment/v18/evaluation_sharded/source_plan.json')
    assert source['shards'] == previous['shards']
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  source_plan_sha256=source['identity_sha256'], training_plan_sha256=training['identity_sha256'],
                  pure_source_gate_matches_training_and_works_after_Torch_import=True,
                  native_body_uses_exact_previous_adapters=True, policy_run_trial_renderer_RNG_unchanged=True,
                  all40_cases_same_previous_four_shards=True, actual_render_order_proof_reused=True,
                  new_GPU_jobs=0, new_rollouts=0, no_new_final_or_reserved=True)
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
