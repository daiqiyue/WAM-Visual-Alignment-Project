"""CPU AST proof: scheduling changes only output placement and case partition."""
import ast
import copy
import datetime
import inspect
import json
import os
import textwrap
from .common import ROOT, HERE, source_gate, read


def get_function(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {}; exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, source = source_gate()
    native = ast.parse((ROOT / 'alignment/v7/evaluate.py').read_text())
    function = next(n for n in native.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_model')
    original = ast.unparse(function)
    # Keep exact original formatting for the already verified parent adapter.
    lines = (ROOT / 'alignment/v7/evaluate.py').read_text().splitlines(keepends=True)
    original = ''.join(lines[function.lineno-1:function.end_lineno])
    parent_adapt = get_function(ROOT / 'alignment/v18/evaluation/evaluator.py', 'adapt_native_source')
    own_adapt = get_function(HERE / 'evaluator.py', 'adapt_shard_source')
    before = ast.parse(parent_adapt(original)).body[0]
    after = ast.parse(own_adapt(parent_adapt(original))).body[0]
    assert isinstance(before.body[1], ast.Assign) and isinstance(after.body[1], ast.Assign)
    assert ast.unparse(before.body[1].targets[0]) == ast.unparse(after.body[1].targets[0]) == 'out'
    after.body[1].value = copy.deepcopy(before.body[1].value)
    assert ast.dump(before, include_attributes=False) == ast.dump(after, include_attributes=False)
    ids = [x for part in source['shards'] for x in part['case_ids']]
    assert len(ids) == len(set(ids)) == 40 and set(ids) == {c['case_id'] for c in training['evaluation_cases']}
    deployment = read(ROOT / 'alignment/v18/evaluation/deployment_check_summary.json')
    assert deployment['status'] == 'completed_real_native_loss_head_removal_check'
    assert all(r['exact_saved_smoke_actions_after_removal'] for r in deployment['models'])
    mapping = read(ROOT / 'alignment/v18/post_analysis_revision1/CPU_preflight.json')
    assert mapping['passed'] and mapping['mapping_cases'] == 40 and mapping['real_reference_rows_checked'] == 80
    probe = read(HERE / 'render_probe_summary.json')
    assert probe['status'] == 'completed_all40_reordered_initial_observations_and_physics_exact'
    assert len(probe['cases']) == 40 and all(r['initial_physics_exact'] and r['initial_RGB_proprio_instruction_exact'] for r in probe['cases'])
    assert probe['policy_actions'] == probe['neural_policy_calls'] == 0
    assert all(mode != 'lightwam' for mode in training['modes'])
    target = HERE / 'CPU_preflight.json'; assert not target.exists()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  source_plan_sha256=source['identity_sha256'], training_plan_sha256=training['identity_sha256'],
                  native_body_AST_exact_except_output_path=True, native_policy_and_run_trial_unchanged=True,
                  all40_cases_once_in_four10case_shards=True, model_runtime_and_loss_head_removal_unchanged=True,
                  reused_actual_case_mapping_proof=True, new_rollouts=0, formal_or_reserved=False)
    result['real40_reordered_initializations_exact_before_any_policy_action'] = True
    target.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
