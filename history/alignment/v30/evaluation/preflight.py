import ast
import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
from v21.evaluation.preflight import function
from v26.evaluation.revision2.preflight import guard_test
from .common import EV, ROOT, BASE, HERE, MODE, NATIVE_MODE, read, source_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training, old, source = source_gate()
    guard_test()
    path=ROOT/'alignment/v7/evaluate.py'; syntax=ast.parse(path.read_text())
    node=next(n for n in syntax.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_model')
    native=''.join(path.read_text().splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    adapt=function(ROOT/'alignment/v18/evaluation/evaluator.py','adapt_native_source')
    shard=function(ROOT/'alignment/v18/evaluation_sharded/evaluator.py','adapt_shard_source')
    ast.parse(shard(adapt(native)))
    own=ast.parse((HERE/'evaluator.py').read_text());run=next(n for n in own.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    value=next(n.value for n in run.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source' for t in n.targets))
    assert ast.unparse(value)=='adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))'
    factory=function(HERE/'evaluator.py','runtime')
    factory.__globals__.update(old_runtime=lambda *args:SimpleNamespace(initialization={'old_native':'retained'}),
        read=read,BASE=BASE,MODE=MODE,NATIVE_MODE=NATIVE_MODE,original_write=lambda *args:None)
    fake=factory(Path('/tmp/v30_CPU_factory_no_model_write'),MODE)
    expected=dict(old_native='retained',experiment='v30_native_sampled_action_alignment',
        v30_training_plan_sha256=training['identity_sha256'],sampled_action_weight=training['alignment_weight'],
        sampled_action_teacher='Moving detached clean native4-step preclip normalized action, loss-only',
        native_sampling_and_postprocess_unchanged=True,actual_actor_memory_layers_unchanged=True, auxiliary_action_LoRA_direct_gradient=False, main_action_LoRA_trainable=True)
    assert fake.initialization==expected
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_plan_sha256=source['identity_sha256'],training_plan_sha256=training['identity_sha256'],
        previous_reference80_audit_reused=True,reference_hashes_rechecked=True,
        original_native_evaluation_body_unchanged=True,new_factory_checkpoint_identity_CPU_checked=True,
        canonical_guard_adversarial_checks_passed=True,actual_original_control_rollouts_repeated=0,
        new_GPU_jobs=0,new_policy_rollouts=0,formal_or_reserved=False)
    with (EV/'CPU_preflight.json').open('x') as f:json.dump(proof,f,indent=2)
    print(proof,flush=True)


if __name__ == '__main__':
    main()
