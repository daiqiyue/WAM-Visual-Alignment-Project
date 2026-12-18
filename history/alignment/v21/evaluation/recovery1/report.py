"""Unchanged E565 outcome analysis with explicit infra-resume ledger and cost."""
import copy
import inspect
import json
import os
from pathlib import Path
from v21.evaluation import report as native
from v21.evaluation.post_analysis_revision1.report import adapt
from v21.training_common import completed
from .common import HERE, gate, read, sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = gate()
    recovery = read(HERE / 'jobs.json')
    assert recovery['plan_sha256'] == plan['identity_sha256']
    original = read(HERE.parent / 'jobs.json')
    overlay = copy.deepcopy(original)
    proofs = []
    for slot in plan['slots']:
        mode, shard = slot['mode'], slot['shard']
        job = recovery['jobs'][mode][str(shard)]['GPU']
        completed(job)
        proof = read(HERE / f'{mode}_shard{shard}_GPU_result.json')
        assert proof['passed'] and proof['GPU_job'] == job
        assert proof['plan_sha256'] == plan['identity_sha256']
        assert proof['preserved_artifacts_byte_exact']
        overlay['jobs'][mode][str(shard)]['GPU'] = job
        proofs.append(proof)

    def ledger_read(path):
        if Path(path).resolve() == (HERE.parent / 'jobs.json').resolve():
            return copy.deepcopy(overlay)
        return native.read(path)

    def append_original_failed_costs(costs):
        for slot in plan['slots']:
            row = native.account(slot['original_GPU'])
            assert row['state'] == 'FAILED' and row['exit_code'] == '1:0'
            assert row['allocated_GPU_seconds'] == slot['original_failure']['allocated_GPU_seconds']
            assert row['job_id'] not in {r['job_id'] for r in costs}
            row['scope'] = 'Original aborted renderer segment; valid completed outcomes retained'
            costs.append(row)
        assert len(costs) == len({r['job_id'] for r in costs}) == 13

    source = adapt(inspect.getsource(native.main))
    needle = "    assert len(costs) == len({r['job_id'] for r in costs}) == 11"
    assert source.count(needle) == 1
    source = source.replace(needle, needle + '\n    append_original_failed_costs(costs)')
    old_scope = 'One smoke job once + two full5000 + eight evaluation jobs; optional142 validation separately, old v16 not recharged'
    assert source.count(old_scope) == 1
    source = source.replace(old_scope, 'One smoke once + two full5000 + eight successful evaluation segments + two original failed renderer segments;142 separately; old v16 not recharged')
    namespace = dict(vars(native), read=ledger_read,
                     append_original_failed_costs=append_original_failed_costs)
    exec(compile(source, 'v21_E565_identical_outcome_analysis_with_infra_resume_cost', 'exec'), namespace)
    namespace['main']()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        recovery_plan_sha256=plan['identity_sha256'], summary_sha256=sha(HERE.parent / 'summary.json'),
        valid_new_trials=80, aborted_incomplete_attempts=2,
        completed_outcomes_preserved_byte_exact=2, newly_completed_after_resume=18,
        original_failure_GPU_seconds=sum(r['original_failure']['allocated_GPU_seconds'] for r in plan['slots']),
        original_jobs_ledger_unchanged=True, native_outcome_rules_and_priority_unchanged=True,
        recovery_proofs=proofs,
        latency_limit='Recovered shard timings cover only nine new trials; one reused trial excluded. Original aborted-segment timings unavailable. No pooled median.',
        root_cause='Original renderer termination unproven; successful resume is not proof of hardware cause',
        no_completed_policy_failure_rerun=True, no_training=True)
    with (HERE / 'completed_report.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    with (HERE.parent / 'report.md').open('a') as stream:
        stream.write('\n\n恢复说明：两个原分片因渲染进程EOF/BrokenPipe终止；原根因未证实。'
            '62条有效结果保留，仅恢复18条未完成案例；两条中断尝试另记，所有真正520步失败保留。'
            '原两段失败GPU739＋1254秒和恢复费用均计一次。恢复分片时延仅覆盖9条新案例，'
            '不含复用的1条；不把分片中位数合并成全局中位数。\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
