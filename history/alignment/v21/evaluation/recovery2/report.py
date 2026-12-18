"""Original E565 statistics, strict canonical cases, all actual GPU segments."""
import copy
import inspect
import json
import os
from pathlib import Path
from v21.evaluation import report as native
from v21.evaluation.post_analysis_revision1.report import adapt
from v21.training_common import completed
from .common import HERE, gate, read, sha, case_out


def main():
    plan = gate()
    jobs = read(HERE / 'jobs.json')
    completed(jobs['GPU'])
    proof = read(HERE / 'GPU_result.json')
    assert proof['passed'] and proof['GPU_job'] == jobs['GPU'] and proof['plan_sha256'] == plan['identity_sha256']
    assert len(proof['cases']) == 2 and all(r['first_input_exact'] and r['initial_physics_exact'] for r in proof['cases'])
    for row in proof['cases']:
        assert row['checkpoint_restore']['passed'] and row['checkpoint_restore']['tensors'] == 336
    overrides = {(s['mode'], s['case_id']): s for s in plan['slots']}
    r1jobs = read(HERE.parent / 'recovery1/jobs.json')['jobs']
    overlay = copy.deepcopy(read(HERE.parent / 'jobs.json'))
    postcheck_failed = set()
    for mode, shard in [('native_official_aug', 3), ('native_official_memory', 0)]:
        job = r1jobs[mode][str(shard)]['GPU']
        postcheck_failed.add(job)
        overlay['jobs'][mode][str(shard)]['GPU'] = job

    def ledger_read(path):
        return copy.deepcopy(overlay) if Path(path).resolve() == (HERE.parent / 'jobs.json').resolve() else native.read(path)

    def qualify_shard_job(job):
        if job['job_id'] in postcheck_failed:
            assert job['state'] == 'FAILED' and job['exit_code'] == '1:0'
        else:
            assert job['state'] == 'COMPLETED' and job['exit_code'] == '0:0'

    def canonical_case_folder(out, case, mode):
        slot = overrides.get((mode, case['case_id']))
        return (case_out(slot) if slot else Path(out)) / case['suite'] / case['case_id']

    def audited_case(selected, spec, out, case):
        slot = overrides.get((spec['mode'], case['case_id']))
        return native.audit_case(selected, spec, case_out(slot) if slot else out, case)

    def append_extra_costs(costs):
        for job_id in ['6920460', '6920461', jobs['GPU']]:
            row = native.account(job_id)
            assert row['job_id'] not in {r['job_id'] for r in costs}
            if job_id == jobs['GPU']:
                assert row['state'] == 'COMPLETED' and row['exit_code'] == '0:0'
                row['scope'] = 'Two preselected noncanonical clean starts corrected; old attempts preserved'
            else:
                assert row['state'] == 'FAILED' and row['exit_code'] == '1:0'
                row['scope'] = 'Original renderer EOF segment, no cost discarded'
            costs.append(row)
        assert len(costs) == len({r['job_id'] for r in costs}) == 14

    source = adapt(inspect.getsource(native.main))
    old = "            assert job['state'] in ['COMPLETED', 'TIMEOUT']\n            if job['state'] == 'COMPLETED':\n                assert job['exit_code'] == '0:0'"
    assert source.count(old) == 1
    source = source.replace(old, '            qualify_shard_job(job)')
    old = "alias, actual = parent / case['case_id'], (out / case['suite'] / case['case_id']).resolve()"
    assert source.count(old) == 1
    source = source.replace(old, "alias, actual = parent / case['case_id'], canonical_case_folder(out, case, mode).resolve()")
    old = "    assert len(costs) == len({r['job_id'] for r in costs}) == 11"
    assert source.count(old) == 1
    source = source.replace(old, old + '\n    append_extra_costs(costs)')
    old = 'One smoke job once + two full5000 + eight evaluation jobs; optional142 validation separately, old v16 not recharged'
    assert source.count(old) == 1
    source = source.replace(old, 'Smoke once + two full5000 + six initial completed shards + two completed-data/postcheck-failed resume segments + two original EOF-failed segments + one two-case canonical correction;142 separate; old v16 not recharged')
    namespace = dict(vars(native), read=ledger_read, audit_case=audited_case,
        qualify_shard_job=qualify_shard_job, canonical_case_folder=canonical_case_folder,
        append_extra_costs=append_extra_costs)
    exec(compile(source, 'v21_E565_exact_outcomes_canonical_two_case_overlay_explicit_accounting', 'exec'), namespace)
    namespace['main']()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], recovery_plan_sha256=plan['identity_sha256'],
        summary_sha256=sha(HERE.parent / 'summary.json'), valid_new_trials=80, strict_matched_starts=80,
        original_completed_noncanonical_trials=2, original_aborted_partial_trials=2,
        total_new_trial_attempts=84, original_records_untouched=True,
        corrected_cases=proof['cases'], R1_native_completed_but_postcheck_FAILED_jobs=sorted(postcheck_failed),
        unchanged_statistics_priority_bootstrap_and_case_weights=True,
        no_success_based_repeats=True, no_new_training=True,
        latency='R1 shards measure nine new cases each; two R2 cases separately stored in GPU_result. No pooled medians.',
        limits='Raw RGB differs in original failed-node attempts; precise rendering cause unresolved. Canonical reruns are a protocol correction, not method improvement.')
    with (HERE / 'completed_report.json').open('x') as f: f.write(json.dumps(result, indent=2) + '\n')
    with (HERE.parent / 'report.md').open('a') as f:
        f.write('\n\n严格配对修正：原两个失败分片各有一条已完成clean案例的首图像哈希与锁定v16对照不同；'
                '物理状态和proprio相同，视频外观差异较小但MP4不能代替原RGB。按全部首图像不匹配规则固定这两条，'
                '各额外执行一次，原记录字节不变并单独保留。最终80条严格匹配＝60条原完整＋18条恢复＋2条输入修正。'
                '另有2条原非canonical完整、2条原中断尝试，总84次尝试。R1两GPU实际完成案例但在严格后检失败；'
                '所有四段FAILED分配和新修正GPU都计费，不能说全部Slurm作业成功。原渲染差异根因仍未知。\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
