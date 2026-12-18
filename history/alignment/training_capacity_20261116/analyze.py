"""Measure finished cold-head stages; assess larger budgets without admitting them."""
from pathlib import Path
import collections
import json
import os
import statistics
import subprocess
import numpy as np
from v33.common import ROOT, now, sha, digest, write
from v6.data import Windows

BASE=Path(__file__).resolve().parent


def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    proofs={name:json.loads((ROOT/name).read_text()) for name in plan['completed_stage_proofs']}
    ids={str(p[k]) for p in proofs.values() for k in ['training_job','CPU_job']}
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    accounting={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3]))
        for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(accounting)==ids and all(v['state']=='COMPLETED' and v['exit_code']=='0:0' for v in accounting.values())
    stages=[];source_hashes={}
    for name,proof in proofs.items():
        assert proof['status']=='completed' and proof['target']-proof['start']==10000
        out=Path(proof['checkpoint']).parent
        path=out/'updates.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(proof['start']+1,proof['target']+1))
        seconds=[r['seconds'] for r in rows];allocated=accounting[str(proof['training_job'])]['seconds']
        assert all(np.isfinite(seconds)) and min(seconds)>=0
        source_hashes[str(path)]=sha(path)
        stages.append(dict(arm=proof['arm'],start=proof['start'],target=proof['target'],updates=len(rows),
            actual_allocated_GPU_seconds=allocated,sum_logged_update_seconds=sum(seconds),
            unpartitioned_seconds=allocated-sum(seconds),
            unpartitioned_scope='Includes dataset.get, initialization, validation, save/restore/probe and scheduler overhead; not isolated IO or idle GPU.',
            logged_update_seconds_p50=float(np.percentile(seconds,50)),
            logged_update_seconds_p95=float(np.percentile(seconds,95)),
            allocated_seconds_per_update=allocated/len(rows),checkpoint_bytes=proof['checkpoint_bytes'],
            source_proof=name,source_proof_sha256=sha(ROOT/name)))
    data=Windows('train');val=Windows('validation')
    train_ids={e['episode_index'] for e in data.episodes};val_ids={e['episode_index'] for e in val.episodes}
    assert len(train_ids)==308 and len(val_ids)==71 and not train_ids&val_ids
    unique=set();episodes=set();tasks=collections.Counter();coverage=[]
    for index in range(100000):
        spec=data.spec(index);unique.add((spec['episode_index'],spec['frame']));episodes.add(spec['episode_index']);tasks[spec['task_index']]+=1
        if index+1 in plan['coverage_steps']:
            coverage.append(dict(updates=index+1,independent_train_episodes=len(episodes),
                distinct_windows=len(unique),window_reexposures=index+1-len(unique),task_updates=dict(tasks)))
    cost=json.loads((ROOT/'alignment/v50/control_smoke16_verified.json').read_text())['teacher_training_cost']
    teacher_per_image=cost['encoding_seconds']/cost['actual_encoded_images']
    max_per_update=max(s['allocated_seconds_per_update'] for s in stages)
    segment_projections=[]
    for count in plan['segment_projection_updates']:
        scaled=count*max_per_update
        extra_teacher=count*4*teacher_per_image
        segment_projections.append(dict(updates=count,old_worst_allocated_stage_scaled_seconds=scaled,
            worst_case_four_fresh_teacher_images_per_update_extra_seconds=extra_teacher,
            combined_with_20percent_margin_seconds=1.2*(scaled+extra_teacher),
            under_16hour_job_limit=1.2*(scaled+extra_teacher)<16*3600))
    forecast=json.loads((ROOT/'alignment/storage_forecast_20261116/result.json').read_text())
    # This is conditional, not a current measurement or a reservation. The old
    # transient term can be removed only after old training/save activity ends.
    after_committed_final=forecast['forecast_upper_bytes']-forecast['concurrent_checkpoint_transient_reserve_bytes']+6_000_000_000
    raw_sizes=[s['checkpoint_bytes'] for s in stages if s['arm'] in ['scratch_baseline','full_head_theia']]
    max_size=max(raw_sizes)
    endpoint_reserve=4*(max_size+200_000_000)
    extra_cache_growth_existing_assumption='unavailable beyond50000; no persistent target growth is required for a future RAM/read-only-cache teacher, but it is not yet qualified on the cold-head continuation.'
    storage=dict(conditional_after_all_committed_final_no_old_transients_bytes=after_committed_final,
        raw75k100k_two_arms_four_new_checkpoints_with_200MB_each=endpoint_reserve,
        with_one_new_save_transient_bytes=after_committed_final+endpoint_reserve+max_size+200_000_000,
        with_two_new_save_transients_bytes=after_committed_final+endpoint_reserve+2*(max_size+200_000_000),
        cap_bytes=400000000000,teacher_disk_growth_if_unchanged=extra_cache_growth_existing_assumption,
        forecast_not_actual_peak=True,conditional_on_all_committed_outputs_and_no_other_new_team_files=True)
    result=dict(status='completed_existing_logs_and_CPU_sampling_only',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],stages=stages,scheduler=accounting,deterministic_coverage=coverage,
        segment_time_projections=segment_projections,teacher_example_seconds_per_encoded_image=teacher_per_image,
        teacher_timing_scope='Warm-native16 qualification includes304 actualencodes; estimate only, not a cold-head no-disk throughput benchmark.',
        storage_scenarios=storage,sources_sha256=source_hashes,
        next_gate='Actual50k independent audits and late validation improvement first; renewed whole-shared inventory and real zero-disk teacher parity/throughput qualification before any larger training admission. No100k admission from this report.',
        previous_goal_turn='progress: completed independent GPU/CPU512 analysis plus actual new deployment and frozen conditional main chain; not merely planning.',
        new_GPU_compute=0,new_training=0,new_rollouts=0,larger_training_admitted=False)
    write(BASE/'result.json',result)
    lines=['# 从头动作头：实际吞吐与更长训练的容量核算','','只读取已完成10k分段和固定CPU采样；没有启动新训练，也没有看新50k闭环结果。','',
        '| 分支 | 分段 | 实际GPU小时 | 更新日志秒数/总分配秒数 | checkpoint GB |','|---|---|---:|---:|---:|']
    for s in stages:lines.append(f"|{s['arm']}|{s['start']}–{s['target']}|{s['actual_allocated_GPU_seconds']/3600:.3f}|{s['sum_logged_update_seconds']:.0f}/{s['actual_allocated_GPU_seconds']}|{s['checkpoint_bytes']/1e9:.3f}|")
    lines+=['','日志之外的时间包括数据读取、初始化、验证、保存恢复、采样检查等，不能全部叫IO或GPU空转。','','| 更新预算 | 不同训练窗口 | 覆盖episodes | 重复曝光窗口次数 |','|---|---:|---:|---:|']
    for c in coverage:lines.append(f"|{c['updates']}|{c['distinct_windows']}|{c['independent_train_episodes']}|{c['window_reexposures']}|")
    lines+=['','100k不是100k独立示范。采样覆盖只说明预定数据量，不代表已经训练完成或需要继续训练。','','| 新分段更新数 | 按已完成最慢分段缩放，加4张/步全新教师编码和20%余量 | 小于16小时 |','|---|---:|---|']
    for p in segment_projections:lines.append(f"|{p['updates']}|{p['combined_with_20percent_margin_seconds']/3600:.3f}小时|{p['under_16hour_job_limit']}|")
    lines+=['','教师编码估计来自已完成warm-native资格，不是新cold-head实测。所有预测仍可能受文件系统和在线编码变化影响，不能当作实际作业时长。','',
        f"去除旧作业临时写入的条件终态基数约{after_committed_final/1e9:.3f}GB。两个raw分支若仅新增75k/100k四个永久checkpoint，含每个200MB余量，增加{endpoint_reserve/1e9:.3f}GB；另计一次完整保存临时文件时约{storage['with_one_new_save_transient_bytes']/1e9:.3f}GB，两次并发临时保存约{storage['with_two_new_save_transients_bytes']/1e9:.3f}GB。仍需实际重新盘点，旧临时项未结束时不能直接减去。",'',
        '沿用磁盘教师缓存到100k会新增多少文件：unavailable；原预测只覆盖50k。若未来使用只读旧缓存+有限RAM+缺失目标在线计算，可避免新增磁盘标签，但必须先实际核验标签/随机数/优化器恢复与吞吐。当前尚未实现或准入该cold-head续训。','',
        '下一步先完成既定50k和独立验证核验。只有后期验证仍有清楚进展，再按真实容量与≤16小时作业限制决定更长匹配预算；不依据50k OOD成功率挑参数或checkpoint。不设累计GPU小时上限，但不越400GB。', '', '[所有原始分段统计、采样覆盖、预测假设及来源](result.json)','']
    (BASE/'findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed',coverage=coverage,time=segment_projections,storage=storage),indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_analysis_no_training_impact',utc=now(),error=traceback.format_exc()))
        raise
