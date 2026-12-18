"""Review prelocked15k endpoint only after independent restore/sampler verification."""
from pathlib import Path
import collections
import json
import statistics
import subprocess
from v33.common import ROOT,now,sha,digest,write

BASE=Path(__file__).resolve().parent
RUN=ROOT/'alignment/v45'

def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    path=RUN/'main_endpoint_15000_verified.json';proof=json.loads(path.read_text())
    assert proof['status']=='completed' and proof['target']==15000
    assert str(proof['training_job'])=='7092964' and str(proof['CPU_job'])=='7092965'
    assert proof['all340_parameters_optimizer_RNG_nextupdate_verified'] and proof['native_sampler_label_and_mask_free']
    raw=subprocess.check_output(['sacct','-j','7092964,7092965','-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ['7092964','7092965']}
    assert len(states)==2 and all(s==['COMPLETED','0:0'] for s in states.values())
    paths={'motion':RUN/'outputs/motion_full15000_attempt0/warm_theia/seed0/validation_15000.json'}
    record=json.loads((ROOT/'alignment/v34/verification/baseline_15000_completed.json').read_text())
    restored=json.loads((ROOT/'alignment/v34/verification/baseline_15000_continuation.json').read_text())
    assert record['status']=='completed' and record['optimizer_updates']==15000
    assert record['exact_common_sampler'] and record['selected_equals_restore_tested_latest']
    assert record['train_validation_overlap']==[] and record['independent_common_C0']
    assert restored['status']=='completed' and restored['validation142_exact'] and restored['next_update_exact']
    p=Path(record['checkpoint']).parent/'validation_15000.json'
    assert record['evidence'][str(p)]==sha(p);paths['baseline']=p
    # The recovered ordinary-Theia lineage has a combined final audit, rather
    # than a separately published15k cross-job CPU proof. Do not invent one.
    historical=json.loads((ROOT/'alignment/v35/training_sufficiency_20000.json').read_text())
    patch=json.loads((ROOT/'alignment/v34/verification/patch_completed.json').read_text())
    assert patch['status']=='completed' and patch['actual_logged_updates']==20000 and patch['exact_sampler_match']
    assert patch['train_validation_overlap']==[] and patch['checkpoint']['independent_common_C0']
    assert any(r==dict(stop=15000,status='completed',updates=15000) for r in patch['segments'])
    matches=[Path(p) for p in historical['source_sha256'] if '/patch_full_to15000_' in p and p.endswith('/validation_15000.json')]
    assert len(matches)==1;paths['patch']=matches[0]
    assert historical['source_sha256'][str(matches[0])]==sha(matches[0])
    status=json.loads((matches[0].parent/'status.json').read_text())
    assert status['status']=='completed' and status['updates_completed']==15000
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference']==0
    assert status['inference_test']['exact_repeat']
    assert json.loads((matches[0].parent/'all_loss_restore.json').read_text())['passed']
    data={arm:json.loads(p.read_text()) for arm,p in paths.items()}
    keys=[s['sample'] for s in data['motion']['samples']]
    assert len(keys)==142 and all(v['episodes']==71 and v['windows']==142 and [s['sample'] for s in v['samples']]==keys for v in data.values())
    comparisons={}
    for arm in ['baseline','patch']:
        episodes=collections.defaultdict(lambda:dict(reference=[],motion=[]))
        for reference,motion in zip(data[arm]['samples'],data['motion']['samples']):
            assert reference['task_index']==motion['task_index']
            ep=reference['sample'].split(':')[0];episodes[ep]['reference'].append(reference['action_loss']);episodes[ep]['motion'].append(motion['action_loss'])
        rows=[dict(episode=ep,reference=statistics.mean(v['reference']),motion=statistics.mean(v['motion'])) for ep,v in sorted(episodes.items())]
        assert len(rows)==71
        comparisons[arm]=dict(episodes_lower=sum(r['motion']<r['reference'] for r in rows),episodes_higher=sum(r['motion']>r['reference'] for r in rows),
            relative_action_FM_percent=100*(data['motion']['mean_action_loss']/data[arm]['mean_action_loss']-1),all_episode_pairs=rows)
    result=dict(status='completed_CPU_verified_existing_logs',utc=now(),step=15000,training_episodes=proof['train_episodes'],
        unique_training_windows=proof['train_windows'],validation_episodes=71,validation_windows=142,
        action_FM={a:v['mean_action_loss'] for a,v in data.items()},motion_weighted_teacher_loss=data['motion']['mean_alignment_loss'],
        motion_uniform_teacher_loss=data['motion']['mean_uniform_alignment_loss'],reference_uniform_teacher_loss=data['patch']['mean_alignment_loss'],
        uniform_teacher_loss_relative_percent=100*(data['motion']['mean_uniform_alignment_loss']/data['patch']['mean_alignment_loss']-1),
        comparisons=comparisons,all_actual_this_segment_points=proof['points'],
        source_proof_sha256=sha(path),sources_sha256={str(p):sha(p) for p in paths.values()},plan_sha256=plan['identity_sha256'],
        new_GPU_compute=0,new_training_updates=0,new_rollouts=0,OOD_success=None,
        historical_patch_evidence_scope='Existing15k logged validation SHA bound by prior20k sufficiency analysis; combined20k audit checks all segment within-job restore and full142 sample order. A standalone15k cross-job CPU proof is unavailable; no new checkpoint restore is claimed.',
        interpretation='MotionvsuniformTheia primary matched same15kbudget/structure/teacher; baseline context. Weightedloss not ranked against uniform. Loss differences are not control benefits. Fixed20k endpoint and140development protocol unchanged.')
    assert not (BASE/'result.json').exists();write(BASE/'result.json',result)
    lines=['# Clean运动加权：15k独立核验后的匹配验证','',
        '| 设置 | 同142窗动作FM | 均匀Theia目标loss |','|---|---:|---:|',
        f"|无对齐基线|{data['baseline']['mean_action_loss']:.9f}|unavailable|",
        f"|普通Theia|{data['patch']['mean_action_loss']:.9f}|{data['patch']['mean_alignment_loss']:.9f}|",
        f"|运动加权Theia|{data['motion']['mean_action_loss']:.9f}|{data['motion']['mean_uniform_alignment_loss']:.9f}|",'',
        f"相对普通Theia，动作FM变化{comparisons['patch']['relative_action_FM_percent']:+.4f}%，71个独立验证episodes中较低{comparisons['patch']['episodes_lower']}、较高{comparisons['patch']['episodes_higher']}。共同均匀教师读出loss变化{result['uniform_teacher_loss_relative_percent']:+.3f}%；不是闭环成功率。",'',
        f"实际覆盖{proof['train_episodes']}训练episodes/{proof['train_windows']}不同窗口。全部340张量、optimizer/RNG/下一更新、原生采样及无教师/权重输入推理通过。",'',
        '普通Theia使用既有15k验证日志，其哈希受旧20k学习曲线报告约束；总20k核验检查所有分段的作业内恢复和142窗协议。未发现单独的15k跨作业CPU核验证书，不声称本次新增该项恢复。', '',
        '固定20k训练和140条开发评测继续，不依据中间loss选择更有利的checkpoint。独立71验证episodes不进入训练；没有本轮新OOD成绩。', '',
        '[全部真实验证点、71episode配对与来源哈希](result.json)', '']
    (BASE/'findings.md').write_text('\n'.join(lines))
    write(BASE/'completed.json',dict(status='completed',utc=now(),result_sha256=sha(BASE/'result.json'),source_GPU=7092964,source_CPU=7092965))
    print(json.dumps({k:v for k,v in result.items() if k not in ['comparisons','all_actual_this_segment_points','sources_sha256']},indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_review_no_training_or_evaluation_impact',utc=now(),error=traceback.format_exc()))
        raise
