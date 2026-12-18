"""Audit a fixed completed OOD prefix, without promoting it to a full result."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from .common import BASE, ROOT, digest, done, read, sha, write


def audit(last_shard):
    assert 1 <= last_shard <= 6
    development = BASE/'development'
    p = read(development/'plan.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for path, expected in p['sources'].items():
        assert sha(path) == expected, path
    training = read(BASE/'training_verified.json')
    done(training['audit_job'])
    assert training['completed'] and training['plan'] == p['training_plan']
    assert training['result']['checkpoint'] == p['point']['receipt']
    contract = read(BASE/'development_contract.json')
    assert p['cases'] == contract['case_ids'] and p['protocol'] == contract['protocol_sha256']
    parent_path = ROOT/'alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
    parent = read(parent_path)
    assert parent['checkpoints']['candidate'] == p['parent_sha256']
    parent_by = {r['case_id']:r for r in parent['rows']}
    assert len(parent_by) == len(parent['rows']) == 140
    sources = {str(path):sha(path) for path in (development/'plan.json', BASE/'training_verified.json', parent_path)}
    rows, accounting = [], {}
    native = ROOT/'alignment/v216_contact_direct/development/matched_native'
    for shard in range(1,last_shard+1):
        candidate_path = development/f'verified_shard{shard}.json'
        native_path = native/f'verified_shard{shard}.json'
        proof, other = read(candidate_path), read(native_path)
        done(proof['job'])
        done(other['job'])
        accounting[proof['job']] = subprocess.check_output(['sacct','-X','-n','-P','-j',proof['job'],
                '-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,NodeList'],text=True).strip()
        assert proof['eval_plan_sha256'] == p['identity_sha256']
        sources[str(candidate_path)], sources[str(native_path)] = sha(candidate_path), sha(native_path)
        a,b = proof['rows'],other['rows']
        expected = p['cases'][20*shard:20*(shard+1)]
        assert len(a) == len(b) == 20
        assert [r['case_id'] for r in a] == [r['case_id'] for r in b] == expected
        for new, control in zip(a,b):
            initial = parent_by[new['case_id']]
            assert new['arm'] == 'joint_current_kv' and control['arm'] == 'contact_native_15k'
            assert new['checkpoint_sha256'] == p['point']['receipt']['sha256']
            assert control['checkpoint_sha256'] == p['matched_native_sha256']
            assert new['protocol_sha256'] == control['protocol_sha256'] == initial['protocol_sha256'] == p['protocol']
            assert new['suite'] == control['suite'] == initial['suite'] == 'plus'
            assert new['category'] == control['category'] == initial['category']
            assert new['task_index'] == control['task_index'] == initial['task_index']
            rows.append(dict(case_id=new['case_id'],task_index=new['task_index'],category=new['category'],
                candidate_success=new['success'],matched_success=control['success'],parent_success=initial['candidate'],
                candidate_steps=new['steps'],matched_steps=control['steps'],parent_steps=initial['candidate_steps'],
                candidate_gpu=proof['job'],candidate_checkpoint=p['point']['receipt']['sha256'],
                matched_checkpoint=p['matched_native_sha256'],parent_checkpoint=p['parent_sha256'],protocol_sha256=p['protocol']))
    count = 20*last_shard
    assert len(rows) == len({r['case_id'] for r in rows}) == count
    assert [r['case_id'] for r in rows] == p['cases'][20:20+count]
    metrics = {}
    for group in ('OOD','Light Conditions','Background Textures','Sensor Noise'):
        subset = rows if group == 'OOD' else [r for r in rows if r['category'] == group]
        assert subset
        m = dict(cases=len(subset), **{name+'_successes':sum(r[name+'_success'] for r in subset)
                                       for name in ('candidate','matched','parent')})
        for other in ('matched','parent'):
            m['wins_vs_'+other] = [r['case_id'] for r in subset if r['candidate_success'] and not r[other+'_success']]
            m['losses_vs_'+other] = [r['case_id'] for r in subset if r[other+'_success'] and not r['candidate_success']]
            assert m['candidate_successes']-m[other+'_successes'] == len(m['wins_vs_'+other])-len(m['losses_vs_'+other])
        metrics[group] = m
    return dict(utc=datetime.now(timezone.utc).isoformat(),status='completed_fixed_OOD_prefix_only',
                cases=count,remaining_OOD_cases=120-count,metrics=metrics,rows=rows,source_sha256=sources,
                actual_completed_gpu_accounting=accounting,
                task_case_counts={str(t):sum(r['task_index'] == t for r in rows) for t in sorted({r['task_index'] for r in rows})},
                scope='Preordered exposed development prefix; not an unseen final or full LIBERO-Plus benchmark.',
                full_OOD_success_rate=None if count<120 else metrics['OOD']['candidate_successes']/120,
                new_rollouts_by_analysis=0,new_optimizer_updates=0)


def main():
    parser = ArgumentParser()
    parser.add_argument('--last-shard',type=int,choices=range(1,7),required=True)
    args = parser.parse_args()
    # All checks precede output creation. Missing/running shards stay missing.
    result = audit(args.last_shard)
    out = BASE/'development/partial_reviews'/f'first{result["cases"]:03d}'
    out.mkdir(parents=True,exist_ok=False)
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    result['analysis_source_sha256'] = sha(out/'source_at_execution.py')
    write(out/'summary.json',result)
    with (out/'paired_rollouts.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(result['rows'][0]))
        writer.writeheader()
        writer.writerows(result['rows'])
    lines = [f'# 原顺序前{result["cases"]}个OOD：已完成配对的开发子集','',
             '原冻结调度器已逐case审核相应分片；本工具另外核对真实Slurm完成、case顺序、checkpoint/protocol、三个策略的配对及来源SHA。没有根据成败挑选case，没有新增rollout。', '',
             '| 范围 | 共同10k | 匹配无新增KV15k | 当前KV15k |','|---|---:|---:|---:|']
    for group,m in result['metrics'].items():
        n = m['cases']
        lines.append('| '+group+' | '+' | '.join(f'{100*m[k]/n:.1f}% ({m[k]}/{n})'
                     for k in ('parent_successes','matched_successes','candidate_successes'))+' |')
    for other in ('matched','parent'):
        m = result['metrics']['OOD']
        lines += ['',f'相对{other}：新增成功{len(m["wins_vs_"+other])}例、失去成功{len(m["losses_vs_"+other])}例。',
                  '新增成功：'+(', '.join(m['wins_vs_'+other]) or '无')+'。',
                  '失去成功：'+(', '.join(m['losses_vs_'+other]) or '无')+'。']
    lines += ['',f'尚余{result["remaining_OOD_cases"]}个固定OOD案例。上述类别分母仅属于当前前缀，不称全类别40case结果；任务覆盖计数保留在summary。它不是未见正式测试或完整LIBERO-Plus。', '',
              '原控制模型结果复用，不能算新的独立seed。少量得失或loss下降不构成普遍OOD收益证据。', '',
              '[逐case原始配对](paired_rollouts.csv) · [来源SHA、真实GPU成本及全部指标](summary.json)。','']
    (out/'findings.md').write_text('\n'.join(lines))
    print('FIXED_OOD_PREFIX_AUDITED',result['cases'],result['metrics']['OOD'],str(out),flush=True)


if __name__ == '__main__':
    main()
