"""Relate each archived background failure to goal events on the matched clean start."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
STAGES = {
    'no_finger_contact': '没有手指碰到目标物体',
    'contact_without_sustained_bilateral': '碰到物体，未持续双指闭合',
    'bilateral_without_2cm_lift': '持续双指闭合，随后未抬高超过 2 cm',
    'bilateral_and_lift_without_placement': '双指闭合并抬高，仍未放到目标位置',
    'achieved_then_lost': '达到目标位置，结束时又丢失',
    'fixture_only': '物体放置都满足，只缺夹具状态',
    'paired_clean_failed': '配对 clean 也失败，无法给出成功顺序',
    'tied_clean_order': 'clean 首次达成时间相同，保留并列',
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def dump_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def collect(cohort):
    lock = json.loads((HERE / 'plan.json').read_text())
    lock_hash = digest(HERE / 'plan.json')
    arms = lock['cohorts'][cohort]
    paths = sorted((HERE / cohort).glob('task_*/completed.json'))
    outcomes = {}
    sources = {}
    tasks = set()
    for file in paths:
        rec = json.loads(file.read_text())
        task = rec['task']
        assert rec['cohort'] == cohort and rec['plan'] == lock_hash and task not in tasks
        tasks.add(task)
        table = file.with_name('goals.csv')
        assert digest(table) == rec['goals_sha256']
        sources[str(file)] = digest(file)
        expected = {(arm, case) for arm in arms for case in lock['by_task'][str(task)]}
        grouped = defaultdict(dict)
        for row in read_csv(table):
            goals = grouped[row['arm'], row['case']]
            assert row['goal'] not in goals
            goals[row['goal']] = row
        assert set(grouped) == expected and len(rec['traces']) == len(expected)
        for trial in rec['traces']:
            key = trial['arm'], trial['case']
            assert key not in outcomes and key in expected
            path = Path(trial['trace'])
            data = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
            assert sha256(data).hexdigest() == trial['raw_sha256'] and trial['initial_sim_max_delta'] < 1e-10
            goals = grouped[key]
            assert all(int(r['steps']) == trial['steps'] and bool(int(r['success'])) == trial['success'] for r in goals.values())
            assert all(int(r['retained']) for r in goals.values()) == trial['success']
            outcomes[key] = goals
    if tasks != set(range(10)):
        raise SystemExit(f'Awaiting complete task receipts: {sorted(set(range(10)) - tasks)}')
    return arms, outcomes, sources


def analyze(cohort):
    arms, cases, sources = collect(cohort)
    histfile = HERE.parent / 'common_failure_historical_CPU_7532660/case_outcomes.csv'
    hist = {}
    for r in read_csv(histfile):
        n = int(r['historical_success_count'])
        assert hist.setdefault(r['case_id'], n) == n
    sources[str(histfile)] = digest(histfile)
    rows = []
    predicates = []
    counts = {}
    for arm in arms:
        for (name, cid), goals in sorted(cases.items()):
            first = next(iter(goals.values()))
            if arm != name or first['category'] == 'Clean':
                continue
            clean_id = 'clean_t%02d_i%02d' % (int(first['task']), int(first['start']))
            clean = cases[arm, clean_id]
            assert goals.keys() == clean.keys()
            missing = [g for g in goals if goals[g]['retained'] == '0']
            place = [g for g in missing if goals[g]['placement'] == '1']
            clean_ok = all(r['retained'] == '1' for r in clean.values())
            earliest = []
            if not missing:
                stage = 'succeeded'
            elif not clean_ok:
                stage = 'paired_clean_failed'
            elif not place:
                stage = 'fixture_only'
            else:
                earliest_frame = min(int(clean[g]['first_achieved']) for g in place)
                earliest = [g for g in place if int(clean[g]['first_achieved']) == earliest_frame]
                stage = goals[earliest[0]]['stage'] if len(earliest) == 1 else 'tied_clean_order'
            for g in missing:
                predicates.append(dict(arm=arm, case=cid, goal=g, condition=goals[g]['stage'],
                                       retained_in_clean=int(clean[g]['retained']), clean_case=clean_id))
            rows.append(dict(arm=arm, case=cid, clean=clean_id, paired_clean_success=int(clean_ok),
                             background_success=int(not missing), historical_success_count=hist[cid],
                             placements_retained=sum(int(r['retained']) for r in goals.values() if r['placement']=='1'),
                             missing_placements=len(place), missing_fixture=len(missing)-len(place),
                             missing_goals=' | '.join(missing), earliest_goals=' | '.join(earliest),
                             earliest_stages=' | '.join(goals[g]['stage'] for g in earliest), stage=stage))
        subset = [r for r in rows if r['arm'] == arm]
        assert len(subset) == 40 and len({r['clean'] for r in subset}) == 20
        counts[arm] = Counter(r['stage'] for r in subset)
    lines = ['# 同起点的背景失败发生在哪一步', '',
             '每个策略覆盖 20 条 clean 和 40 条背景轨迹。每个 clean 起点对应两种背景。逐步重放已执行的动作，核对初始物理状态、结束步、任务结果和轨迹哈希。', '',
             '遇到多个未满足的放置目标时，按配对成功 clean 轨迹实际首次达成的先后顺序取最早一项。这个顺序仅用作定位参照。双指接触要求至少连续三步闭合，高度以物体初始高度为零点。', '',
             '| 背景案例 | ' + ' | '.join(arms) + ' |', '|---|' + '---:|' * len(arms)]
    for stage, label in {'succeeded': '成功', **STAGES}.items():
        lines.append('| ' + label + ' | ' + ' | '.join(str(counts[a][stage]) for a in arms) + ' |')
    historical_counts = {}
    for arm in arms:
        subset = [r for r in rows if r['arm']==arm and r['historical_success_count']==0]
        historical_counts[arm] = Counter(r['stage'] for r in subset)
    lines += ['', '在历史策略共同失败的背景开局中，每个策略有 '+str(sum(historical_counts[arms[0]].values()))+' 个配对案例。逐例表保留历史成功次数，下面单独列出这个已暴露的交集。',
              '', '| 历史共同失败案例 | ' + ' | '.join(arms) + ' |', '|---|' + '---:|' * len(arms)]
    for stage, label in {'succeeded': '本次成功', **STAGES}.items():
        if any(historical_counts[a][stage] for a in arms):
            lines.append('| ' + label + ' | ' + ' | '.join(str(historical_counts[a][stage]) for a in arms) + ' |')
    lines.extend(['', '主表格子按案例计数，每列合计 40。观察能定位丢失的任务步骤，无法单独证明视觉定位、动作规划或抓取控制中的因果机制。',
                  '', '[逐例及 clean 参照](cases.csv) · [全部缺失目标](missing_goals.csv)'])
    destination = HERE / (cohort + '_report')
    with TemporaryDirectory(dir=HERE) as temp:
        tmp = Path(temp)
        dump_csv(tmp/'cases.csv', rows)
        dump_csv(tmp/'missing_goals.csv', predicates)
        (tmp/'findings.md').write_text('\n'.join(lines) + '\n')
        result = dict(arms=arms, counts=counts, historical_counts=historical_counts, source_hashes=sources, plan=digest(HERE/'plan.json'),
                      new_policy_rollouts=0, paired_background_rows=len(rows),
                      outputs={p.name:digest(p) for p in tmp.iterdir()})
        (tmp/'verified.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        if destination.exists():
            assert all(digest(destination/p.name)==digest(p) for p in tmp.iterdir())
        else:
            tmp.rename(destination)
    print((destination/'findings.md').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', choices=('controls','teacher'))
    analyze(parser.parse_args().cohort)
