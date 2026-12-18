import csv,json,sys
from pathlib import Path
def confusion(q):
    return dict(n=len(q),flag_missing=sum(v['narrow'] and not v['recent'] for v in q),
        flag_held=sum(v['narrow'] and v['recent'] for v in q),
        clear_missing=sum(not v['narrow'] and not v['recent'] for v in q),
        clear_held=sum(not v['narrow'] and v['recent'] for v in q))
def run(out):
    trials=[json.loads(s) for t in range(10) for s in (out/f'task_{t}/audit.jsonl').read_text().splitlines()]
    assert len(trials)==len({r['episode'] for r in trials})==70 and sum(r['success'] for r in trials)==53
    checks=[];first=[];any_missing=0
    for r in trials:
        q=[dict(episode=r['episode'],donor_episode=r['source'],whole_task=r['success'],**v) for v in r['checks']]
        checks.extend(q);flags=[v for v in q if v['narrow']]
        if flags:first.append(flags[0])
        any_missing+=any(not v['recent'] for v in q)
    with (out/'checks.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
    stats=dict(valid_starts=70,coverage=sum(bool(r['checks']) for r in trials),episodes_with_a_missing_check=any_missing,
        per_check=confusion(checks),first_flags=confusion(first),
        first_flag_prior_acquisition=sum(v['ever'] for v in first),
        first_flag_eventually_success=sum(v['whole_task'] for v in first),
        missing_event_types={'previously_held':sum(v['ever'] and not v['recent'] for v in checks),'no_prior_contact_in_window':sum(not v['ever'] for v in checks)})
    (out/'verified.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':run(Path(sys.argv[1]))
