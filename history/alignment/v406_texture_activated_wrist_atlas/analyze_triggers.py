"""Group completed rollout results by actual correction and earlier texture detection."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import now, sha, write
from . import development as candidate


def totals(rows):
    return dict(cases=len(rows), native=sum(r['native_success'] for r in rows),
                candidate=sum(r['success'] for r in rows),
                gains=[r['case'] for r in rows if r['success'] and not r['native_success']],
                losses=[r['case'] for r in rows if r['native_success'] and not r['success']],
                distinct_actions=sum(r['entire_action_array_changed'] for r in rows),
                episodes_with_edits=sum(r['wrist_changed_chunks']>0 for r in rows),
                edited_chunks=sum(r['wrist_changed_chunks'] for r in rows),
                total_planning_chunks=sum(r['actual_seed_count'] for r in rows))


def run(input_file):
    read=candidate.study.read
    observed=read(input_file)
    anchor=candidate.BASE.parent/'v398_texture_rank_routing/archived_routing_readback.json'
    proposed=read(anchor)
    rules={r['case']:r for r in proposed['rows']}
    rows=observed['rows']
    for row in rows:
        gate=rules[row['case']]
        assert gate['category']==row['category']
        assert bool(gate['v184_success'])==row['native_success']
        row['outside_static_texture_envelope']=gate['route']=='v119'
    names=('Plus','Clean','Background Textures','Light Conditions','Sensor Noise')
    report={}
    for name in names:
        group=[r for r in rows if (r['category']!='Clean' if name=='Plus' else r['category']==name)]
        accepted=[r for r in group if r['outside_static_texture_envelope']]
        refused=[r for r in group if not r['outside_static_texture_envelope']]
        report[name]=dict(all=totals(group),triggered=totals([r for r in group if r['wrist_changed_chunks']]),
                          untriggered=totals([r for r in group if not r['wrist_changed_chunks']]),
                          earlier_texture_detector_true=totals(accepted),
                          archived_episode_routing_estimate=sum(r['success'] for r in accepted)+sum(r['native_success'] for r in refused))
    total=observed['actual_completed']
    target=candidate.BASE/f'trigger_analysis_{total:03d}.json'
    if not target.exists():
        write(target,dict(utc=now(),actual_completed=total,
             complete_clean_and_plus=total==140,existing_rollout_sources={str(p):sha(p) for p in (input_file,anchor)},
             route_is_retroactive_only=True,training_updates=0,additional_rollouts=0,groups=report,rows=rows))
    print(target,report['Plus'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('input_file',type=Path)
    run(cli.parse_args().input_file)
