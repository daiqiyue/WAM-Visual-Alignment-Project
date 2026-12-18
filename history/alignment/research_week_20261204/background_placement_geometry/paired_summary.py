"""Compare failed placement roles to the same roles in matching clean trajectories."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write


PLAN = Path(__file__).resolve().parent/'canonical_execution.json'
STAGES = (
    ('acquired','Stable two-finger grasp'),
    ('ever_in_xy_when_held','Reached clean XY region'),
    ('ever_in_both_when_held','Reached clean XYZ region'),
    ('opening_inside','Opened inside clean XYZ region'),
)


def summary(result):
    plan=read(PLAN)
    proof=read(result)
    assert proof['plan']==sha(PLAN) and proof['scored_rollouts']==proof['plus_training_inputs']==0
    timeline={(r['case'],r['order']):r['result'] for r in proof['rows']}
    assert len(timeline)==len(proof['rows'])
    pairs=[]
    for case, clean in sorted(plan['pairs'].items()):
        for order in plan['orders']:
            unsuccessful=timeline[case,order]
            if unsuccessful['outcome']:
                continue
            partner=timeline[clean,order]
            assert partner['outcome']
            matched={tuple(r['goal']):r for r in partner['placement']}
            for obs in unsuccessful['placement']:
                if obs['terminal']:
                    continue
                clean_goal=matched[tuple(obs['goal'])]
                assert clean_goal['supported']==obs['supported'] and clean_goal['terminal']
                pairs.append(dict(case=case,anchor=clean,order=order,goal=obs['goal'],
                                  background=obs,clean=clean_goal))
    eligible=[x for x in pairs if x['background']['supported']]
    metrics={key:{field:sum(r[key][field] for r in eligible) for field,_ in STAGES} for key in ('background','clean')}
    out=result.with_name('paired_stages.json')
    write(out,dict(source_sha256=sha(result),new_policy_rollouts=0,plus_training_inputs=0,
        matched_placements=len(pairs),supported_placements=len(eligible),physical_background_starts=len(plan['pairs']),
        unsuccessful_orders=dict(Counter(x['order'] for x in pairs)),
        previously_true_background_goals=sum(r['background']['reached'] for r in pairs),counts=metrics,rows=pairs))
    print({'all':len(pairs),'supported':len(eligible),'stages':metrics},flush=True)
    return out


def figures(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data=read(result)
    n=data['supported_placements']
    if n==0:
        return
    fig,ax=plt.subplots(figsize=(8.6,4.1),layout='constrained')
    for label, key, offset, color in (
        ('Matched clean','clean',-.18,'#297a87'),
        ('Failed background','background',.18,'#c8693a'),
    ):
        values=[data['counts'][key][field] for field,_ in STAGES]
        ax.barh([i+offset for i in range(len(STAGES))],[k/n for k in values],height=.30,color=color,label=label)
        for i,count in enumerate(values):
            ax.text(count/n+.025,i+offset,f'{count}/{n}',ha='left',va='center',fontsize=9)
    ax.set_yticks(range(len(STAGES)),[label for _,label in STAGES])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0,1.12)
    ax.set_xticks([0,.25,.5,.75,1])
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_xlabel('Share of matched placement goals with clean training support')
    ax.set_title('Placement stages on matched archived trajectories',loc='left',pad=13,fontweight='bold')
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.20),ncols=2,frameon=False)
    for extension in ('png','pdf'):
        fig.savefig(result.with_name('paired_stages.'+extension),dpi=230)
    plt.close(fig)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('result',type=Path)
    args=cli.parse_args()
    figures(summary(args.result))
