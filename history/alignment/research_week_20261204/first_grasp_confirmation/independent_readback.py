"""Render the independent first-grasp comparison and audit prior-panel overlap."""

from collections import Counter
from pathlib import Path

from ..camera_geometry_gate.qualify import read, sha, write
from . import confirm


HERE = confirm.HERE
PREVIOUS = HERE.parent/'paper_evidence'/'four_panel_readback.json'
LABELS = {
    'Clean':'Clean', 'Background Textures':'Background', 'Camera Viewpoints':'Viewpoint',
    'Language Instructions':'Language', 'Light Conditions':'Lighting', 'Objects Layout':'Object layout',
    'Robot Initial States':'Robot initial state', 'Sensor Noise':'Sensor noise',
    'OOD visual and physical':'Visual / physical OOD', 'OOD seven':'All OOD',
}
GROUPS = list(LABELS)


def audit(data, plan, previous):
    prior_checkpoint = previous['checkpoint']
    assert prior_checkpoint == plan['checkpoint']['digest']
    assert data['lock'] == sha(confirm.LOCK) and data['csv'] == sha(HERE/'paired.csv')
    assert data['plus_training_inputs'] == previous['plus_training_inputs'] == 0
    before = previous['rows']
    rows = data['rows']
    assert len(before) == 780 and len(rows) == len(plan['records']) == 159
    assert len({r['case'] for r in rows}) == 159 and {r['case'] for r in rows} == plan['records'].keys()
    assert Counter(r['category'] for r in rows) == plan['by_category']
    current = [dict(case=cid, raw_physics=entry['case']['raw_float64_sha256'],
                    physics=entry['witness']['post_warmup_simulator_state_sha256'])
               for cid,entry in plan['records'].items()]
    overlaps = {k:len({r[k] for r in before} & {r[k] for r in current})
                for k in ('case', 'raw_physics', 'physics')}
    assert not any(overlaps.values()), overlaps
    ood = [r for r in rows if r['category'] != 'Clean']
    transitions = {r['case']:dict(category=r['category'], step=r['switch'], router=r['router'], guarded=r['guarded'])
                   for r in rows if r['guarded'] != r['router']}
    assert all(r['step'] is not None for r in transitions.values())
    metrics = data['metrics']['OOD seven']
    assert (sum(r['guarded'] > r['router'] for r in ood),sum(r['guarded'] < r['router'] for r in ood)) == (
        metrics['wins'],metrics['losses'])
    return dict(overlaps=overlaps, distinct_raw=len({r['raw_physics'] for r in current}),
                distinct_warm=len({r['physics'] for r in current}), paired_changes=transitions)


def plot(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rows = list(reversed(GROUPS))
    y = np.arange(len(rows))
    colors = {'native':'#858E9A','router':'#237577','guarded':'#BF591D'}
    descriptions = {'native':'Native v184','router':'DINOv2 scene router','guarded':'Router + first-grasp return'}
    fig, (score, delta) = plt.subplots(1, 2, figsize=(11.1, 6.2), sharey=True,
                                      gridspec_kw={'width_ratios':[1.3,1]})
    for name,shift in zip(confirm.ARMS,(-.22,0.,.22),strict=True):
        ratio = [100*metrics[g]['successes'][name]/metrics[g]['cases'] for g in rows]
        score.barh(y+shift, ratio, height=.2, color=colors[name], label=descriptions[name])
    score.set_yticks(y, [f"{LABELS[g]}  ({metrics[g]['cases']})" for g in rows])
    score.set_xlim(0,100)
    score.set_xlabel('Closed-loop success (%)')
    score.legend(loc='upper left',bbox_to_anchor=(0,-.15),frameon=False,ncol=3,fontsize=9)
    low = [metrics[g]['task_cluster_interval'][0] for g in rows]
    high = [metrics[g]['task_cluster_interval'][1] for g in rows]
    estimate = [metrics[g]['delta_pp'] for g in rows]
    delta.axvline(0, color='#5D6670', linewidth=1)
    delta.hlines(y,low,high,color=colors['guarded'],linewidth=1.5)
    delta.scatter(estimate,y,color=colors['guarded'],s=28)
    delta.set_xlabel('First-grasp return vs. scene router (pp)')
    delta.tick_params(axis='y',length=0)
    for ax in (score,delta):
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#DDDDE0',alpha=.8,linewidth=.6)
    fig.subplots_adjust(left=.235,right=.98,bottom=.19,top=.88,wspace=.29)
    fig.suptitle('Frozen first-grasp return on 159 independent LIBERO-Plus Long starts',x=.235,ha='left')
    for extension in ('png','pdf'):
        fig.savefig(HERE/f'independent_effects.{extension}',dpi=240)
    plt.close(fig)


def main():
    proof = HERE/'verified.json'
    plan = confirm.checked()
    data = read(proof)
    identity = audit(data,plan,read(PREVIOUS))
    metrics = data['metrics']
    write(HERE/'independent_readback.json',dict(source=sha(proof),previous=sha(PREVIOUS),
          **identity, results=metrics, gate=data['practical'], plus_training_inputs=0))
    plot(metrics)
    lines = ['# Independent confirmation of the frozen first-grasp return','',
             f"The panel contains 159 starts and {identity['distinct_raw']} distinct raw initial states, "
             'including 20 clean starts and 19 layout starts. Case IDs, raw states and warmed physics states '
             'have zero overlap with the four previously verified fixed-checkpoint panels. '
             'One training order was scored. Gains and losses compare the guarded router against the original router.','',
             '| Condition | Native v184 | DINOv2 route | Route + first-grasp return | Gains / losses |',
             '| --- | ---: | ---: | ---: | ---: |']
    for group in GROUPS:
        row = metrics[group]
        lines.append('| '+LABELS[group]+' | '+' | '.join(f"{row['successes'][a]}/{row['cases']}" for a in confirm.ARMS)
                     +f" | {row['wins']} / {row['losses']} |")
    ood = metrics['OOD seven']
    lo,hi = ood['task_cluster_interval']
    dlo,dhi = ood['versus_native_interval']
    gap = ood['gap_to_clean']['guarded']['points']
    lines += ['',f"The incremental seven-category effect was {ood['delta_pp']:+.2f} percentage points "
              f"(descriptive 95% task interval {lo:+.2f} to {hi:+.2f}). The whole guarded policy "
              f"was {ood['versus_native_pp']:+.2f} points above native (interval {dlo:+.2f} to {dhi:+.2f}). "
              f"The clean–OOD gap was {gap:.2f} points. The predeclared ten-point gap check "
              f"{'passed' if data['practical']['gap_at_most_10'] else 'failed'}.", '',
              f"{data['candidate_direct_rollouts']} starts required a new guarded trajectory. "
              f"{data['unchanged_candidates_reused']} reused verified unchanged actions. "
              'Task intervals resample ten tasks with paired trials kept together. '
              'Category estimates use the available case counts.','',
              '[Paired records](paired.csv) · [Verification](verified.json) · '
              '[Overlap and transition audit](independent_readback.json) · [Figure](independent_effects.pdf)','']
    with (HERE/'findings.md').open('x') as handle:
        handle.write('\n'.join(lines))
    print('Independent evidence complete',identity['overlaps'],data['practical'],flush=True)


if __name__ == '__main__':
    main()
