"""Matched-budget offline comparison, preserving every recorded validation window."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v25.common import HERE as BASE, read, sha

HERE=Path(__file__).resolve().parent
FIELDS=['action_loss','background_action_loss','official_optical_action_loss','video_loss']
TITLES=['Clean action FM','Background action FM','Official optical action FM','Video FM']


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,choices=[500,1000,2000,2500,3500,5000],required=True);args=p.parse_args()
    weak=HERE/'evidence'/f'milestone{args.step:05d}'
    strong=BASE/'strength3x/monitoring/evidence'/f'milestone{args.step:05d}'
    a,b=read(weak/'CPU_admission.json'),read(strong/'CPU_admission.json')
    assert a['passed'] and b['passed'] and a['retained_updates']==b['retained_updates']==args.step
    assert a['all_prefix_samples_augmentation_and_video_availability_match_both_controls'] and b['all_prefix_samples_augmentation_and_video_availability_match_both_controls']
    wa=read(weak/'raw/domain_adversarial'/f'validation_{args.step:05d}.json')
    sb=read(strong/'raw/domain_adversarial_3x'/f'validation_{args.step:05d}.json')
    assert wa['windows']==sb['windows']==20 and wa['episodes']==sb['episodes']==10
    assert [r['sample'] for r in wa['samples']]==[r['sample'] for r in sb['samples']]
    out=HERE/'evidence'/f'coefficient_pair{args.step:05d}_revision1';out.mkdir(exist_ok=False)
    rows=[];summary=[]
    for first,second in zip(wa['samples'],sb['samples']):
        assert first['task_index']==second['task_index']
        for field in FIELDS:
            if first[field] is None or second[field] is None:
                assert first[field] is second[field] is None;continue
            rows.append(dict(sample=first['sample'],episode_index=int(first['sample'].split(':')[0][7:]),
                dataset_task_index=first['task_index'],metric=field,coefficient1x=first[field],coefficient3x=second[field],
                absolute_difference=second[field]-first[field],relative_percent=100*(second[field]/first[field]-1)))
    for field in FIELDS:
        part=[r for r in rows if r['metric']==field]
        first=np.mean([r['coefficient1x'] for r in part]);second=np.mean([r['coefficient3x'] for r in part])
        grouped={ep:np.mean([r['absolute_difference'] for r in part if r['episode_index']==ep]) for ep in {r['episode_index'] for r in part}}
        summary.append(dict(metric=field,windows=len(part),episodes=len(grouped),
            mean1x=float(first),mean3x=float(second),aggregate_relative_percent=float(100*(second/first-1)),
            windows_lower_in3x=sum(r['absolute_difference']<0 for r in part),windows_higher_in3x=sum(r['absolute_difference']>0 for r in part),
            episodes_lower_in3x=int(sum(v<0 for v in grouped.values())),episodes_higher_in3x=int(sum(v>0 for v in grouped.values())),
            per_window_median_relative_percent=float(np.median([r['relative_percent'] for r in part]))))
    fig,axes=plt.subplots(2,2,figsize=(8,6.4),constrained_layout=True)
    for ax,field,title in zip(axes.flat,FIELDS,TITLES):
        part=[r for r in rows if r['metric']==field];x=[r['coefficient1x'] for r in part];y=[r['coefficient3x'] for r in part]
        lo=min(x+y);hi=max(x+y);padding=max((hi-lo)*.05,1e-8)
        ax.scatter(x,y,s=30,alpha=.8);ax.plot([lo-padding,hi+padding],[lo-padding,hi+padding],'--',color='grey',lw=1)
        ax.set(xlabel='Coefficient max0.1',ylabel='Coefficient max0.3',title=title);ax.grid(alpha=.2)
    fig.suptitle(f'Step{args.step}: all20 fixed validation windows/10 episodes; lower than diagonal = lower FM loss')
    for suffix in ['png','pdf']:fig.savefig(out/f'paired_validation.{suffix}',dpi=180)
    plt.close(fig)
    with (out/'by_window.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(passed=True,state='completed_actual_matched_budget_offline_comparison',checked_UTC=datetime.now(timezone.utc).isoformat(),
        step=args.step,weak_proof_sha256=sha(weak/'CPU_admission.json'),strong_proof_sha256=sha(strong/'CPU_admission.json'),
        source_code_sha256=sha(__file__),summary=summary,new_GPU_compute=0,new_rollouts=0,AI_view='pending actual inspection',
        scope='Fixed supervised FM validation in shared demonstration states. Background branch includes the original fixed photometric augmentation.20 correlated windows from10 episodes; not20 independent tasks or control trials. No new success rate or causal control-benefit conclusion.',goal_achieved=False)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    text=[f'# Matched step{args.step}: coefficient0.1 versus0.3','',result['scope'],'',
          '| Metric | Mean loss change3x vs1x | Windows improved/total | Episode averages improved/total |',
          '|---|---:|---:|---:|']
    for r in summary:text.append(f"| {r['metric']} | {r['aggregate_relative_percent']:+.2f}% | {r['windows_lower_in3x']}/{r['windows']} | {r['episodes_lower_in3x']}/{r['episodes']} |")
    text+=['','Every fixed window is retained in by_window.csv. Both prefixes match the shared sample/augmentation/video-validity sequence. Main policy architecture, teachers, learning rates, classifier, data and retained-update budget are unchanged; GRL coefficient is the only planned factor.','Loss changes and domain-head readout metrics do not establish task success or convergence. Both locked5000 endpoints and actual closed-loop evaluation remain required.']
    (out/'report.md').write_text('\n'.join(text)+'\n');print(result)

if __name__=='__main__':main()
