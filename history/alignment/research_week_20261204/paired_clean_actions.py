"""Compare representation movement with clean action errors on the same validation episodes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from collect_progress import HERE, ROOT, sha


def main():
    checkpoint = 5000
    out = HERE / 'matched_5000_clean_actions'
    receipt = HERE / 'verified_matched_5000.json'
    proof = json.loads(receipt.read_text())
    assert proof['common_window_count'] == checkpoint
    sources = {str(receipt):sha(receipt)}
    observations = {}
    for arm, entry in proof['arms'].items():
        ref = entry['checked_segment']
        assert sha(ref['path']) == ref['sha256']
        segment = json.loads(Path(ref['path']).read_text())
        refs = [r for r in segment['validation_files'] if Path(r['path']).name == 'validation_15000.json']
        assert len(refs) == 1 and segment['end_update_offset'] == checkpoint
        ref = refs[0]
        assert sha(ref['path']) == ref['sha256']
        sources[ref['path']] = ref['sha256']
        values = json.loads(Path(ref['path']).read_text())['windows']
        observations[arm] = {r['key']:r for r in values}
        assert len(values) == len(observations[arm]) == 142
    split_path = ROOT / 'dataset_split_v3.json'
    sources[str(split_path)] = sha(split_path)
    episodes = {r['episode_index']:r for r in json.loads(split_path.read_text())['episodes']
                if r['split'] == 'validation' and r['length'] >= 9}
    teacher = observations['mean_teacher']
    rows = []
    for arm in ('mean_none', 'mean_task'):
        assert teacher.keys() == observations[arm].keys()
        for key,a in teacher.items():
            b = observations[arm][key]
            assert a['episode'] == b['episode'] and a['index'] == b['index']
            ep = episodes[a['episode']]
            mae_delta = a['mae'] - b['mae']
            for view,camera in enumerate(('external','wrist')):
                norm_delta = a['task_mean_MSE'][view] - b['task_mean_MSE'][view]
                error_delta = a['teacher_mean_MSE'][view] - b['teacher_mean_MSE'][view]
                rows.append(dict(control=arm, camera=camera, episode=a['episode'], task=ep['instruction'],
                                 mae_delta=mae_delta, dot_delta=(norm_delta-error_delta)/2))
    window = pd.DataFrame(rows)
    grouping = ['control','camera','task','episode']
    assert window.groupby(grouping).size().eq(2).all()
    ep = window.groupby(grouping,as_index=False)[['mae_delta','dot_delta']].mean()
    assert ep.episode.nunique() == len(episodes) == 71 and ep.task.nunique() == 10
    task = ep.groupby(['control','camera','task']).agg(
        episodes=('episode','size'), mae_delta=('mae_delta','mean'), dot_delta=('dot_delta','mean'),
        episodes_lower_action_error=('mae_delta',lambda x:(x<0).sum()),
        episodes_positive_projection=('dot_delta',lambda x:(x>0).sum())).reset_index()
    summaries = []
    for (control,camera),subset in ep.groupby(['control','camera']):
        # Remove the ten task-specific means before measuring linear association.
        deltas = subset[['dot_delta','mae_delta']]
        centered = deltas - deltas.groupby(subset.task).transform('mean')
        task_rows = task[(task.control==control) & (task.camera==camera)]
        summaries.append(dict(control=control,camera=camera,episodes=len(subset),
            tasks_positive_mean_projection=int((task_rows.dot_delta>0).sum()),
            tasks_lower_mean_action_error=int((task_rows.mae_delta<0).sum()),
            episodes_lower_action_error=int((subset.mae_delta<0).sum()),
            episodes_positive_projection=int((subset.dot_delta>0).sum()),
            episodes_both=int(((subset.mae_delta<0)&(subset.dot_delta>0)).sum()),
            episode_weighted_MAE_delta=float(subset.mae_delta.mean()),
            within_task_centered_pearson_r=float(centered.corr().loc['dot_delta','mae_delta'])))
    out.mkdir(exist_ok=False)
    ep.to_csv(out/'episodes.csv',index=False)
    task.to_csv(out/'tasks.csv',index=False)
    with (out/'summary.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    fig,axes=plt.subplots(1,2,figsize=(8.0,3.4),sharey=True,sharex=True)
    for ax,(arm,title) in zip(axes,[('mean_none','Compared with no new alignment'),('mean_task','Compared with task-mean alignment')]):
        d=ep[(ep.camera=='wrist')&(ep.control==arm)]
        ax.scatter(d.dot_delta,d.mae_delta,s=15,alpha=.65,color='#087479')
        ax.axhline(0,color='#737373',linewidth=.7)
        ax.axvline(0,color='#737373',linewidth=.7)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Change in projection onto wrist target')
    axes[0].set_ylabel('Change in clean action MAE')
    fig.suptitle('Teacher alignment at 5,000 updates · one point per validation episode',fontsize=10)
    fig.tight_layout()
    fig.savefig(out/'wrist_and_action.png',dpi=175)
    plt.close(fig)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
