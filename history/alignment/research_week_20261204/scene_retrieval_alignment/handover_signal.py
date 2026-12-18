"""Check whether an observable action disagreement warrants clean-only calibration."""

from pathlib import Path

import numpy as np

from .full_panel import HERE, LOCK, W, locate, read, sha, write


def concordance(gain, loss):
    if not gain or not loss:
        return None
    delta = np.asarray(gain)[:, None]-np.asarray(loss)[None, :]
    return float((np.sum(delta>0)+.5*np.sum(delta==0))/delta.size)


def summarize(rows):
    gains = [r['mean_xyz_difference'] for r in rows if r['retrieval']>r['native']]
    losses = [r['mean_xyz_difference'] for r in rows if r['retrieval']<r['native']]
    return dict(retrieval_wins=len(gains), retrieval_losses=len(losses),
                win_median=float(np.median(gains)) if gains else None,
                loss_median=float(np.median(losses)) if losses else None,
                win_above_loss_concordance=concordance(gains, losses))


def main():
    rows = []
    for case in read(LOCK)['cases']:
        path, result = locate(case)
        ref = case['reference']
        assert result['initial']==case['start_files']['initial_sim_state.npy']
        first = Path(ref['metadata']).parent/'actions.npy'
        second = path.parent/'actions.npy'
        assert sha(first)==ref['executed_action_array_sha256'] and sha(second)==result['actions']
        native = np.load(first,allow_pickle=False)[:8]
        geometric = np.load(second,allow_pickle=False)[:8]
        assert native.shape==geometric.shape==(8,7)
        rows.append(dict(case=case['case_id'], task=case['task_index'], category=case['category'],
                         native=int(ref['success']), retrieval=int(result['success']),
                         mean_xyz_difference=float(np.abs(native[:, :3]-geometric[:, :3]).mean())))
    ood = [row for row in rows if row['category']!='Clean']
    summarize_all = {category:summarize([r for r in rows if r['category']==category])
                     for category in ('Clean','Light Conditions','Background Textures','Sensor Noise')}
    summarize_all['OOD'] = summarize(ood)
    by_task = [summarize([r for r in ood if r['task']==t]) for t in range(10)]
    nonempty = [r['win_above_loss_concordance'] for r in by_task if r['win_above_loss_concordance'] is not None]
    write(HERE/'full_panel_results/handover_signal.json',
          dict(lock=sha(LOCK), rows=rows, summaries=summarize_all, ood_per_task=by_task,
               macro_within_task=float(np.mean(nonempty)) if nonempty else None,
               direction='larger initial translation disagreement predicts retrieval-only success',
               scope='Exposed development diagnosis. No fitted weights, tuned threshold or new rollout.'))
    print(summarize_all, 'macro task', np.mean(nonempty) if nonempty else None, flush=True)


def normalized():
    """Use held-fixed first-packet action scales from clean training demonstrations."""
    raw = HERE/'full_panel_results/handover_signal.json'
    sources = {str(raw):sha(raw)}
    bank = W/'scene_visual/bank_7557976'
    names = W/'motion_direct/clean_motion_weights.json'
    name_map = read(names)['instruction_map']
    scales = {}
    for task in range(10):
        recipe = bank/f'task_{task}/verified.json'
        config = read(recipe)
        library = recipe.with_name('library.npz')
        assert sha(library)==config['bank']
        sources[str(recipe)] = sha(recipe)
        assert set(config['train_ids']).isdisjoint(config['val_ids'])
        with np.load(library,allow_pickle=False) as values:
            magnitudes = [float(np.abs(values[f'e{i}_cmd'][:8,:3]).mean()) for i in config['train_ids']]
        scales[task] = dict(episodes=len(magnitudes), scale=float(np.median(magnitudes)))
    assert all(v['scale']>0 for v in scales.values())
    cases = {r['case_id']:r for r in read(LOCK)['cases']}
    rows = []
    for r in read(raw)['rows']:
        ref = Path(cases[r['case']]['reference']['metadata']).parent/'first_input.json'
        assert sha(ref)==cases[r['case']]['start_files']['first_input.json']
        task = name_map[read(ref)['instruction']]
        magnitude = r['mean_xyz_difference']/scales[task]['scale']
        rows.append(dict(r, raw=r['mean_xyz_difference'],mean_xyz_difference=magnitude))
    ood = [r for r in rows if r['category']!='Clean']
    tables = {k:summarize([r for r in rows if r['category']==k]) for k in
              ('Clean','Light Conditions','Background Textures','Sensor Noise')}
    tables['OOD'] = summarize(ood)
    write(HERE/'full_panel_results/handover_signal_scaled.json',dict(tables=tables, scales=scales,
          rows=rows, sources=sources, scope='Exploratory clean action normalization without an outcome-fitted threshold'))
    print(tables,flush=True)


if __name__=='__main__':
    import sys

    (normalized if len(sys.argv)>1 and sys.argv[1]=='normalized' else main)()
