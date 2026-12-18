"""Apply frozen clean thresholds to paired archived alternatives before any commands."""

from pathlib import Path
import sys

import numpy as np

from .full_panel import ALIGN, HERE, LOCK, W, locate, read, sha, write


def main(proof, out):
    model = read(proof)
    assert model['plus_training_inputs']==model['policy_rollouts']==0
    assert all(sha(Path(p))==h for p,h in model['sources'].items())
    plans = read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    assert len(model['rows'])==378
    for role in range(10):
        originals = {r['episode']:r['split'] for r in plans[str(role)]['samples']}
        rows = [r for r in model['rows'] if r['task']==role]
        assert len(rows)==len(originals) and {r['episode']:r['split'] for r in rows}==originals
        values = [r['discrepancy'] for r in rows if r['split']=='train']
        threshold = model['tasks'][str(role)]['threshold']
        assert threshold==np.quantile(values,.95,method='higher')
    if not model['eligible']:
        write(out,dict(status='clean_calibration_screen_not_met',proof=sha(proof),new_rollouts=0,
                       independent_clean_activated=model['clean_validation_activations']))
        return
    names = read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    rows = []
    for case in read(LOCK)['cases']:
        path, visual = locate(case)
        reference = case['reference']
        prior = Path(reference['metadata']).parent
        assert visual['initial']==case['start_files']['initial_sim_state.npy']==sha(prior/'initial_sim_state.npy')
        obs = prior/'first_input.json'
        assert sha(obs)==case['start_files']['first_input.json']
        task = names[read(obs)['instruction']]
        native_file, visual_file = prior/'actions.npy', path.parent/'actions.npy'
        assert sha(native_file)==reference['executed_action_array_sha256']
        assert sha(visual_file)==visual['actions']
        a = np.load(native_file,allow_pickle=False)
        b = np.load(visual_file,allow_pickle=False)
        assert a[:8].shape==b[:8].shape==(8,7)
        gap = float(np.abs(a[:8,:3]-b[:8,:3]).mean())
        chosen = 'retrieval' if gap>model['tasks'][str(task)]['threshold'] else 'native'
        flag = chosen=='retrieval'
        native = int(reference['success'])
        rows.append(dict(case=case['case_id'], task=task, suite=case['suite'], category=case['category'],
                         chosen=chosen,disagreement=gap,native=native,retrieval=visual['success'],
                         selected=visual['success'] if flag else native))
    tables = {}
    for label in ('clean','Light Conditions','Background Textures','Sensor Noise','plus'):
        eligible = [r for r in rows if r['suite']==label or r['category']==label]
        assert eligible
        tables[label] = dict(n=len(eligible),retrieval_chosen=sum(r['chosen']=='retrieval' for r in eligible),
                             **{a:sum(r[a] for r in eligible) for a in ('native','retrieval','selected')})
    clean,ood=tables['clean'],tables['plus']
    delta = 100*(ood['selected']-ood['native'])/ood['n']
    gap = 100*(clean['selected']/clean['n']-ood['selected']/ood['n'])
    loss = 100*(clean['native']-clean['selected'])/clean['n']
    write(out,dict(status='archived_same_start_trajectories_only',proof=sha(proof),rows=rows,
                   tables=tables,ood_delta_pp=delta,clean_minus_ood_pp=gap,clean_loss_pp=loss,
                   eligible_direct=bool(delta>=10 and gap<=10 and loss<=5),
                   source_cases=sha(LOCK),new_rollouts=0,uses_outcome_to_select=False))
    print(tables, 'direct screen', delta, gap, loss,flush=True)


if __name__=='__main__':
    main(*(Path(a).absolute() for a in sys.argv[1:]))
