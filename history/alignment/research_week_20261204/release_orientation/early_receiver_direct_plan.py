"""Freeze the compatible subset of the existing, exposed development cases."""

from pathlib import Path
import sys

from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read

HERE = Path(__file__).resolve().parent
W = HERE.parent
BASE = ROOT/'alignment/v184_query_free_wrist_policy/development'
PROTOCOL = ROOT/'alignment/v110_key_selected_evaluation/evaluation_protocol.json'
CATEGORIES = ('Clean','Light Conditions','Background Textures','Sensor Noise')
ARMS = ('base','matched_hold','scene_receiver','mesh_receiver')


def freeze(fit):
    path = HERE/'early_receiver_direct_lock.json'
    assert not path.exists()
    sources = [PROTOCOL,BASE/'summary.json',BASE/'plan.json',HERE/'early_receiver_direct_protocol.md',
               HERE/'early_receiver_exploratory.md',
               HERE/'early_receiver.py',HERE/'early_receiver_clock.py',HERE/'early_receiver_direct.py',
               HERE/'early_receiver_clean.py',HERE/'DIRECT_EARLY.sbatch',fit/'verified.json',fit/'model.json']
    d = read(BASE/'summary.json')
    refs = {r['case_id']:r for r in d['rows'] if r['arm']=='query_free_wrist_alignment'}
    name_map = read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    items = []
    for c in read(PROTOCOL)['cases']:
        case = c['case_id']
        r = refs[case]
        old = Path(r['metadata']).parent
        start = read(old/'first_input.json')
        task = name_map[start['instruction']]
        if task not in (0,1):
            continue
        assert 'exposed development' in c['exposure'] and 'never unseenfinal' in c['exposure']
        assert c['spec']['init_state_id']==r['init_state_id'] and r['policy_seed']==7
        assert c['spec']['base_task_name']==r['task'] and c['suite']==r['suite'] and c['category']==r['category']
        reference = Path(c['canonical_start_reference'])
        assert sha(reference)==c['canonical_reference_sha256']
        assert sha(old/'metadata.json')==r['metadata_sha256'] and sha(old/'actions.npy')==r['executed_action_array_sha256']
        sources.extend([reference,old/'metadata.json',old/'actions.npy',old/'first_input.json',old/'raw_initial_state_guard.json',
                        old/'initial_sim_state.npy',old/'action_trace.jsonl'])
        items.append(dict(**c,bank_task=task,reference=r))
    assert [sum(r['category']==k for r in items) for k in CATEGORIES]==[4,8,8,8]
    assert all(sum(r['bank_task']==t and r['category']==k for r in items)==(2 if k=='Clean' else 4)
               for t in (0,1) for k in CATEGORIES)
    previous = W/'scene_retrieval_alignment'
    for item in items:
        p = list(previous.glob(f"direct_*/base/{item['case_id']}/verified.json"))
        assert len(p)<=1
        if p:
            item['matched_scene'] = str(p[0])
            sources.extend([p[0],p[0].parent/'actions.npy'])
    prior = read(HERE/'early_receiver_direct_lock_before_exploratory.json')
    assert prior['cases']==items and tuple(prior['arms'])==ARMS
    write(path,dict(cases=items,arms=ARMS,scope='two compatible tasks, previously exposed development',
                    plus_training=0,sources={str(f):sha(f) for f in dict.fromkeys(sources)}))
    print(path,len(items),sum('matched_scene' in r for r in items),sha(path),flush=True)


if __name__=='__main__':
    freeze(Path(sys.argv[1]).absolute())
