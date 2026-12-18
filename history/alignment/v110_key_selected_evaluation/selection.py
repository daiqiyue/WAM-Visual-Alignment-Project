"""Only a verified completed20k cohort; no latest/partial or OOD selection."""
import math
from v107_action_key_main.helpers import select_checkpoint


def selected_record(proof,p,arm):
    assert proof['status']=='completed_all3_action_key20000_GPU_CPU_verified'
    assert proof['plan_sha256']==p['identity_sha256']
    assert proof['model_total_updates_each']==p['updates']==20000
    assert proof['qualification_prefix_inside_budget']
    assert proof['new_retained_updates_after_qualification_all3']==59952
    assert len(proof['results'])==3 and {r['arm'] for r in proof['results']}=={'none','current','future'}
    r=next(r for r in proof['results'] if r['arm']==arm)
    assert r['updates']==20000 and r['qualification_prefix_updates']==16
    assert r['new_retained_updates_after_qualification']==19984
    assert r['common_initial_trainables_sha256']==p['common_initial_trainables_sha256']
    assert r['cold_prefix16']['cold_next_update_twice_exact']
    assert r['teacher_removed_actions_exact'] and not r['online_teacher']
    milestones=[c for c in r['checkpoints'] if c['role']=='milestone']
    assert len(milestones)==4 and {c['step'] for c in milestones}==set(p['save_steps'])
    full=[v for v in r['validation_points'] if v['scope']=='full']
    assert all(math.isfinite(v['mean_action_loss']) and v['mean_action_loss']>=0 for v in full)
    chosen=select_checkpoint(r['checkpoints'],r['validation_points'])
    assert chosen==r['selected_checkpoint'] and chosen['step']==r['selected_evaluation_step']
    assert chosen['role']=='milestone' and chosen['step'] in p['save_steps']
    assert chosen['roundtrip']['parameters_optimizer_RNG_exact'] and chosen['roundtrip']['physical_actions_exact']
    return chosen
