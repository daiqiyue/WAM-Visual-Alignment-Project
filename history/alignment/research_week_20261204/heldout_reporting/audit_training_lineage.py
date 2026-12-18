"""Link the confirmation policies to their observed clean training ancestry."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
ALIGN = WEEK.parent
ROOT = ALIGN.parent
OUT = HERE/'training_lineage.json'


def sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def identity(content):
    body = {key:v for key,v in content.items() if key!='identity_sha256'}
    return sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def first_stage(episodes, clean):
    folder = ALIGN/'v99_native_relation_main'
    plan_path, bridge_path, completion_path = (folder/f for f in ('plan.json','none_completed.json','completed.json'))
    plan, bridge, completion = map(read,(plan_path,bridge_path,completion_path))
    assert identity(plan)==plan['identity_sha256']==completion['plan_sha256']
    trainer = folder/'train.py'
    runtime = ALIGN/'v98_native_relation_qualification/runtime.py'
    for p in (trainer,runtime):
        assert sha(p)==plan['sources'][str(p.relative_to(ROOT))]
    trained_path = Path(bridge['result'])
    assert sha(trained_path)==bridge['sha256'] and not completion['baseline_reused']
    trained = read(trained_path)
    assert trained['arm']=='none' and trained['plan_sha256']==plan['identity_sha256']
    assert trained['updates']==trained['new_training_updates']==plan['updates']==5000
    assert trained['new_rollouts']==0 and not trained['online_teacher']
    coverage = trained['coverage']
    assert coverage['split']=='train' and set(coverage['episodes'])==clean
    trace = trained_path.with_name('updates.jsonl')
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(rows)==5000
    visited, windows = set(), set()
    for step,row in enumerate(rows,1):
        assert row['step']==step and row['auxiliary_KL']==0.0
        key = row['sample']
        m = re.fullmatch(r'episode(\d+):frame(\d+)',key)
        assert m
        ep, frame = map(int,m.groups())
        assert ep in clean and 0<=frame<episodes[ep]['length']
        visited.add(ep)
        windows.add(key)
    assert visited==clean and windows==set(coverage['windows']) and len(windows)==coverage['unique_windows']
    cp, = [r for r in trained['checkpoints'] if r['step']==5000]
    ckpt = cp['receipt']
    assert sha(ckpt['path'])==ckpt['sha256'] and ckpt['exact_training_resume_available']
    assert cp['roundtrip']['parameters_exact'] and cp['roundtrip']['optimizer_RNG_exact'] and cp['roundtrip']['physical_actions_exact']
    result = dict(updates=len(rows),episodes=len(visited),unique_windows=len(windows),auxiliary_updates=0,
                  checkpoint_sha256=ckpt['sha256'],update_log_sha256=sha(trace))
    return result, ckpt['sha256'], (plan_path,trainer,runtime,bridge_path,completion_path,trained_path,trace,Path(ckpt['path']))


def main():
    partition_path = ROOT/'dataset_split_v3.json'
    partition = read(partition_path)
    episodes = {r['episode_index']:r for r in partition['episodes']}
    assert len(episodes)==len(partition['episodes'])==379
    assert partition['repo_id']=='IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot'
    assert Counter(r['split'] for r in episodes.values())=={'train':308,'validation':71}
    clean = {ep for ep,r in episodes.items() if r['split']=='train'}
    initial, checkpoint, references = first_stage(episodes,clean)
    parent_plan = ALIGN/'v184_query_free_wrist_policy/production/plan.json'
    later = read(parent_plan)
    assert later['base_sha']==checkpoint and identity(later)==later['identity_sha256'] and later['original_clean_only']
    assert {r['window']['episode_index'] for r in later['matched_schedule']}==clean
    assert {r['label']['window']['episode_index'] for r in later['matched_schedule'] if r['label']}<=clean
    existing = WEEK/'independent_registration/training_provenance.json'
    audited = read(existing)
    assert audited['execution']==sha(WEEK/'independent_registration/execution.json')
    assert audited['source_hashes'][str(parent_plan)]==sha(parent_plan)
    replica_input = WEEK/'clean_appearance_router/replication_input_preflight.json'
    assert audited['source_hashes'][str(replica_input)]==sha(replica_input)
    assert read(replica_input)['parent_checkpoint']['sha256']==checkpoint
    tested_lock, replica_lock = HERE/'confirmation_policy_lock.json',HERE/'order_replication_lock.json'
    official, replication = read(tested_lock),read(replica_lock)
    assert replication['parent']==sha(tested_lock)
    assert official['checkpoint']['digest']==audited['retained_updates']['0']['checkpoint_sha256']
    assert all(replication['checkpoints'][k]['digest']==audited['retained_updates'][k]['checkpoint_sha256'] for k in ('1','2'))
    assert official['confirmation_scores_seen_before_lock']==official['plus_training_inputs']==replication['plus_training_inputs']==0
    development_path = WEEK/'static_context_routing/paired_completed_route_gates.json'
    assert official['sources'][str(development_path)]==sha(development_path)
    development = read(development_path)
    assert development['confirmation_scores_used']==development['plus_training_inputs']==0
    development_ids = {r['case'] for r in development['rows']}
    test_ids = set(official['records'])
    assert len(development_ids)==140 and len(test_ids)==160 and test_ids.isdisjoint(development_ids)
    weight_lock = WEEK/'clean_appearance_router/fresh_panel_lock.json'
    assert official['sources'][str(weight_lock)]==sha(weight_lock)
    actual = read(weight_lock)
    for name in ('weights','ranking_models'):
        path = Path(actual[name])
        assert actual['sources'][str(path)]==sha(path)
        references += (path,)
    references += (partition_path,parent_plan,existing,replica_input,tested_lock,replica_lock,development_path,weight_lock)
    with OUT.open('x') as stream:
        json.dump(dict(dataset=partition['repo_id'],revision=partition['revision'],clean_train=308,clean_validation=71,
                       shared_first_stage=initial,replicated_second_stage=audited['retained_updates'],
                       frozen_route_references=audited['references'],development_selection_cases=len(development_ids),
                       formal_no_overlap_cases=len(test_ids),disjoint_case_ids=True,plus_training_inputs=0,
                       released_C0_data_scope='existing released libero_all checkpoint; audit covers local clean updates',
                       source_hashes={str(p):sha(p) for p in references}),stream,indent=2)
        stream.write('\n')
    print('Verified original 5000 clean updates and linked each second-stage checkpoint to the current frozen evaluations')


if __name__=='__main__':
    main()
