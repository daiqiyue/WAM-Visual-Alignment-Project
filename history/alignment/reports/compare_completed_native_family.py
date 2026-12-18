"""Audit the overlap of complete native-interface controls on fixed development cases."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ALIGNMENT=Path(__file__).resolve().parents[1]
JSON_POLICIES={
    'v124_future_noise_medoid/development/summary.json':{'future_noise_medoid':'joint_noise_consensus'},
    'v128_clean_motion_prior/adaptive_development/summary.json':{'adaptive_motion_prior':'clean_motion_prior'},
    'v130_wrist_feature_guard/development/summary.json':{'wrist_feature_guard':'wrist_feature_guard'},
    'v126_future_noise_consistency/development/summary.json':{'matched_fm':'noise_match_control','consistency':'noise_consistency'},
    'v134_wrist_appearance_basis/development/summary.json':{'wrist_low_rank':'low_rank_wrist'},
    'v121_adapter_interpolation/evaluation/summary.json':{'interpolated':'adapter_interpolation'},
    'v122_effective_video_merge/evaluation/summary.json':{'effective_video_rank8':'effective_video_merge'},
}
CSV_POLICIES={
    'v100_native_relation_evaluation/full_results/rollouts.csv':{'none':'native_5k','current':'relation_current_5k','future':'relation_future_5k'},
    'v110_key_selected_evaluation/full_results/rollouts.csv':{'none':'native_20k','current':'action_key_current_5k','future':'action_key_future_5k'},
}
ALTERNATIVE_POLICIES={
    'v129_motion_correspondence/development/summary.json':{'matched_native':'native_10k','correspondence':'wrist_action_correspondence_10k'},
    'v133_new_visual_motion/development/summary.json':{'visual_motion_alignment':'visual_motion_alignment_10k'},
    'v135_video_noise_factorization/development/summary.json':{'future_only':'future_noise_only_5k'},
    'v137_event_waypoint/development/summary.json':{'event_waypoint_alignment':'event_waypoint_alignment_10k'},
}
WRIST='v119_wrist_change'
REQUIRED_COUNTS={'Clean':20,'Light Conditions':40,'Background Textures':40,'Sensor Noise':40}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(add_spatial,add_protection,add_alternatives=False):
    data, sources={},{}

    def store(path,arms,rows):
        sources[str(path)]=sha(path)
        for arm,new_name in arms.items():
            assert new_name not in data
            data[new_name]=[r for r in rows if r['arm']==arm]
            assert len(data[new_name])==140 and len({r['checkpoint_sha256'] for r in data[new_name]})==1

    for rel,arms in CSV_POLICIES.items():
        path=ALIGNMENT/rel
        with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
        assert len(rows)==420
        store(path,arms,rows)
    policies={**JSON_POLICIES,**(ALTERNATIVE_POLICIES if add_alternatives else {})}
    for rel,arms in policies.items():
        path=ALIGNMENT/rel
        rows=read(path)['rows']
        assert len(rows)==280 and len({(r['arm'],r['case_id']) for r in rows})==280
        store(path,arms,rows)
    wrist=ALIGNMENT/WRIST/'weighted_05000_vs_historical_native.json'
    match=read(wrist)
    assert match['metrics']['OOD']['cases']==120
    sources[str(wrist)]=sha(wrist)
    data['change_weighted_wrist_5k']=[]
    for part in range(7):
        path=ALIGNMENT/WRIST/f'paired_eval/05000/change_weighted_wrist/verified_shard{part}.json'
        sources[str(path)]=sha(path)
        assert match['sources'][str(path.relative_to(ALIGNMENT.parent))]==sources[str(path)]
        rows=read(path)['rows'];assert len(rows)==20
        data['change_weighted_wrist_5k'].extend(rows)
    if add_spatial:
        path=ALIGNMENT/'v114_dino_spatial_relation/closed_loop/full_results/rollouts.csv'
        summary=path.with_name('summary.json')
        proof=read(summary)
        assert proof['valid_trials']==140 and proof['rollouts_sha256']==sha(path)
        sources[str(summary)]=sha(summary)
        with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
        store(path,{'spatial':'native_dual_spatial_5k'},rows)
    if add_protection:
        for arm in ('norm_only','action_protected'):
            path=ALIGNMENT/'v123_action_protected_alignment'/'development'/arm/'summary.json'
            rows=read(path)['rows']
            assert len(rows)==280 and len({(r['arm'],r['case_id']) for r in rows})==280
            store(path,{arm:arm+'_10k'},rows)
    return data,sources


def main(out,add_spatial,add_protection,add_alternatives=False):
    assert not out.exists()
    data,sources=load(add_spatial,add_protection,add_alternatives)
    fields=('case_id','task_index','category','suite','perturbation','init_state_id','policy_seed')
    identity, scores={},{}
    for arm,rows in data.items():
        assert len(rows)==len({r['case_id'] for r in rows})==140
        assert Counter(x['category'] for x in rows)==REQUIRED_COUNTS
        for r in rows:
            path=Path(r['metadata']); assert sha(path)==r['metadata_sha256']
            meta=read(path);guard=read(path.with_name('canonical_start_guard.json'))
            assert meta['status']=='completed' and not meta['exceptions'] and guard['passed']
            assert meta['checkpoint_sha256']==r['checkpoint_sha256'] and meta['case_id']==r['case_id']
            assert bool(int(r['success']))==meta['success'] and int(r['policy_seed'])==7
            assert meta['reset_and_all_chunk_seeds_verified']
            initial=guard['actual']; key=r['case_id']
            signature=({k:str(r[k]) for k in fields},initial)
            assert identity.setdefault(key,signature)==signature,(arm,key)
            scores.setdefault(key,{})[arm]=int(r['success'])
    assert all(len(x)==len(data) for x in scores.values())
    subsets={label:[key for key,(fields,_) in identity.items() if fields['category']==label or
                    (label=='Plus' and fields['suite']=='plus')] for label in (*REQUIRED_COUNTS,'Plus')}
    arms={}
    for name in data:
        arms[name]={label:sum(scores[key][name] for key in keys) for label,keys in subsets.items()}
    oracle={}
    for name,keys in subsets.items():
        oracle[name]=dict(cases=len(keys),success_by_at_least_one=sum(any(scores[k].values()) for k in keys),
                          failed_for_all=[k for k in keys if not any(scores[k].values())])
    unique={a:{k:[cid for cid in sel if scores[cid][a] and sum(scores[cid].values())==1] for k,sel in subsets.items()}
            for a in data}
    output=dict(utc=datetime.now(timezone.utc).isoformat(),scope='Single-seed completed native-interface variants on the same exposed 20 clean / 120 Plus cases; pending arms excluded. Oracle uses known outcomes and is descriptive.',
                criteria='All rows accepted, metadata SHA verified, identical initial images, proprio, physics, instruction and seed.',
                included_spatial=add_spatial,included_action_protection=add_protection,included_completed_alternatives=add_alternatives,
                total_policies=len(arms),verified_scored_rows=140*len(arms),
                rates=arms,retrospective_oracle=oracle,unique_successes=unique,
                rows=[dict(case_id=k,category=identity[k][0]['category'],scores=v) for k,v in scores.items()],source_sha256=sources)
    with out.open('x') as stream:json.dump(output,stream,indent=2);stream.write('\n')
    for a,r in sorted(arms.items(),key=lambda x:-x[1]['Plus']):print(a,r)
    print('oracle', {name:(x['success_by_at_least_one'],x['cases']) for name,x in oracle.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--include-spatial',action='store_true')
    parser.add_argument('--include-action-protection',action='store_true')
    parser.add_argument('--include-completed-alternatives',action='store_true')
    args=parser.parse_args();main(args.output,args.include_spatial,args.include_action_protection,args.include_completed_alternatives)
