"""Locate the first physical failure in archived rollouts of both aligned policies."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v121_adapter_interpolation import evaluation
from v160_control_change_replay import replay_pairs as engine
from v160_control_change_replay.readback import first_clean_object, milestones


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
GRASP=ROOT/'alignment/v159_carried_region_alignment/development'
WRIST=ROOT/'alignment/v129_motion_correspondence/development/summary.json'


def freeze():
    assert not PLAN.exists()
    evidence=GRASP/'verified_grasp_wrist_overlap_full120.json'
    overlap=engine.read(evidence)
    assert overlap['metrics']['Background Textures']['cases']==40
    assert all(sha(p)==h for p,h in overlap['source_sha256'].items())
    # Take the first case ID of each task with any common failure. Never select
    # on contact, movement, time-to-failure or the hidden physical trace.
    selected={}
    for row in sorted(overlap['background']['background_cases'],key=lambda r:r['case_id']):
        selected.setdefault(row['task'],row['case_id'])
    assert len(selected)==9
    _,protocol=evaluation.checked(); by_id={r['case_id']:r for r in protocol['cases']}
    paired={case:f"clean_t{task:02d}_i{by_id[case]['spec']['init_state_id']:02d}" for task,case in selected.items()}
    assert len(set(paired.values()))==len(paired)
    for x,y in paired.items():
        states=[engine.read(by_id[case]['canonical_start_reference']) for case in (x,y)]
        assert all(states[0][k]==states[1][k] for k in ('proprio_sha256','post_warmup_simulator_state_sha256','instruction'))
    pool=sorted(set(paired)|set(paired.values()))
    grasp_sources=[GRASP/'aligned'/f'verified_shard{i}.json' for i in range(7)]
    candidates={
        'wrist':{r['case_id']:r for r in engine.read(WRIST)['rows'] if r['arm']=='correspondence'},
        'grasp':{r['case_id']:r for f in grasp_sources for r in engine.read(f)['rows']},
    }
    records={arm:{case:engine.record(candidates[arm][case],by_id[case],protocol['identity_sha256']) for case in pool} for arm in candidates}
    assert all(records[arm][x]['success'] is False and records[arm][y]['success'] is True for arm in records for x,y in paired.items())
    sources=(Path(__file__),BASE/'REPLAY_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',evidence,WRIST,*grasp_sources,
             evaluation.MANIFEST,Path(engine.__file__),Path(engine.meter.__file__))
    p=dict(utc=now(),protocol=protocol['identity_sha256'],existing_rollouts_only=True,policy_inference=False,
           movement_threshold_metres=.02,paired_clean=paired,records=records,sources={str(f):sha(f) for f in sources},
           cases_selected_by='first sorted common-background failure in each affected task')
    p['identity_sha256']=digest(p)
    write(PLAN,p)


def summarize():
    f=BASE/'verified.json';p=engine.read(f)
    assert p['new_scored_rollouts']==p['training_updates']==0
    results=[]
    for background,clean in p['paired_clean'].items():
        trial={'case':background,'clean':clean}
        for arm,a in p['results'].items():
            control=a['results'][clean];ood=a['results'][background]
            c,o=control['telemetry'],ood['telemetry']
            assert c['subject_bodies']==o['subject_bodies'] and np.array_equal(c['initial_subject_xyz'],o['initial_subject_xyz'])
            active=first_clean_object(control)
            assert active, (arm,clean)
            trial[arm]=dict(subject=active,clean=milestones(control,active),background=milestones(ood,active))
        results.append(trial)
    counts={arm:dict(first_task_object_never_moved=sum(r[arm]['background']['first_move_2cm'] is None for r in results),
                     first_task_object_never_contacted=sum(r[arm]['background']['first_contact'] is None for r in results),
                     any_new_predicate=sum(any(g['first_true'] is not None and not g['initial']
                                              for g in r[arm]['background']['goals']) for r in results))
            for arm in ('grasp','wrist')}
    out=BASE/'mechanics.json';assert not out.exists()
    write(out,dict(utc=now(),scope='9 selected exposed background failures shared by both policies, one per affected task',
                   original_policy_actions_reproduced=36,counts=counts,rows=results,source_sha256=sha(f),new_scored_rollouts=0,training_updates=0))
    print(counts,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--freeze',action='store_true');cli.add_argument('--verify');args=cli.parse_args()
    if args.freeze:freeze()
    else:
        with patch.multiple(engine,BASE=BASE,PLAN=PLAN):
            if args.verify:engine.verify(args.verify);summarize()
            else:engine.run()
