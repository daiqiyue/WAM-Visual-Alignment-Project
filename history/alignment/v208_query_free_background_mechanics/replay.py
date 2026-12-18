"""Trace physical outcomes of all saved background cases with paired clean starts."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v121_adapter_interpolation import evaluation
from v160_control_change_replay import replay_pairs as engine
from v160_control_change_replay.readback import first_clean_object,milestones
from v166_clean_object_motion_readout.probe import slurm_done


BASE=Path(__file__).resolve().parent
NATIVE=ROOT/'alignment/v129_motion_correspondence/development'
CANDIDATE=ROOT/'alignment/v184_query_free_wrist_policy/development'
SIDES={'native':'matched_native','query_free':'query_free_wrist_alignment'}


def paths(part):
    root=BASE/f'part{part}'
    return root,root/'plan.json'


def freeze():
    dispatch=CANDIDATE/'dispatch.json';d=engine.read(dispatch)
    assert d['status']=='both_fixed_endpoints_independently_verified'
    assert len(d['jobs'])==7
    slurm_done(str(d['cpu_job']))
    for job in d['jobs'].values():
        slurm_done(str(job))
    summary_path=CANDIDATE/'summary.json'
    raw=engine.read(summary_path)
    assert len(raw['rows'])==len({(r['arm'],r['case_id']) for r in raw['rows']})==280
    _,protocol=evaluation.checked()
    original={r['case_id']:r for r in protocol['cases']}
    lookup={name:{r['case_id']:r for r in raw['rows'] if r['arm']==kind} for name,kind in SIDES.items()}
    assert all(len(rows)==140 for rows in lookup.values())
    background=[case for case in original.values() if case['category']=='Background Textures']
    assert len(background)==40
    assert Counter(c['task_index'] for c in background)=={task:4 for task in range(10)}
    for part in range(2):
        root,plan=paths(part)
        root.mkdir(exist_ok=True)
        assert not plan.exists()
        group=[r for r in background if r['task_index']//5==part]
        paired={r['case_id']:f"clean_t{r['task_index']:02d}_i{r['spec']['init_state_id']:02d}" for r in group}
        for alternate,clean in paired.items():
            references=[engine.read(original[k]['canonical_start_reference']) for k in (alternate,clean)]
            assert all(references[0][k]==references[1][k] for k in
                       ('proprio_sha256','post_warmup_simulator_state_sha256','instruction'))
        ids=sorted(set(paired)|set(paired.values()))
        records={arm:{cid:engine.record(results[cid],original[cid],protocol['identity_sha256']) for cid in ids}
                 for arm,results in lookup.items()}
        assert all(r['success'] for runs in records.values() for cid,r in runs.items() if cid in paired.values())
        files=(Path(__file__),BASE/'REPLAY_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',summary_path,dispatch,
               Path(engine.__file__),Path(engine.meter.__file__),evaluation.MANIFEST)
        p=dict(utc=now(),original_scores_only=True,existing_rollouts_only=True,policy_inference=False,
               records=records,paired_clean=paired,protocol=protocol['identity_sha256'],part=part,
               movement_threshold_metres=.02,sources={str(path):sha(path) for path in files})
        p['identity_sha256']=digest(p)
        write(plan,p)
        print('archived replays',part,len(ids)*len(records),flush=True)


def summarize():
    rows=[]
    sources={}
    gpu_seconds=0
    for part in range(2):
        root,plan=paths(part)
        receipt=root/'verified.json'
        result=engine.read(receipt)
        fixed=engine.read(plan)
        assert result['new_scored_rollouts']==result['training_updates']==0
        assert result['paired_clean']==fixed['paired_clean']
        sources.update({str(plan):sha(plan),str(receipt):sha(receipt)})
        gpu_seconds+=result['gpu_seconds']
        traces={arm:result['results'][arm]['results'] for arm in SIDES}
        for case,clean in result['paired_clean'].items():
            reference=traces['native'][clean]['telemetry']
            first=first_clean_object(reference)
            row=dict(case=case,clean=clean,first_moved_object_in_clean_reference=first,
                     task=fixed['records']['native'][case]['case']['task_index'])
            for arm,arm_traces in traces.items():
                shifted=arm_traces[case]
                clean_trace=arm_traces[clean]
                for current in (shifted,clean_trace):
                    fields=current['telemetry']
                    assert fields['subject_bodies']==reference['subject_bodies'] and fields['initial_goals']==reference['initial_goals']
                    np.testing.assert_allclose(fields['initial_subject_xyz'],reference['initial_subject_xyz'],rtol=0,atol=1e-10)
                row[arm]=dict(background=milestones(shifted,first),clean=milestones(clean_trace,first))
            rows.append(row)
    assert len({r['case'] for r in rows})==len(rows)==40
    groups={}
    for name,predicate in (('both_failed',lambda a,b:not a and not b),('new_gain',lambda a,b:not a and b),
                            ('new_loss',lambda a,b:a and not b),('both_success',lambda a,b:a and b)):
        pairs=[r for r in rows if predicate(r['native']['background']['success'],r['query_free']['background']['success'])]
        group=dict(cases=len(pairs),defined_object=sum(r['first_moved_object_in_clean_reference'] is not None for r in pairs))
        for arm in SIDES:
            scoped=[r[arm]['background'] for r in pairs if r['first_moved_object_in_clean_reference'] is not None]
            group[arm]=dict(no_contact=sum(r['first_contact'] is None for r in scoped),
                            no_bilateral_contact=sum(r['first_bilateral'] is None for r in scoped),
                            no_two_cm_move=sum(r['first_move_2cm'] is None for r in scoped),
                            at_least_one_new_predicate=sum(any(g['first_true'] is not None and not g['initial']
                                                              for g in r['goals']) for r in scoped))
        groups[name]=group
    path=BASE/'verified_mechanics.json'
    assert not path.exists()
    write(path,dict(utc=now(),groups=groups,rows=rows,fixed_background_cases=40,old_direct_scores_reused=True,
                    new_scored_rollouts=0,training_updates=0,gpu_seconds=gpu_seconds,source_sha256=sources))
    print(groups,flush=True)


def dispatch():
    from v110_key_selected_evaluation.dispatch_ood import submit

    freeze()
    records={}
    for part,node in enumerate(('compute-node','compute-node')):
        job=submit(['--nodelist='+node,'--time-min=00:28:00','--dependency=afterok:'+os.environ['SLURM_JOB_ID'],
                    str(BASE/'REPLAY_GPU.sbatch'),str(part)])
        assert job
        audit=submit(['--dependency=afterok:'+job,'--kill-on-invalid-dep=yes',str(BASE/'VERIFY_CPU.sbatch'),str(part),job])
        assert audit
        records[str(part)]=dict(replay=job,audit=audit,node=node)
        write(BASE/'worker_dispatch.json',dict(utc=now(),workers=records,original_actions_only=True))
    summary=submit(['--dependency=afterok:'+':'.join(r['audit'] for r in records.values()),
                     '--kill-on-invalid-dep=yes',str(BASE/'SUMMARY_CPU.sbatch')])
    assert summary
    write(BASE/'worker_dispatch.json',dict(utc=now(),workers=records,summary=summary,original_actions_only=True))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--part',type=int,choices=(0,1))
    cli.add_argument('--verify')
    cli.add_argument('--dispatch',action='store_true')
    cli.add_argument('--summary',action='store_true')
    args=cli.parse_args()
    if args.summary:
        summarize()
    elif args.dispatch:
        dispatch()
    else:
        folder,plan=paths(args.part)
        with patch.multiple(engine,BASE=folder,PLAN=plan):
            engine.verify(args.verify) if args.verify else engine.run()
