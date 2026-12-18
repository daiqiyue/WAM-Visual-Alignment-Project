"""Audit each completed contiguous Plus shard without touching the locked final protocol."""

from collections import Counter
import csv
from pathlib import Path
import subprocess

from v33.common import ROOT, now, sha, write

from .audit import verify_case
from .closed_loop import ARM, EVAL, OUTPUT, cases_for_shard, checked_evaluation, model
from .production import read


def audit():
    manifest, protocol, training, _ = checked_evaluation()
    selected = model(training)
    files = {'native_5k': ROOT/'alignment/v100_native_relation_evaluation/full_results/rollouts.csv',
             'native_20k': ROOT/'alignment/v110_key_selected_evaluation/full_results/rollouts.csv'}
    opposite = {}
    for arm, path in files.items():
        with path.open(newline='') as stream:
            opposite[arm] = {r['case_id']: r for r in csv.DictReader(stream) if r['arm']=='none'}
        assert len(opposite[arm]) == 140
    rows, receipts = [], {}
    for shard in range(1,7):
        path = EVAL/'evaluation'/ARM/f'shard{shard}'/'status.json'
        if not path.is_file():
            break
        status=read(path)
        if status['status']!='completed':
            break
        job=status['GPU_job']
        slurm=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
        if slurm!=f'{job}|COMPLETED|0:0':
            break
        assert status['manifest_sha256']==manifest['identity_sha256'] and status['renderer_preflight']['all_four_exact']
        assert status['IPC']['bitwise_equal_physical_actions']
        for case, reported in zip(cases_for_shard(manifest,protocol,shard),status['results'],strict=True):
            key=case['case_id']; spec=case['spec']; root=OUTPUT/'rollouts'/case['suite']/key
            row=verify_case(root,case,selected,manifest,job)
            assert row['case_id']==reported['case_id']==key and row['success']==reported['success'] and row['steps']==reported['steps']
            result=dict(case_id=key,category=case['category'],task=case['task_index'],wrist=int(row['success']),candidate=row['metadata_sha256'])
            canonical=read(case['canonical_start_reference'])
            for arm, values in opposite.items():
                ref=values[key]
                metadata=Path(ref['metadata'])
                assert sha(metadata)==ref['metadata_sha256'] and sha(metadata.with_name('actions.npy'))==ref['executed_action_array_sha256']
                assert read(metadata.with_name('canonical_start_guard.json'))['actual']==canonical
                assert int(ref['policy_seed'])==spec['policy_seed'] and int(ref['init_state_id'])==spec['init_state_id']
                result[arm]=int(ref['success'])
            rows.append(result)
        receipts[job]=dict(path=str(path),sha256=sha(path))
    assert len(rows) and len(rows)==len({r['case_id'] for r in rows})
    metrics={}
    for kind in ('All','Light Conditions','Background Textures','Sensor Noise'):
        chosen=[r for r in rows if kind=='All' or r['category']==kind]
        metrics[kind]=dict(cases=len(chosen),**{arm:sum(r[arm] for r in chosen) for arm in ('wrist',*opposite)},
                           paired={arm:dict(Counter('gain' if r['wrist']>r[arm] else 'loss' if r['wrist']<r[arm] else 'same' for r in chosen))
                                   for arm in opposite})
    name=EVAL/f'verified_plus_prefix{len(rows)}.json'
    assert not name.exists()
    write(name,dict(utc=now(),scope='verified fixed exposed Plus prefix, not a final score',selected_checkpoint_step=selected['step'],
                    sources={str(p):sha(p) for p in files.values()},receipts=receipts,metrics=metrics,rows=rows))
    print(metrics,flush=True)


if __name__=='__main__':
    audit()
