"""Independently verify completed paired prefixes for wrist weighting and consensus."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess


ALIGNMENT = Path(__file__).resolve().parents[1]
SETTINGS = {
    'weighted20k': ('v119_wrist_change/paired_eval/20000','uniform_wrist','change_weighted_wrist'),
    'consensus': ('v163_correspondence_consensus/evaluation','correspondence','correspondence_consensus'),
}
PAIR_KEYS = ('case_id','suite','category','task_index','perturbation','protocol_sha256','policy_seed','init_state_id')


def load(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def completed(job):
    output=subprocess.check_output(['sacct','-j',job,'-X','-n','-P','-o','JobID,State,ExitCode'],text=True).strip()
    assert output==f'{job}|COMPLETED|0:0', (job,output)


def originals(experiment,where,ref,candidate,shard):
    if experiment=='consensus':
        path=where/f'verified_shard{shard}.json'
        if not path.exists():
            return None
        entry=load(path); rows=entry['rows'];completed(str(entry['job']))
        assert len(rows)==40 and all(r['arm']==ref for r in rows[::2]) and all(r['arm']==candidate for r in rows[1::2])
        return [rows[::2],rows[1::2]], {str(path):fingerprint(path)}

    paths=[where/a/f'verified_shard{shard}.json' for a in (ref,candidate)]
    if not all(f.exists() for f in paths):
        return None
    sides=[]
    for path,arm in zip(paths,(ref,candidate),strict=True):
        entry=load(path); rows=entry['rows'];assert entry['arm']==arm and entry['step']==20000 and len(rows)==20
        jobs={str(r['GPU_job']) for r in rows};assert len(jobs)==1
        completed(next(iter(jobs)));sides.append(rows)
    return sides,{str(path):fingerprint(path) for path in paths}


def runtime_evidence(row):
    file=Path(row['metadata']);assert fingerprint(file)==row['metadata_sha256']
    entry=load(file);assert bool(entry['success'])==bool(row['success']) and entry['steps']==row['steps']
    assert entry['reset_and_all_chunk_seeds_verified']
    guard=load(file.parent/'canonical_start_guard.json');assert guard['passed']
    timing=file.parent/'policy_timing.json'
    values=load(timing)['seconds'] if timing.exists() else []
    assert not values or len(values)==row['action_chunks']
    return guard['actual'],values


def verify(experiment):
    relative,ref,candidate=SETTINGS[experiment]; where=ALIGNMENT/relative
    sources={}; rows=[]; scores=defaultdict(lambda:dict(cases=0,reference=0,candidate=0,paired=dict(same=0,gain=0,loss=0),changed=[]))
    times={ref:[],candidate:[]};proposed=0;changes=0
    for shard in range(1,7):
        record=originals(experiment,where,ref,candidate,shard)
        if record is None:
            break
        sides,origin=record;sources.update(origin)
        for a,b in zip(*sides,strict=True):
            assert all(a[k]==b[k] for k in PAIR_KEYS) and a['suite']=='plus'
            if experiment=='consensus':assert a['checkpoint_sha256']==b['checkpoint_sha256']
            left,base_times=runtime_evidence(a);right,trials=runtime_evidence(b);assert left==right
            times[ref].extend(base_times);times[candidate].extend(trials)
            proposed+=b['action_chunks'];changes+=b.get('selected_alternate_draws',0)
            x,y=bool(a['success']),bool(b['success']);change='same' if x==y else 'gain' if y else 'loss'
            for g in ('Plus',a['category']):
                bucket=scores[g];bucket['cases']+=1;bucket['reference']+=x;bucket['candidate']+=y;bucket['paired'][change]+=1
                if change!='same':bucket['changed'].append(dict(case_id=a['case_id'],direction=change))
            rows.append(dict(**{k:a[k] for k in PAIR_KEYS},reference=x,candidate=y,shard=shard,canonical_start_verified=True))
    assert rows and len(rows)==len({r['case_id'] for r in rows})
    return dict(utc=datetime.now(timezone.utc).isoformat(),experiment=experiment,scope='contiguous verified exposed Plus development prefixes in fixed order',
                arms=dict(reference=ref,candidate=candidate),metrics=scores,source_sha256=sources,rows=rows,
                candidate_plans=proposed,alternate_plans=changes if experiment=='consensus' else None,
                latency_median={k:median(v) if v else None for k,v in times.items()})


def main():
    cli=ArgumentParser(description=__doc__);cli.add_argument('experiment',choices=tuple(SETTINGS));cli.add_argument('--out',type=Path)
    args=cli.parse_args(); result=verify(args.experiment)
    if args.out:
        with args.out.open('x') as file:
            json.dump(result,file,indent=2);file.write('\n')
    print(json.dumps(result['metrics'],indent=2))


if __name__=='__main__':
    main()
