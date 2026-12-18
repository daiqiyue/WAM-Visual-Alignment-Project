"""Check an earlier causal position alarm using only original clean calibration."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import sha, write
from v493_pregrasp_coverage import readback as earlier


ROOT=Path(__file__).resolve().parent
DIAGNOSTIC=earlier.ROOT/'verified.json'
TIMING=ROOT.parent/'v495_pregrasp_trigger_visual_bound/archived_equal_remaining_time.json'
STRIDE=8
PHASES=range(STRIDE,129,STRIDE)
REFERENCE_MINIMUM=12
MARGIN=.01


def load_clean():
    manifest=earlier.dataset.read(earlier.dataset.SPLIT)
    source=earlier.dataset.ROOT/'phase1/assets'/manifest['repo_id']/'data/chunk-000'
    previous=earlier.dataset.read(DIAGNOSTIC)
    examples=defaultdict(list)
    for row in manifest['episodes']:
        name=earlier.dataset.label(row['instruction'])
        ep=row['episode_index']
        path=source/f'episode_{ep:06d}.parquet'
        prior=next(record for record in previous['clean_data'][name] if record['episode']==ep)
        assert sha(path)==prior['sha256']
        table=pq.read_table(path,columns=['observation.state','action','frame_index'])
        assert np.array_equal(table['frame_index'].to_numpy(),np.arange(row['length']))
        coords=np.asarray(table['observation.state'].to_pylist(),dtype=np.float64)[:,:3]
        commands=np.asarray(table['action'].to_pylist(),dtype=np.float64)[:,6]
        assert np.isin(commands,(0.,1.)).all()
        closure=earlier.sustained_close(commands<.5)
        assert closure==prior['close']
        examples[name].append(dict(ep=ep,split=row['split'],relative_xyz=coords-coords[0],close=closure,
                                   closed=commands<.5,source=str(path),source_sha256=prior['sha256']))
    assert Counter(row['split'] for values in examples.values() for row in values)=={'train':308,'validation':71}
    return examples


def envelopes(groups):
    output={}
    for task,rows in groups.items():
        entries=[entry for entry in rows if entry['split']=='train']
        output[task]={}
        for step in PHASES:
            train=[r['relative_xyz'][step] for r in entries if step<len(r['relative_xyz']) and
                   (r['close'] is None or step<=r['close'])]
            if len(train)<REFERENCE_MINIMUM:
                continue
            center=np.median(train,axis=0)
            radius=float(np.quantile(np.linalg.norm(train-center,axis=1),.95,method='higher'))+MARGIN
            output[task][step]=dict(center=center.tolist(),radius=radius,training_episodes=len(train))
    return output


def alarm(steps, relative_xyz, closed, limits):
    preceding=False
    closure=earlier.sustained_close(closed)
    details=[]
    first=None
    for t,xyz in zip(steps,relative_xyz,strict=True):
        point=limits.get(int(t))
        if point is None or (t>0 and closed[t-1]) or (closure is not None and t>=closure+earlier.FIRST_CLOSE):
            preceding=False
            continue
        distance=float(np.linalg.norm(xyz-point['center']))
        outside=distance>point['radius']
        details.append(dict(step=int(t),distance=distance,limit=point['radius'],outside=outside))
        if preceding and outside and first is None:
            first=int(t)
        preceding=outside
    return first,details


def main():
    assert earlier.sustained_close(np.zeros(32,dtype=bool)) is None
    p=earlier.dataset.read(DIAGNOSTIC)
    assert not p['formal_holdout_opened']
    examples=load_clean()
    bands=envelopes(examples)
    sources={str(path):sha(path) for path in (Path(__file__),Path(earlier.__file__),DIAGNOSTIC,TIMING,earlier.ARCHIVE,earlier.dataset.SPLIT)}
    val=[]
    for task,rows in examples.items():
        for record in rows:
            if record['split']!='validation':
                continue
            xyz=record['relative_xyz']
            steps=np.arange(0,len(xyz),STRIDE)
            first,vals=alarm(steps,xyz[steps],record['closed'],bands[task])
            val.append(dict(episode=record['ep'],first_warning=first,observed=len(vals)))

    _,protocol=earlier.reference.checked()
    cases={row['case_id']:row for row in protocol['cases']}
    native=earlier.reference.raw_roster()
    measured={}
    for row in earlier.dataset.read(earlier.ARCHIVE)['rows']:
        cid=row['case']
        prior=p['rows'][cid]
        folder=Path(row['metadata']).parent
        trace=folder/'trajectory_route.jsonl'
        assert sha(trace)==row['trace_sha256']
        sources[str(trace)]=row['trace_sha256']
        records=[json.loads(line) for line in trace.read_text().splitlines()]
        records=[item for item in records if prior['censored'] is None or item['step']<=prior['censored']]
        steps=np.asarray([item['step'] for item in records])
        assert np.array_equal(steps,np.arange(len(steps))*STRIDE)
        position=np.asarray([item['proprio'][:3] for item in records],dtype=np.float64)
        native_path=Path(native[cid]['metadata']).with_name('actions.npy')
        assert sha(native_path)==native[cid]['executed_action_array_sha256']
        assert p['sources'][str(native_path)]==native[cid]['executed_action_array_sha256']
        sources[str(native_path)]=native[cid]['executed_action_array_sha256']
        original=np.load(native_path,allow_pickle=False)
        shadow=np.load(folder/'actions.npy',allow_pickle=False)
        stop=len(original) if row['switch_step'] is None else row['switch_step']
        np.testing.assert_array_equal(original[:stop],shadow[:stop])
        assert prior['closure']==earlier.sustained_close(original[:,6]>0)
        task=earlier.dataset.label(earlier.dataset.read(cases[cid]['canonical_start_reference'])['instruction'])
        first,details=alarm(steps,position-position[0],original[:,6]>0,bands[task])
        measured[cid]=dict(category=prior['category'], common=prior['common'],first_warning=first,
                           later_gate=prior['triggers']['joint'],native_success=prior['original_success'],observed=details,
                           archive_censored=prior['censored'])
    assert len(val)==71 and len(measured)==140
    report={}
    for category in ('Clean','Light Conditions','Background Textures','Sensor Noise','Plus','Common background failures'):
        selected=[row for row in measured.values() if row['category']==category or category=='Plus' and row['category']!='Clean'
                  or category=='Common background failures' and row['common']]
        hit=[row for row in selected if row['first_warning'] is not None]
        report[category]=dict(n=len(selected),hit=len(hit),native_success_hit=sum(row['native_success'] for row in hit),
           at_or_before_64=sum(row['first_warning']<=64 for row in hit),
           earlier_than_later_gate=sum(row['later_gate'] is not None and row['first_warning']<row['later_gate'] for row in hit),
           of_later_gate_cases=sum(row['later_gate'] is not None for row in hit))
    write(ROOT/'verified.json',dict(sources=sources,bands=bands,validated_demonstrations=val,rows=measured,
          report=report,threshold_input='Original clean train only', future_policy_observations=False,
          new_optimizer_updates=0,new_scored_rollouts=0))
    print('EARLY_APPROACH_ENVELOPE',report,'held clean warnings',sum(r['first_warning'] is not None for r in val),flush=True)


if __name__=='__main__':
    main()
