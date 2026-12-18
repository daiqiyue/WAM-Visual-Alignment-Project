"""Join independently accepted contiguous 10k comparisons by the frozen case and state."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'v129_motion_correspondence/development'
MOTION=ROOT/'v133_new_visual_motion/development'
WAYPOINT=ROOT/'v137_event_waypoint/development'
SETTINGS={
    'wrist':(NATIVE,'correspondence','correspondence'),
    'motion':(MOTION,None,'visual_motion_alignment'),
    'waypoint':(WAYPOINT,None,'event_waypoint_alignment'),
}
FIELDS=('case_id','task_index','category','suite','perturbation','init_state_id','policy_seed','protocol_sha256')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def source_path(root,arm,shard):
    return root/arm/f'verified_shard{shard}.json' if arm else root/f'verified_shard{shard}.json'


def audit(kind,write):
    previous=load(NATIVE/'plan.json'); root,subdir,arm=SETTINGS[kind]
    p=load(root/'plan.json'); reference=previous['models']['matched_native']['receipt']['sha256']
    if kind=='wrist':
        target=p['models']['correspondence']['receipt']['sha256']
    else:
        assert p['control_10k']==reference and p['protocol']==previous['protocol_sha256'] and p['cases']==previous['case_ids']
        target=p['point']['receipt']['sha256']
    sources, jobs, cases={str(NATIVE/'plan.json'):sha(NATIVE/'plan.json'),str(root/'plan.json'):sha(root/'plan.json')},[],[]
    for shard in range(7):
        refs=source_path(NATIVE,'matched_native',shard); candidate=source_path(root,subdir,shard)
        if not refs.is_file() or not candidate.is_file():break
        a,b=(load(f) for f in (refs,candidate))
        assert a['eval_plan_sha256']==previous['identity_sha256'] and b['eval_plan_sha256']==p['identity_sha256']
        assert len(a['rows'])==len(b['rows'])==20
        for x,y in zip(a['rows'],b['rows'],strict=True):
            assert x['checkpoint_sha256']==reference and y['checkpoint_sha256']==target
            assert x['arm']=='matched_native' and y['arm']==arm
            assert all(x[k]==y[k] for k in FIELDS) and x['case_id']==previous['case_ids'][len(cases)]
            files=[Path(q['metadata']) for q in (x,y)]
            assert [sha(f) for f in files]==[q['metadata_sha256'] for q in (x,y)]
            starts=[load(f.with_name('canonical_start_guard.json')) for f in files]
            assert all(s['passed'] for s in starts) and starts[0]['actual']==starts[1]['actual']
            cases.append(dict(**{k:x[k] for k in FIELDS},native=x['success'],candidate=y['success'],native_steps=x['steps'],candidate_steps=y['steps'],
                              native_video=x['video'],candidate_video=y['video']))
        sources.update({str(f):sha(f) for f in (refs,candidate)})
        jobs.extend([str(a['job']),str(b['job'])])
    assert cases and len({row['case_id'] for row in cases})==len(cases)
    terminal=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(jobs),'-o','JobID,State,ExitCode'],text=True).splitlines()
    assert set(terminal)=={f'{j}|COMPLETED|0:0' for j in jobs}
    metrics={}
    for category in ('Clean','Plus','Light Conditions','Background Textures','Sensor Noise'):
        group=[r for r in cases if r['category']==category or (category=='Plus' and r['suite']=='plus')]
        metrics[category]=dict(cases=len(group),native=sum(r['native'] for r in group),candidate=sum(r['candidate'] for r in group),
             wins=[r['case_id'] for r in group if r['candidate']>r['native']],losses=[r['case_id'] for r in group if r['candidate']<r['native']])
    found=metrics['Plus']['cases']; name=f'verified_paired_10k_clean20_plus{found}.json'
    output=root/name
    if write:
        assert not output.exists()
        report=dict(utc=datetime.now(timezone.utc).isoformat(),signed_scope=f'Clean 20, first {found} independently accepted exposed Plus cases',
                    kind=kind,complete_protocol=found==120,checkpoints=dict(native=reference,candidate=target),
                    protocol=previous['protocol_sha256'],metrics=metrics,rows=cases,source_sha256=sources)
        with output.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(kind,output,{name:(v['candidate'],v['native'],v['cases'],len(v['wins']),len(v['losses'])) for name,v in metrics.items()})


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('candidate',choices=tuple(SETTINGS));cli.add_argument('--write',action='store_true');args=cli.parse_args();audit(args.candidate,args.write)
