"""Expand the verified clean object-position labels over the original LIBERO-10 split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import dist
import os
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v165_clean_transport_registration import extend


BASE=Path(__file__).resolve().parent
DESIGN=BASE/'design.json'
SPLIT=ROOT/'dataset_split_v3.json'
BDDL=ROOT/'phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10'


def read(path):
    return extend.read(path)


def freeze():
    assert not DESIGN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    language={}
    for path in sorted(BDDL.glob('*.bddl')):
        request,=re.findall(r'\(:language\s+([^\r\n()]+)\)',path.read_text())
        assert request not in language
        language[request]=path
    data=read(SPLIT); existing=read(extend.PLAN)
    assert existing['only_original_clean'] and existing['no_simulated_rgb_for_training']
    solved={name for name,_ in extend.TASKS.values()}
    groups=defaultdict(list)
    for row in data['episodes']:
        assert row['instruction'] in language and row['split'] in {'train','validation'}
        if row['instruction'] not in solved:
            groups[row['task_index']].append(row)
    specs=[]
    for index,rows in sorted(groups.items()):
        request,={r['instruction'] for r in rows}
        file=language[request]
        specs.append(dict(task=f't{index:02d}',task_index=index,instruction=request,bddl=file.stem,
                          bddl_sha256=sha(file),episodes=sorted(rows,key=lambda r:r['episode_index'])))
    assert len(specs)==8 and sum(len(r['episodes']) for r in specs)==289
    cases=[e for entry in specs for e in entry['episodes']]
    assert Counter(e['split'] for e in cases)=={'train':235,'validation':54}
    assert len({e['episode_index'] for e in cases})==len(cases)
    sources=(Path(__file__),SPLIT,extend.PLAN,Path(extend.__file__),Path(extend.probe.__file__),
             BASE/'PREPARE_CPU.sbatch',BASE/'REGISTER_GPU.sbatch',BASE/'AUDIT_CPU.sbatch')
    p=dict(utc=now(),historical_split=data['identity_sha256'],repo=data['repo_id'],tasks=specs,
           original_clean_only=True,no_simulated_rgb_for_training=True,existing_labels_unchanged=True,
           settings=existing['settings'],admission=existing['admission'],sources={str(f):sha(f) for f in sources})
    p['identity_sha256']=digest(p);write(DESIGN,p)
    print([(entry['task'],Counter(r['split'] for r in entry['episodes'])) for entry in specs],flush=True)


def checked():
    p=read(DESIGN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(k)==v for k,v in p['sources'].items())
    return p


def array_entry(p):
    index=int(os.environ['SLURM_ARRAY_TASK_ID']);return p['tasks'][index]


def plan_path(spec):
    return BASE/f"plan_{spec['task']}.json"


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=checked();spec=array_entry(p);task=spec['task'];path=plan_path(spec)
    assert not path.exists()
    out=BASE/f"CPU_{task}_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    source_bddl=BDDL/f"{spec['bddl']}.bddl";assert sha(source_bddl)==spec['bddl_sha256']
    with patch.dict(extend.TASKS,{task:(spec['instruction'],spec['bddl'])}):
        matched=extend.prepare_task(task,ROOT/'phase1/assets'/p['repo'],spec['episodes'],out)
    permitted={r['episode_index']:r['split'] for r in spec['episodes']}
    assert all(permitted[r['episode']]==r['split'] for r in matched['records'])
    assert len(matched['records'])+len(matched['unmatched'])==len(permitted)
    plan=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],tasks={task:matched},settings=p['settings'],admission=p['admission'],
              design=p['identity_sha256'],only_original_clean=True,no_policy_updates=True,
              sources={str(DESIGN):sha(DESIGN),str(source_bddl):sha(source_bddl),**p['sources']})
    plan['identity_sha256']=digest(plan);write(path,plan)
    print(task,matched['by_split'],matched['unmatched'],matched['range_bytes'],flush=True)


def register():
    p=checked(); spec=array_entry(p);task=spec['task'];path=plan_path(spec)
    prior=read(path);assert prior['design']==p['identity_sha256']
    with patch.multiple(extend,BASE=BASE,PLAN=path):
        extend.run(task)


def exact_counts(folder,done):
    output=defaultdict(Counter)
    for item in done['results']:
        path=folder/f"episode_{item['episode']}.json";assert sha(path)==item['sha256']
        evidence=read(path); assert evidence['episode']==item['episode'] and evidence['split']==item['split']
        scope=output[item['split']];scope['qualified_replays']+=1
        rows={r['frame']:r for r in evidence['rows']};scope['sampled_frames']+=len(rows)
        for name,metric in item['metrics']['objects'].items():
            selected={frame:r['replay_object_xyz'][name] for frame,r in rows.items()
                      if r['pose_ok'] and all(v['accepted'] for v in r['views'][name].values())}
            movements=[dist(z,selected[t+8]) for t,z in selected.items() if t+8 in selected]
            moving=sum(v>=.02 for v in movements)
            assert (len(selected),len(movements),moving)==(metric['joint_frames'],metric['verified_horizon_pairs'],metric['joint_pairs_move_2cm'])
            scope['both_camera_windows']+=len(movements);scope['moving_windows']+=moving
            if moving:scope[f'moving_demos_{name}']+=1
        scope['moving_demos_any_object']+=any(v['joint_pairs_move_2cm'] for v in item['metrics']['objects'].values())
    for r in done['rejected']:output[r['split']]['rejected_replays']+=1
    return {k:dict(v) for k,v in output.items()}


def audit(gpu_array):
    design=checked(); report={}
    for i,spec in enumerate(design['tasks']):
        task=spec['task'];want=f'{gpu_array}_{i}'
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',want,'-o','JobID,State,ExitCode'],text=True).strip()
        observed=[line.split('|') for line in state.splitlines() if line.startswith(want+'|')]
        if observed!=[[want,'COMPLETED','0:0']]:
            report[task]=dict(scheduler=state,completed=False);continue
        plan=read(plan_path(spec));limit=plan['tasks'][task]['records']; matched={r['episode']:r['split'] for r in limit}
        candidates=[]
        for folder in BASE.glob(f'{task}_*'):
            r=folder/'completed.json'
            if r.is_file():
                done=read(r)
                if done['plan']==plan['identity_sha256']:candidates.append((folder,r,done))
        (folder,source,done),=candidates
        assert done['task']==task and done['original_clean_only'] and done['no_training'] and done['novel_policy_rollouts']==0
        assert {r['episode']:r['split'] for r in done['results']+done['rejected']}==matched
        counts=exact_counts(folder,done)
        report[task]=dict(completed=True,task_index=spec['task_index'],instruction=spec['instruction'],counts=counts,
                          matched_by_split=plan['tasks'][task]['by_split'],source=str(source),sha256=sha(source))
    path=BASE/'verified.json';assert not path.exists()
    write(path,dict(utc=now(),gpu_array=gpu_array,design=design['identity_sha256'],tasks=report,
                    original_clean_only=True,no_policy_updates=True,new_rollouts=0))
    print(report,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','prepare','register','audit'))
    cli.add_argument('--gpu-array')
    opts=cli.parse_args()
    if opts.mode=='audit':audit(opts.gpu_array)
    else:{'freeze':freeze,'prepare':prepare,'register':register}[opts.mode]()
