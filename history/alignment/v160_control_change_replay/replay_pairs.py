"""Read simulator milestones from already scored paired policy trajectories."""

from argparse import ArgumentParser
import json
import multiprocessing
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from v33.common import ROOT, allocation, digest, now, sha, write
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from v121_adapter_interpolation import evaluation
from v149_background_contact_replay import replay as meter
from v149_background_contact_replay.verify import row as telemetry


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SOC = ROOT / 'alignment'
FAMILIES = {'map': (SOC / 'v143_spatial_grasp_policy/development', 'detached', 'aligned', 'verified_plus_prefix40_readback.json'),
            'weighted': (SOC / 'v119_wrist_change/paired_eval/20000', 'uniform_wrist', 'change_weighted_wrist', 'prefix40_readback.json')}


def read(path):
    return json.loads(Path(path).read_text())


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path,value in p['sources'].items())
    assert p['existing_rollouts_only'] and not p['policy_inference']
    return p


def record(source, case, protocol):
    assert source['protocol_sha256'] == protocol and source['category'] == case['category']
    assert source['case_id'] == case['case_id'] and int(source['policy_seed']) == case['spec']['policy_seed']
    assert int(source['init_state_id']) == case['spec']['init_state_id']
    meta = Path(source['metadata'])
    actions = meta.with_name('actions.npy')
    assert sha(meta) == source['metadata_sha256'] and sha(actions) == source['executed_action_array_sha256']
    orig = read(meta)
    assert orig['status'] == 'completed' and orig['steps'] == source['steps'] and orig['success'] == bool(source['success'])
    assert orig['checkpoint_sha256'] == source['checkpoint_sha256']
    reference = Path(case['canonical_start_reference'])
    assert sha(reference) == case['canonical_reference_sha256']
    guard = read(meta.with_name('canonical_start_guard.json'))
    assert guard['passed'] and guard['actual'] == read(reference)
    return dict(case=case, actions=str(actions), actions_sha256=source['executed_action_array_sha256'],
                metadata=str(meta), metadata_sha256=source['metadata_sha256'], steps=source['steps'],
                success=bool(source['success']), termination=orig['termination_reason'])


def freeze():
    assert not PLAN.exists()
    _, protocol = evaluation.checked()
    origins = {case['case_id']:case for case in protocol['cases']}
    reports, sources = {}, [Path(__file__), Path(meter.__file__), BASE / 'REPLAY_GPU.sbatch',
                            BASE / 'VERIFY_CPU.sbatch', SOC/'v149_background_contact_replay/verify.py', evaluation.MANIFEST]
    arms = {}
    for family,(folder,left,right,summary_file) in FAMILIES.items():
        report = read(folder / summary_file)
        reports[family] = {r['case_id']:r for r in report['rows'] if r['category']=='Background Textures'}
        sources.append(folder/summary_file)
        arms[family] = {}
        for arm in (left,right):
            paths = [folder/arm/f'verified_shard{i}.json' for i in (0,1,2)]
            sources.extend(paths)
            items = [r for path in paths for r in read(path)['rows']]
            assert len(items)==len({r['case_id'] for r in items})==60
            arms[family][arm] = {r['case_id']:r for r in items}
    assert set(reports['map'])==set(reports['weighted'])
    changed = {case for group in reports.values() for case,r in group.items() if r['reference'] != r['candidate']}
    assert changed
    relevant = {origins[case]['task_index'] for case in changed}
    controls = {}
    for task in sorted(relevant):
        choices = [case for case in reports['map'] if origins[case]['task_index']==task and
                   all(not group[case]['reference'] and not group[case]['candidate'] for group in reports.values())]
        controls[task] = min(choices) if choices else None
    backgrounds = sorted(changed | {case for case in controls.values() if case})
    paired = {key: f"clean_t{origins[key]['task_index']:02d}_i{origins[key]['spec']['init_state_id']:02d}" for key in backgrounds}
    for variant, clean in paired.items():
        starts = [read(origins[x]['canonical_start_reference']) for x in (variant, clean)]
        assert all(starts[0][k]==starts[1][k] for k in ('instruction','proprio_sha256','post_warmup_simulator_state_sha256'))
    cases = sorted(set(paired) | set(paired.values()))
    paths = {f'{family}/{arm}': {key:record(rows[key],origins[key],protocol['identity_sha256']) for key in cases}
             for family,side in arms.items() for arm,rows in side.items()}
    p = dict(utc=now(), protocol=protocol['identity_sha256'], changes=sorted(changed), common_failures=controls,
             paired_clean=paired, records=paths, existing_rollouts_only=True, policy_inference=False,
             movement_threshold_metres=.02, sources={str(path):sha(path) for path in sources})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print(len(changed),'changed background outcomes',len(backgrounds),'background scenes',len(cases)*len(paths),'preserved action sequences',flush=True)


def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    p=checked()
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}'; out.mkdir()
    ctx=multiprocessing.get_context('spawn')
    paths={}
    for suite in ('clean','plus'):
        parent, child=ctx.Pipe()
        render=ctx.Process(target=meter.render_server,args=(child,suite,str(out/suite)))
        render.start()
        child.close()
        try:
            for arm,cases in p['records'].items():
                destination=out/arm
                destination.mkdir(parents=True,exist_ok=True)
                for key,item in cases.items():
                    if item['case']['suite']==suite:
                        meter.replay(item,render,parent,destination)
                        paths[f'{arm}/{key}']=sha(destination/key/'completed.json')
                        write(out/'progress.json',dict(completed=len(paths),hashes=paths))
        finally:
            stop_renderer(render,parent)
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],hashes=paths,
                                   replayed_archived_commands_only=True,new_scored_rollouts=0,training_updates=0))


def verify(job):
    fields=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert fields[:3]==[job,'COMPLETED','0:0']
    p=checked(); out=BASE/f'GPU_{job}'; receipt=read(out/'completed.json')
    assert receipt['job']==job and receipt['plan']==p['identity_sha256'] and receipt['replayed_archived_commands_only']
    assert receipt['new_scored_rollouts']==receipt['training_updates']==0
    results={}
    for arm,cases in p['records'].items():
        rows={}
        for key,original in cases.items():
            location=out/arm/key
            result=read(location/'completed.json')
            assert sha(location/'completed.json')==receipt['hashes'][f'{arm}/{key}']
            assert result['steps']==original['steps'] and result['success']==original['success']
            assert result['exact_start'] and result['exact_termination'] and result['exact_action_sha256']==original['actions_sha256']
            assert all(sha(location/name)==h for name,h in result['hash_sources'].items())
            assert read(location/'first_observation.json')==read(original['case']['canonical_start_reference'])
            assert read(location/'raw_initial_state_guard.json')['passed']
            trace=read(location/'contact_trace.json')
            actions=np.load(location/'actions.npy',allow_pickle=False)
            physical=telemetry(trace,actions,p['movement_threshold_metres'])
            assert all(physical['final_goals'])==original['success']
            rows[key]=dict(success=original['success'],steps=original['steps'],telemetry=physical)
        results[arm]=dict(results=rows)
    assert sum(len(a['results']) for a in results.values())==len(receipt['hashes'])
    report=BASE/'verified.json'
    assert not report.exists()
    write(report,dict(utc=now(),job=job,gpu_seconds=int(fields[3]),paired_clean=p['paired_clean'],results=results,
                      receipt_sha256=sha(out/'completed.json'),new_scored_rollouts=0,training_updates=0))
    print(len(receipt['hashes']),'original action sequences reverified',flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    cli.add_argument('--verify')
    args=cli.parse_args()
    freeze() if args.freeze else verify(args.verify) if args.verify else run()
