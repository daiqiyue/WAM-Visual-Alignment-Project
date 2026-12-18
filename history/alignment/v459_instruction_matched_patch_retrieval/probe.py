"""Re-run frozen patch retrieval with original clean donors matched by instruction."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v440_clean_patch_memory_retrieval import probe as prior


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
IDENTITY = ROOT.parent/'v454_task_identity_audit/task_identity.json'
HISTORY = prior.ROOT/'verified.json'
read = prior.read


def instruction_index(roster, dataset):
    train = {r['episode_index']:r for r in dataset['episodes'] if r['split']=='train'}
    tasks = {}
    for spec in roster:
        row = train[spec['episode']]
        assert spec['split']=='train' and row['task_index'] == spec['task']
        tasks.setdefault(row['instruction'], row['task_index'])
        assert tasks[row['instruction']] == row['task_index']
    assert len(tasks) == 10 and set(tasks.values()) == set(range(10))
    return tasks


def freeze():
    assert not PLAN.exists()
    prior.retrieval.fixture()
    old, identity, history = prior.checked(), read(IDENTITY), read(HISTORY)
    assert history['plan']==old['identity_sha256'] and history['new_rollouts']==history['updates']==0
    task_index = instruction_index(old['roster']['train'], read(prior.SPLIT))
    cases = [case for part in old['parts'].values() for case in part]
    assert len(cases)==len(set(cases))==40
    for case in cases:
        matched = identity['cases'][case]
        route = identity['benchmark_to_training'][str(matched['benchmark_task'])]
        assert task_index[route['instruction']] == matched['reference_task'] != matched['benchmark_task']
    planned = (Path(__file__), ROOT/'GPU.sbatch', ROOT/'CPU.sbatch', prior.PLAN, HISTORY, IDENTITY)
    p = dict(legacy=old['identity_sha256'], reference=old['reference'], parts=old['parts'], leads=old['leads'],
             instruction_to_train_task=task_index, expected_bank=history['bank_hash'],
             expected_cases={case:identity['cases'][case] for case in cases},
             sources={str(f):sha(f) for f in planned}, optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0,
             formal_holdout_accessed=False, change='Use observation instruction to choose the clean bank.',
             primary='Four-step physical XYZ RMS to the same-state clean action, by original lead. Compare to native, wrong-task archived retrieval and correct-task shifted query.',
             secondary='Eight-step gripper disagreement, first-four rotation, exact held clean parity, and fraction of donor choices altered by shifting.')
    p['identity_sha256'] = digest(p)
    write(PLAN,p)
    print('INSTRUCTION_MATCHED_PATCH_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


def render(part, suite, path):
    with patch.object(prior, 'ROOT', ROOT):
        prior.render(part,suite,path)


def score_plus(part, folder, out, p, source, starts, archive, runtime, encode, bank, positions):
    from wrappers.models import CurrentObservation

    original = read(prior.slots.parent.OLD_ACTIONS)['rows']
    rows = {}
    for case in p['parts'][part]:
        anchor = source['pairs'][case]
        instruction = starts['cases'][case]['actual']['instruction']
        assert instruction == starts['cases'][anchor]['actual']['instruction']
        task = p['instruction_to_train_task'][instruction]
        identity = p['expected_cases'][case]
        assert task == identity['reference_task']
        with (np.load(folder/f'{anchor}.npz', allow_pickle=False) as clean,
              np.load(folder/f'{case}.npz', allow_pickle=False) as plus):
            for lead in p['leads']:
                key = f'{case}:{lead}'
                old = original[key]
                assert old['task'] == identity['benchmark_task']
                prior.slots.regional.check_pair((clean,plus),out,anchor,case,lead,old,source,archive)
                obs = CurrentObservation(*(plus[f'{lead}_{name}'] for name in ('image','wrist','pose')),instruction)
                actions, details = prior.actions(runtime,obs,old['seed'],bank[task],positions,encode)
                assert actions['native'] == old['blocks']['ood']
                rows[key] = dict(task=old['task'],reference_task=task,instruction=obs.instruction,lead=lead,
                                 seed=old['seed'],physics=old['exact_physics'],blocks=actions,**details)
        if len(rows)%10==0:
            print('INSTRUCTION_MATCHED_PATCH_BLOCKS',part,len(rows),flush=True)
    return rows


def run(part):
    import torch
    from v259_gallery_attention import probe as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, old, source = checked(), prior.checked(), prior.slots.checked()
    assert old['identity_sha256']==p['legacy'] and source['identity_sha256']==p['reference']
    _,_,starts,archive = prior.slots.replay.inputs(source['snapshot'])
    out = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp', prefix='instruction_patch_') as work:
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-u','-m',__spec__.name,'render',part,suite,work],check=True)
        receipts = {str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json')
                    if f.stem in source['archive_render']}
        assert len(receipts)==30 and all(source['sources'][source['archive_render'][Path(f).stem]]==h for f,h in receipts.items())
        spec = native.checked()
        checkpoint = spec['source_checkpoint']
        runtime = prior.slots.regional.restored(out,source,checkpoint,spec)
        fingerprint = FrozenCheckpointFingerprint()
        assert fingerprint(runtime.model)==checkpoint['fingerprint'] and len(fingerprint.parameters)==336
        runtime.model.requires_grad_(False)
        encode = prior.retrieval.encoder(prior.spatial.DINO3)
        slots = prior.slots.INDICES
        indices = np.concatenate((slots['current_external'],slots['current_wrist']))
        assert np.array_equal(np.sort(indices),slots['current_both'])
        positions = torch.as_tensor(indices,device='cuda')
        with torch.no_grad():
            bank, bank_hash = prior.reference_bank(runtime,encode,old,positions)
            assert bank_hash==p['expected_bank']
            clean = prior.score_clean(runtime,encode,old,bank,positions,part)
            plus = score_plus(part,Path(work),out,p,source,starts,archive,runtime,encode,bank,positions)
        assert len(clean)==10 and len(plus)==40 and fingerprint(runtime.model)==checkpoint['fingerprint']
    write(out/'completed.json',dict(part=part,plan=p['identity_sha256'],bank_hash=bank_hash,clean=clean,
          plus=plus,render_receipts=receipts,optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0,
          temporary_images_removed=not Path(work).exists()))


def audit(job0, job1):
    p, source, old = checked(), prior.slots.checked(), read(HISTORY)
    truth = read(prior.slots.parent.OLD_ACTIONS)['rows']
    held = {r['episode']:r for r in old['clean']}
    updated, held_parity, receipts = {}, set(), {}
    for part,job in enumerate((job0,job1)):
        slurm_done(job)
        path = ROOT/f'GPU_{job}/completed.json'
        data = read(path)
        assert data['part']==str(part) and data['plan']==p['identity_sha256'] and data['bank_hash']==old['bank_hash']
        assert data['optimizer_updates']==data['new_rollouts']==data['plus_fit_inputs']==0 and data['temporary_images_removed']
        assert len(data['render_receipts'])==30
        for f,h in data['render_receipts'].items():
            assert sha(f)==h==source['sources'][source['archive_render'][Path(f).stem]]
        for row in data['clean']:
            episode = row['episode']
            assert episode not in held_parity and all(held[episode][k]==v for k,v in row.items())
            held_parity.add(episode)
        assert set(data['plus'])=={f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        assert not updated.keys() & data['plus'].keys()
        updated.update(data['plus'])
        receipts[str(path)] = sha(path)
    assert set(updated)==set(truth)==set(old['plus']) and len(updated)==80 and held_parity==set(held) and len(held_parity)==20
    for key,row in updated.items():
        case = key.rsplit(':',1)[0]
        identity = p['expected_cases'][case]
        archive = old['plus'][key]
        assert all(row[k]==archive[k] for k in ('task','lead','seed','physics'))
        assert row['blocks']['native']==archive['blocks']['native']==truth[key]['blocks']['ood']
        assert row['reference_task']==p['instruction_to_train_task'][row['instruction']]==identity['reference_task']
        row['metrics'] = prior.metrics(row['blocks'],truth[key]['blocks']['clean'])
        row['wrong_task_reference_metrics'] = archive['metrics']
    summary = {str(lead):prior.summarize([r['metrics'] for r in updated.values() if r['lead']==lead]) for lead in p['leads']}
    target = ROOT/'verified.json'
    assert not target.exists()
    write(target,dict(plan=p['identity_sha256'],sources=receipts,bank_sha256=p['expected_bank'],
                      held_clean_rows_exact=len(held_parity),correct_task_summary=summary,
                      wrong_task_summary=old['plus_summary'],held_clean_summary=old['clean_summary'],
                      rows=updated,optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0))
    print('INSTRUCTION_MATCHED_PATCH_VERIFIED',summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('part',choices=('0','1'))
    renderer = stages.add_parser('render')
    renderer.add_argument('part',choices=('0','1'))
    renderer.add_argument('suite',choices=('clean','plus'))
    renderer.add_argument('path')
    reviewer = stages.add_parser('audit')
    reviewer.add_argument('job0')
    reviewer.add_argument('job1')
    args = vars(cli.parse_args())
    {'freeze':freeze,'render':render,'run':run,'audit':audit}[args.pop('stage')](**args)
