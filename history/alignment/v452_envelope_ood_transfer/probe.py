"""Use archive-matched Plus frames to test transfer of one fixed representation correction."""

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
from v440_clean_patch_memory_retrieval import probe as replay
from v449_state_matched_visual_retrieval import qualify as index
from v451_clean_memory_envelope import geometry, qualify as clean
from . import conditioner


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
IDENTITY = ROOT.parent/'v454_task_identity_audit/task_identity.json'
ARMS = ('native', 'envelope', 'equal_norm_center')
read = replay.read


def freeze():
    p, source = read(clean.PLAN), replay.slots.checked()
    clean_receipt = clean.ROOT/'verified.json'
    held = read(clean_receipt)
    assert held['plan'] == p['identity_sha256'] and held['independent_clean_episodes'] == 71
    assert held['updated'] == held['new_rollouts'] == 0
    routes = read(index.PLAN)
    assert p['prior'] == routes['identity_sha256'] and p['checkpoint'] == source['checkpoint'] == routes['checkpoint']
    identity = read(IDENTITY)
    assert all(case in identity['cases'] for case in source['pairs'])
    inputs = (Path(__file__), Path(conditioner.__file__), Path(geometry.__file__), clean.PLAN, clean_receipt,
              index.PLAN, replay.slots.PLAN, replay.slots.parent.OLD_ACTIONS, IDENTITY, ROOT/'GPU.sbatch', ROOT/'CPU.sbatch')
    x = dict(sources={str(f): sha(f) for f in inputs}, archive=source['identity_sha256'],
             parts=source['parts'], pairs=source['pairs'], leads=source['leads'], arms=ARMS,
             task_identity=identity['benchmark_to_training'],
             same_state_reference='Archived native clean action block. It only enters scoring.',
             fit='No fit on Plus. Conditioners read observed RGB, proprio and instruction and original clean LIBERO-10 donors.',
             primary='At each lead, paired four-step XYZ RMS and full-eight-step gripper disagreement, with radial control at the same scale.',
             new_rollouts=0, plus_fit_inputs=0, updates=0, formal_holdout_accessed=False)
    x['identity_sha256'] = digest(x)
    assert not PLAN.exists()
    write(PLAN,x)
    print('ENVELOPE_OOD_TRANSFER_LOCKED', x['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


def render(part, suite, path):
    with patch.object(replay, 'ROOT', ROOT):
        replay.render(part, suite, path)


def score(part, folder, out, p, source, starts, archive, policy):
    from wrappers.models import CurrentObservation

    historical = read(replay.slots.parent.OLD_ACTIONS)['rows']
    rows = {}
    for case in p['parts'][part]:
        anchor = p['pairs'][case]
        instructions = starts['cases'][case]['actual']['instruction']
        assert instructions == starts['cases'][anchor]['actual']['instruction']
        with (np.load(folder/f'{anchor}.npz', allow_pickle=False) as clean_packet,
              np.load(folder/f'{case}.npz', allow_pickle=False) as source_packet):
            for lead in p['leads']:
                key = f'{case}:{lead}'
                old = historical[key]
                policy.slots.regional.check_pair((clean_packet, source_packet), out, anchor, case, lead, old, source, archive)
                observation = CurrentObservation(*(source_packet[f'{lead}_{k}'] for k in ('image','wrist','pose')), instructions)
                memory, diagnostics = policy.memories(observation, old['seed'])
                identity = p['task_identity'][str(old['task'])]
                assert instructions == identity['instruction'] and diagnostics['reference_task'] == identity['train_task']
                blocks = {a: policy.slots.regional.action(policy.runtime, observation, old['seed'], memory[a]).tolist() for a in ARMS}
                assert blocks['native'] == old['blocks']['ood']
                rows[key] = dict(task=old['task'], seed=old['seed'], lead=lead, physics=old['exact_physics'],
                                 blocks=blocks, diagnostics=diagnostics)
        if len(rows) % 10 == 0:
            print('ENVELOPE_OOD_TRANSFER_PART',part,len(rows),flush=True)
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
    p, source, orig = checked(), replay.slots.checked(), index.checked()
    assert p['archive'] == source['identity_sha256']
    _, _, starts, archive = replay.slots.replay.inputs(source['snapshot'])
    out = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp',prefix='envelope_matched_') as work:
        for suite in ('clean','plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', __spec__.name, 'render', part, suite, work], check=True)
        receipts = {str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json')
                    if f.stem in source['archive_render']}
        assert len(receipts)==30 and all(source['sources'][source['archive_render'][Path(path).stem]]==v for path,v in receipts.items())
        spec = native.checked()
        checkpoint = spec['source_checkpoint']
        rt = replay.slots.regional.restored(out, source, checkpoint, spec)
        fingerprint = FrozenCheckpointFingerprint()
        assert fingerprint(rt.model)==checkpoint['fingerprint']
        rt.model.requires_grad_(False)
        policy = conditioner.Conditioner(rt, orig)
        with torch.no_grad():
            rows = score(part,Path(work),out,p,source,starts,archive,policy)
        assert len(rows)==40 and fingerprint(rt.model)==checkpoint['fingerprint']
    write(out/'completed.json', dict(part=part,plan=p['identity_sha256'],rows=rows,render_receipts=receipts,
          new_rollouts=0,updates=0,plus_fit_inputs=0,temporary_images_removed=not Path(work).exists()))


def audit(job0,job1):
    p, source = checked(), replay.slots.checked()
    ref = read(replay.slots.parent.OLD_ACTIONS)['rows']
    rows, files = {}, {}
    for part, job in enumerate((job0,job1)):
        slurm_done(job)
        path=ROOT/f'GPU_{job}/completed.json'
        r=read(path)
        assert r['plan']==p['identity_sha256'] and r['part']==str(part)
        assert r['new_rollouts']==r['updates']==r['plus_fit_inputs']==0 and r['temporary_images_removed']
        assert len(r['render_receipts'])==30
        assert all(sha(path)==h==source['sources'][source['archive_render'][Path(path).stem]] for path,h in r['render_receipts'].items())
        assert set(r['rows'])=={f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        assert not (rows.keys() & r['rows'].keys())
        rows.update(r['rows'])
        files[str(path)]=sha(path)
    assert set(rows)==set(ref) and len(rows)==80
    training = {r['episode']:r['task'] for r in read(index.PLAN)['index']}
    with patch.object(replay, 'ARMS', ARMS):
        for key, r in rows.items():
            old = ref[key]
            assert r['blocks']['native'] == old['blocks']['ood'] and r['physics'] == old['exact_physics'] and r['seed'] == old['seed']
            task = p['task_identity'][str(old['task'])]['train_task']
            d = r['diagnostics']
            assert d['reference_task'] == task and len(set(d['donor_episodes'])) == 6
            assert all(training[ep] == task for ep in d['donor_episodes'])
            r['metrics'] = replay.metrics(r['blocks'], old['blocks']['clean'])
        summary = {str(t): replay.summarize([r['metrics'] for r in rows.values() if r['lead'] == t]) for t in p['leads']}
    target=ROOT/'verified.json'
    assert not target.exists()
    write(target,dict(plan=p['identity_sha256'], sources=files, summary=summary, rows=rows, new_rollouts=0, updates=0))
    print('ENVELOPE_OOD_TRANSFER_VERIFIED',summary,flush=True)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part',choices=('0','1'))
    r=sub.add_parser('render')
    r.add_argument('part',choices=('0','1'));r.add_argument('suite',choices=('clean','plus'));r.add_argument('path')
    a=sub.add_parser('audit')
    a.add_argument('job0');a.add_argument('job1')
    args=vars(cli.parse_args())
    {'freeze':freeze,'run':run,'render':render,'audit':audit}[args.pop('stage')](**args)
