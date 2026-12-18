"""Check whether the visually recovered keys and values need their original pairing."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
UPSTREAM = BASE.parent / 'v479_action_key_value'
CHECKPOINT_SOURCE = BASE.parent / 'v259_gallery_attention/plan.json'
ARMS = ('aligned', 'jointly_permuted', 'values_permuted')
SHIFT = 7


def read(path):
    return json.loads(Path(path).read_text())


def permutation():
    grid = np.arange(784).reshape(2, 14, 2, 14)
    moved = grid.copy()
    moved[0] = np.roll(grid[0], SHIFT, axis=-1)
    order = moved.ravel()
    np.testing.assert_array_equal(np.sort(order), np.arange(784))
    np.testing.assert_array_equal(order[392:], np.arange(392, 784))
    assert (order[:392] != np.arange(392)).all()
    return order


def fixture():
    order = permutation()
    rng = np.random.default_rng(17)
    q, k, v = (rng.normal(size=(n, 16)) for n in (4, 784, 784))

    def read_value(keys, values):
        logits = q @ keys.T / 4
        weights = np.exp(logits-logits.max(axis=-1, keepdims=True))
        return (weights / weights.sum(axis=-1, keepdims=True)) @ values

    reference = read_value(k, v)
    np.testing.assert_allclose(reference, read_value(k[order], v[order]), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(reference-read_value(k, v[order])) > .01


def freeze():
    assert not PLAN.exists()
    fixture()
    previous = read(UPSTREAM / 'plan.json')
    proof = read(UPSTREAM / 'verified.json')
    checkpoint = read(CHECKPOINT_SOURCE)['source_checkpoint']
    assert checkpoint['receipt']['sha256'] == previous['checkpoint'] and checkpoint['step'] == 10000
    assert previous['identity_sha256'] == proof['plan'] and len(proof['rows']) == 80
    assert all(sha(f) == h for f, h in previous['sources'].items())
    assert all(sha(f) == h for f, h in proof['sources'].items())
    files = (Path(__file__), BASE/'GPU.sbatch', BASE/'AUDIT.sbatch', UPSTREAM/'diagnose.py', CHECKPOINT_SOURCE,
             UPSTREAM/'plan.json', UPSTREAM/'verified.json', *map(Path, proof['sources']))
    plan = dict(parent=proof['plan'], arms=ARMS, permutation=permutation().tolist(), parts=previous['parts'],
                hard_cases=previous['hard_cases'], leads=previous['leads'], checkpoint=checkpoint,
                primary='First four XYZ RMS in all 23 fixed common background failures, each at 32 and 16 steps to grasp.',
                control='Use the same circular shift jointly in both projections or only in values. Within-camera current tokens only.',
                inputs='Privileged archived matching clean and Plus states, diagnosis only.',
                sources={str(path):sha(path) for path in files}, optimizer_updates=0, new_scores=0,
                plus_fit_inputs=0, formal_holdout_opened=False)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('KV_PAIRING_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    np.testing.assert_array_equal(plan['permutation'], permutation())
    return plan


def archived_rows():
    proof = read(UPSTREAM / 'verified.json')
    rows = {key:row for path in proof['sources'] for key,row in read(path)['rows'].items()}
    assert len(rows) == 80 and rows.keys() == proof['rows'].keys()
    return rows


def render(part, suite, directory):
    from v325_temporal_background_causality import slots

    checked()
    with patch.object(slots, 'BASE', BASE):
        slots.render(part, suite, directory)


def run(part):
    import torch
    from wrappers.models import CurrentObservation
    from v259_gallery_attention import probe as gallery
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v479_action_key_value import diagnose as parent
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, reference = checked(), parent.checked()
    archived = archived_rows()
    upstream, regional = parent.upstream, parent.regional
    fixtures = read(upstream.parent.OLD_ACTIONS)['rows']
    spec = gallery.checked()
    checkpoint = spec['source_checkpoint']
    assert checkpoint == plan['checkpoint'] and checkpoint['receipt']['sha256'] == reference['checkpoint']
    _, _, starts, archive = upstream.replay.inputs(reference['snapshot'])
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    with TemporaryDirectory(prefix='researcher_kv_pairing_', dir='/tmp') as temp, torch.no_grad():
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-u','-m','v502_key_value_pairing.probe','render',part,suite,temp],check=True)
        receipts = {str(path):sha(path) for suite in ('clean','plus') for path in (out/suite).glob('*.json')
                    if path.stem in reference['archive_render']}
        assert len(receipts)==30 and all(reference['sources'][reference['archive_render'][Path(f).stem]]==h
                                        for f,h in receipts.items())
        runtime = regional.restored(out, reference, checkpoint, spec)
        stamp = FrozenCheckpointFingerprint()
        before = stamp(runtime.model)
        assert before == checkpoint['fingerprint']
        runtime.model.requires_grad_(False)
        transformer = runtime.model.action_model.native.model.transformer_blocks
        blocks = [transformer[2*i].attn1 for i in range(8)]
        order = torch.tensor(plan['permutation'],device='cuda')
        rows, clean_contexts = {}, {}
        arrays = Path(temp)
        for case in plan['parts'][part]:
            anchor = reference['pairs'][case]
            instruction = starts['cases'][case]['actual']['instruction']
            assert instruction == starts['cases'][anchor]['actual']['instruction']
            with np.load(arrays/f'{anchor}.npz',allow_pickle=False) as a, np.load(arrays/f'{case}.npz',allow_pickle=False) as b:
                for lead in plan['leads']:
                    key = f'{case}:{lead}'
                    old = archived[key]
                    regional.check_pair((a,b),out,anchor,case,lead,fixtures[key],reference,archive)
                    clean, perturbed = (CurrentObservation(*(bundle[f'{lead}_{name}'] for name in ('image','wrist','pose')),
                                                           instruction) for bundle in (a,b))
                    seed = old['seed']
                    context = (anchor,lead,seed)
                    if context not in clean_contexts:
                        clean_memory = regional.memory(runtime,clean,seed)
                        np.testing.assert_array_equal(regional.action(runtime,clean,seed,clean_memory), old['actions']['matched_clean'])
                        clean_contexts[context] = clean_memory
                    clean_memory = clean_contexts[context]
                    native = regional.memory(runtime,perturbed,seed)
                    np.testing.assert_array_equal(regional.action(runtime,perturbed,seed,native), old['actions']['native'])
                    hybrid = regional.swap(clean_memory,native,upstream.INDICES['current_both'])
                    shifted = [item.index_select(1,order) for item in hybrid]
                    assert all(torch.equal(x[:,392:],y[:,392:]) for x,y in zip(shifted,native,strict=True))
                    output = {}
                    for arm, (keys,values) in zip(ARMS,((hybrid,hybrid),(shifted,shifted),(hybrid,shifted)),strict=True):
                        with ExitStack() as stack:
                            k = stack.enter_context(parent.substitute(blocks,native,keys,('to_k',)))
                            v = stack.enter_context(parent.substitute(blocks,native,values,('to_v',)))
                            action = regional.action(runtime,perturbed,seed,native)
                        assert k == [(i,'to_k') for i in range(8)]*4 and v == [(i,'to_v') for i in range(8)]*4
                        output[arm] = action.tolist()
                    np.testing.assert_array_equal(output['aligned'],old['actions']['keys_and_values'])
                    rows[key] = output
            print('KV_PAIRING_CASE',case,len(rows),flush=True)
        assert len(rows)==40 and stamp(runtime.model)==before
    write(out/'completed.json',dict(plan=plan['identity_sha256'],part=part,rows=rows,receipts=receipts,
                                   fingerprint=before,optimizer_updates=0,new_scores=0))


def audit(jobs):
    plan, archived = checked(), archived_rows()
    from v166_clean_object_motion_readout.probe import slurm_done

    rows, sources = {}, {}
    for part,job in enumerate(jobs):
        slurm_done(job)
        file = BASE/f'GPU_{job}/completed.json'
        result = read(file)
        assert result['part']==str(part) and result['plan']==plan['identity_sha256']
        assert result['optimizer_updates']==result['new_scores']==0 and result['fingerprint']==plan['checkpoint']['fingerprint']
        assert len(result['receipts'])==30 and all(sha(f)==h for f,h in result['receipts'].items())
        assert set(result['rows'])=={f'{case}:{lead}' for case in plan['parts'][str(part)] for lead in plan['leads']}
        sources[str(file)] = sha(file)
        for key,commands in result['rows'].items():
            base = archived[key]
            assert commands['aligned']==base['actions']['keys_and_values']
            xyz = {arm:np.asarray(action,dtype=np.float64)[:4,:3] for arm, action in commands.items()}
            target = np.asarray(base['actions']['matched_clean'],dtype=np.float64)[:4,:3]
            assert all(x.shape==(4,3) and np.isfinite(x).all() for x in xyz.values())
            errors = {name:float(np.sqrt(np.mean((x-target)**2))) for name,x in xyz.items()}
            drift = {name:float(np.sqrt(np.mean((x-xyz['aligned'])**2))) for name,x in xyz.items()}
            rows[key] = dict(case=base['case'],lead=base['lead'],xyz_rms=errors,drift_from_aligned=drift)
    assert rows.keys()==archived.keys()
    summary = {}
    for lead in plan['leads']:
        for subset, cases in [('all',set()),('common_failures',set(plan['hard_cases']))]:
            group = [r for r in rows.values() if r['lead']==lead and (not cases or r['case'] in cases)]
            assert len(group)==(23 if cases else 40)
            summary[f'{lead}_{subset}'] = {arm:dict(xyz_rms=float(np.mean([r['xyz_rms'][arm] for r in group])),
                drift_from_aligned=float(np.mean([r['drift_from_aligned'][arm] for r in group]))) for arm in ARMS}
    path = BASE/'verified.json'
    assert not path.exists()
    write(path,dict(plan=plan['identity_sha256'],sources=sources,summary=summary,rows=rows,new_scores=0,optimizer_updates=0))
    print('KV_PAIRING_VERIFIED',summary,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part',choices=('0','1'))
    render_args=sub.add_parser('render')
    render_args.add_argument('part',choices=('0','1'))
    render_args.add_argument('suite',choices=('clean','plus'))
    render_args.add_argument('directory')
    sub.add_parser('audit').add_argument('jobs',nargs=2)
    args=vars(parser.parse_args())
    {'freeze':freeze,'run':run,'render':render,'audit':audit}[args.pop('mode')](**args)
