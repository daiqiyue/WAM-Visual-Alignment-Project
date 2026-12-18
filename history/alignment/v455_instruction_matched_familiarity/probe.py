"""Correct prior DINOv3 retrieval identities without changing any clean calibration."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v444_start_phase_reference import probe as prior


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
MAPPING = ROOT.parent/'v454_task_identity_audit/task_identity.json'
PREVIOUS = prior.ROOT/'GPU_7250130.json'
MODES = prior.MODES
reference = prior.reference
read = reference.read


def freeze():
    fixed, old = read(reference.PLAN), read(prior.ROOT/'verified.json')
    old_raw = read(PREVIOUS)
    mapping = read(MAPPING)
    assert old['raw_sha256'] == sha(PREVIOUS) and old_raw['plan'] == old['plan']
    starts = []
    for r in fixed['starts']:
        bits = mapping['cases'][r['case']]
        assert r['task'] == bits['benchmark_task'] and r['category'] == bits['category']
        identity = mapping['benchmark_to_training'][str(bits['benchmark_task'])]
        assert identity['train_task'] == bits['reference_task']
        starts.append(dict(**r, reference_task=bits['reference_task'], instruction=identity['instruction']))
    assert len(starts)==140 and all(r['task']!=r['reference_task'] for r in starts)
    inputs = (Path(__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',MAPPING,reference.PLAN,prior.PLAN,
              PREVIOUS,prior.ROOT/'verified.json',Path(reference.retrieval.__file__))
    p = dict(sources={str(f):sha(f) for f in inputs}, starts=starts, train=fixed['train'],
             reference_plan=fixed['identity_sha256'], cutoffs={m:old['summary'][m]['cutoff'] for m in MODES},
             calibration='Reuse the exact original clean calibration values and held-independent results from v444.',
             bank='Six references per original training task; later and first-frame banks identical to v444.',
             change='Only replace benchmark-index lookup by the original training task resolved from the visible instruction.',
             plus_fit_inputs=0, new_rollouts=0, optimizer_updates=0, formal_holdout_accessed=False)
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print('INSTRUCTION_MATCHED_FAMILIARITY_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, original = checked(), reference.checked()
    assert p['reference_plan'] == original['identity_sha256']
    encode = reference.retrieval.encoder(reference.DINO3)
    dataset = Windows('train')
    bank = {mode:{} for mode in MODES}
    for mode in MODES:
        for t in range(10):
            refs = [r if mode=='later_bank' else dict(r,frame=0) for r in p['train'] if r['task']==t]
            assert len(refs)==6
            bank[mode][t] = torch.stack([encode(reference.prior.observation(dataset,r)[0]) for r in refs])
    old_scores = {r['case']:r['scores'] for r in read(PREVIOUS)['rows']['starts']}
    assert len(old_scores)==140
    rows = []
    for r in p['starts']:
        with np.load(r['observation'],allow_pickle=False) as data:
            text = str(data['instruction'].item())
            assert text == r['instruction']
            obs = CurrentObservation(data['image'],data['wrist_image'],data['proprio'],text)
        q = encode(obs)
        scores = {m:float(reference.retrieval.select(q,bank[m][r['reference_task']])[1].median()) for m in MODES}
        # Recomputing the legacy lookup checks that the encoder and image route are identical.
        original = {m:float(reference.retrieval.select(q,bank[m][r['task']])[1].median()) for m in MODES}
        assert all(abs(original[m]-old_scores[r['case']][m]) < 1e-6 for m in MODES)
        rows.append(dict(**r,scores=scores,wrong_task_reproduced=original))
    path = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}.json"
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],rows=rows,updates=0,new_rollouts=0,plus_fit_inputs=0))


def audit(job):
    slurm_done(job)
    p = checked()
    path = ROOT/f'GPU_{job}.json'
    raw = read(path)
    assert raw['plan']==p['identity_sha256'] and raw['updates']==raw['new_rollouts']==raw['plus_fit_inputs']==0
    rows = raw['rows']
    assert [{k:v for k,v in r.items() if k not in ('scores','wrong_task_reproduced')} for r in rows] == p['starts']
    assert len(rows)==140
    old = {r['case']:r['scores'] for r in read(PREVIOUS)['rows']['starts']}
    assert all(abs(r['wrong_task_reproduced'][m]-old[r['case']][m])<1e-6 for r in rows for m in MODES)
    results = {}
    for mode, threshold in p['cutoffs'].items():
        groups = {}
        for c,n in reference.CATEGORY_COUNTS.items():
            observations = [r for r in rows if r['category']==c]
            assert len(observations)==n
            corrected = [r['scores'][mode] for r in observations]
            assert all(-1.001<v<1.001 for v in corrected)
            legacy = [r['wrong_task_reproduced'][mode] for r in observations]
            groups[c] = dict(count=n, corrected_flagged=sum(v<threshold for v in corrected),
                             prior_flagged=sum(v<threshold for v in legacy),
                             paired_similarity_median=float(np.median(np.asarray(corrected)-np.asarray(legacy))))
        results[mode] = dict(cutoff=threshold,groups=groups)
    out = ROOT/'verified.json'
    assert not out.exists()
    write(out,dict(raw_sha256=sha(path), plan=p['identity_sha256'], scores=results, new_rollouts=0, model_updates=0))
    print('INSTRUCTION_MATCHED_FAMILIARITY_VERIFIED',results,flush=True)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze')
    sub.add_parser('run')
    sub.add_parser('audit').add_argument('job')
    args=vars(cli.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('stage')](**args)
