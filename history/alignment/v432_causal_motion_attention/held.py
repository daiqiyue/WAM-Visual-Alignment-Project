"""Check causal-motion attention against measured actions on independent clean windows."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

import numpy as np

from v33.common import allocation, sha, write

from . import motion, probe, reader


BASE = motion.BASE
read = probe.read
ARMS = ('native', 'motion', 'shifted')


def run():
    import torch
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = probe.checked()
    selected = gallery.checked()
    point = selected['source_checkpoint']
    assert point['receipt']['sha256'] == plan['held_checkpoint']
    out = BASE / f"HELD_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restored(out, {'checkpoint': point['receipt']['sha256']}, point, selected)
    fp = FrozenCheckpointFingerprint()
    assert fp(runtime.model) == point['fingerprint']
    runtime.model.eval().requires_grad_(False)
    estimator = motion.Motion()
    clips = Windows('validation')
    episodes = {r['episode_index']:r for r in clips.episodes}
    rows = []
    assert len(episodes)==71
    with torch.no_grad():
        for idx in range(142):
            item = clips.get(idx)
            current = item['current']
            ep, frame = item['episode_index'], item['current_index']
            past = frame - motion.BLOCK
            assert past >= 0 and item['split']=='validation'
            previous = clips.at(dict(episode_index=ep,frame=past,task_index=episodes[ep]['task_index'],split='validation'))
            assert previous['episode_index']==ep and previous['current_index']==past
            assert previous['current'].instruction==current.instruction
            values, veto = estimator.compute(current.instruction,previous['current'].image,current.image)
            seed = 246000+2000*ep+frame
            baseline = runtime.predict_action(current,seed)
            if values.any():
                actual = []
                for mask in (values,motion.shifted(values)):
                    with reader.applied(runtime,torch.from_numpy(mask.ravel().copy()).cuda()) as measured:
                        actual.append(runtime.predict_action(current,seed))
                    assert len(measured)==32
            else:
                actual = [baseline,baseline]
            predictions = [normalized_actions(a,runtime.adapter.stats).tolist() for a in (baseline,*actual)]
            rows.append(dict(episode=ep,frame=frame,past=past,seed=seed,active=int(np.count_nonzero(values)),veto=bool(veto),
                             predictions=predictions,target=item['actions'].tolist(),mask=item['action_mask'].tolist()))
    assert len(rows)==142 and fp(runtime.model) == point['fingerprint']
    write(out/'completed.json',dict(plan=plan['identity_sha256'],source_code_sha256=sha(__file__),rows=rows,
                                    no_policy_weights_updated=True,held_original_clean_only=True))
    print('CAUSAL_MOTION_HELD_MEASURED',len(rows),flush=True)


def audit(job):
    state = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
    assert state == f'{job}|COMPLETED|0:0'
    source = BASE/f'HELD_{job}/completed.json'
    result=read(source)
    assert result['plan']==probe.checked()['identity_sha256'] and result['source_code_sha256']==sha(__file__)
    assert result['no_policy_weights_updated'] and result['held_original_clean_only']
    assert len(result['rows'])==142 and len({r['episode'] for r in result['rows']})==71
    rows=[]
    for r in result['rows']:
        assert r['frame']-r['past']==motion.BLOCK and r['seed']==246000+2000*r['episode']+r['frame']
        a=np.asarray(r['predictions'])
        d=np.abs(a[...,:6]-np.asarray(r['target'])[None,:,:6])
        mask=np.asarray(r['mask'],dtype=bool)
        assert a.shape==(3,8,7) and np.isfinite(a).all()
        if not r['active']:
            np.testing.assert_array_equal(a[0],a[1])
            np.testing.assert_array_equal(a[0],a[2])
        summary={}
        for sl,name in ((slice(0,3),'translation'),(slice(3,6),'rotation')):
            m=mask[:4,sl]
            assert m.any()
            summary[name]=d[:,:4,sl][:,m].mean(axis=1).tolist()
        rows.append(dict(episode=r['episode'],frame=r['frame'],active=r['active'],veto=r['veto'],
                         changed_actions=not np.array_equal(a[0],a[1]),errors=summary))
    means={key:dict(zip(ARMS,np.mean([r['errors'][key] for r in rows],axis=0).tolist(),strict=True))
           for key in ('translation','rotation')}
    p=BASE/'held_verified.json'
    assert not p.exists()
    write(p,dict(source_sha256=sha(source),source=str(source),rows=rows,means=means,
                 changed=sum(r['changed_actions'] for r in rows)))
    print('CAUSAL_MOTION_HELD_VERIFIED',means,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('run')
    sub.add_parser('audit').add_argument('job')
    args=vars(cli.parse_args())
    {'run':run,'audit':audit}[args.pop('stage')](**args)
