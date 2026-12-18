"""Independent clean20k study identities and bounded, lossless checkpoint IO."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess

from absolute_kv_teacher_feasibility.probe import ROOT,SHARED,read,write,sha,digest

BASE=Path(__file__).resolve().parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/teacher_mean_alignment'
ARMS=('mean_none','mean_task','mean_teacher')
MODES=dict(zip(ARMS,('none','task_mean','teacher_mean')))
CAP,OWN,OTHER=400_000_000_000,1_300_000_000,512_000_000


def done(job):
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode'],text=True)
    assert str(job)+'|COMPLETED|0:0' in raw,(job,raw)


def checked(arm):
    assert arm in ARMS
    p=read(BASE/'qualification_plans'/f'{arm}.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['arm']==arm and all(sha(ROOT/name)==h for name,h in p['sources'].items())
    return p


def du(path):
    return int(subprocess.check_output(['du','-sx','-B1','--',str(path)],text=True).split()[0]) if Path(path).exists() else 0


@contextmanager
def storage_room():
    # The previous study is closed: no reserve is silently borrowed from it.
    for job in ('7287569','7290312','7293658','7294939'):done(job)
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        actual,own=du(SHARED),du(ASSETS)
        projected=actual+max(0,OWN-own)+OTHER
        assert own<=OWN and projected<=CAP,(actual,own,projected,CAP)
        yield dict(allocated_Shared_bytes=actual,own_bytes=own,own_reservation=OWN,
                   other_reserved_bytes=OTHER,projected_bytes=projected,hard_cap=CAP)


def save_bundle(arm,runtime,opt,step,coverage,p,previous=None,weights_snapshot=False,final=False):
    """Only this new study's declared rolling recovery lease is replaceable.

    Permanent16/5k/10k snapshots retain all FP32 weights without optimizer.
    Latest and final retain complete optimizer/RNG; final hardlinks the latest
    immutable inode. No existing old-study checkpoint or permanent file is
    overwritten. Receipts explicitly state training-resume availability.
    """
    from v92_checkpoint_io.checkpoint import save
    assert arm in ARMS and step>10000 and not (weights_snapshot and final)
    folder=ASSETS/'training'/arm;folder.mkdir(parents=True,exist_ok=True)
    latest=folder/'recovery_latest.pt.gz';next_path=folder/'recovery_next.pt.gz'
    assert not next_path.exists() and not next_path.with_suffix('.gz.partial').exists()
    if previous is None:assert not latest.exists()
    else:
        assert previous['path']==str(latest) and latest.stat().st_size==previous['bytes']
        assert sha(latest)==previous['sha256']
    with storage_room() as capacity:
        full=save(next_path,runtime,opt,step,coverage,p,include_optimizer=True)
        assert full['bytes']<=100_000_000
        if previous is not None:assert sha(latest)==previous['sha256']
        os.replace(next_path,latest)
        full=dict(full,path=str(latest),role='rolling internal full recovery lease; replaced atomically at next boundary')
        snapshot=None
        if weights_snapshot:
            target=folder/f'checkpoint_{step}_weights.pt.gz';assert not target.exists()
            snapshot=save(target,runtime,opt,step,coverage,p,include_optimizer=False)
            assert snapshot['bytes']<=40_000_000 and not snapshot['exact_training_resume_available']
        if final:
            target=folder/f'checkpoint_{step}_full.pt.gz';assert not target.exists()
            os.link(latest,target)
            snapshot=dict(full,path=str(target),role='permanent final complete FP32 optimizer/RNG checkpoint')
        assert du(ASSETS)<=OWN and du(SHARED)<=CAP
    return dict(recovery=full,permanent=snapshot,capacity=capacity)
