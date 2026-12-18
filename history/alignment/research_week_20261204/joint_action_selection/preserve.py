"""Preserve the measured numeric assets under the team's storage lock."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
TEAM=Path('/path/to/shared')
DEST=TEAM/'assets/cosmos_visual_alignment/joint_action_selection_dec04'
CAP=400_000_000_000

def disk_use(folder):
    return int(subprocess.check_output(['du','-sx','-B1',str(folder)],text=True).split()[0])

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    fit=json.loads((HERE/'results/completed.json').read_bytes())
    trial=json.loads((HERE/'development/completed.json').read_bytes())
    files={Path(k):v for k,v in fit['source'].items()}
    files[HERE/'results/scorers.npz']=fit['weights']
    for job in trial['jobs']:
        d=HERE/('direct_'+job)
        for r in json.loads((d/'completed.json').read_bytes())['rows']:
            loc=d/r['arm']/r['case']
            files[loc/'actions.npy']=r['actions']
            files[loc/'initial_sim_state.npy']=digest(loc/'initial_sim_state.npy')
    for suite in ('clean','plus'):
        snap=HERE/'GPU_7552307'
        files[snap/(suite+'_measurements.npz')]=json.loads((snap/(suite+'_receipt.json')).read_bytes())['sha256']
    assert len(files)==253
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        reserve=max(0,1_300_000_000-disk_use(DEST.parent/'teacher_mean_alignment'))+512_000_000
        upper=sum(f.stat().st_size+16384 for f in files)+4_000_000
        assert before+reserve+upper<CAP,(before,reserve,upper)
        for source,expected in files.items():
            assert digest(source)==expected
            target=DEST/source.relative_to(HERE)
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp,source.open('rb') as inp:
                    shutil.copyfileobj(inp,tmp);tmp.flush();os.fsync(tmp.fileno())
                os.chmod(tmp.name,0o640);os.link(tmp.name,target);os.unlink(tmp.name)
            assert digest(target)==expected
        after=disk_use(TEAM);assert after+reserve<CAP
        for source,expected in files.items():
            target=DEST/source.relative_to(HERE)
            if not source.is_symlink():
                temp=source.with_name(source.name+'.shared-link')
                temp.symlink_to(target);os.replace(temp,source)
            assert source.samefile(target) and digest(source)==expected
        proof=dict(shared_root=str(DEST),files=len(files),shared_bytes_before=before,shared_bytes_after=after,reserve=reserve,
                   assets={str(k):v for k,v in files.items()})
        (HERE/'shared_receipt.json').write_text(json.dumps(proof,indent=2))
        print(len(files),after)
if __name__=='__main__':main()
