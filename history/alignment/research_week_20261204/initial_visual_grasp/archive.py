"""Verify and archive numeric products under the course storage limit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
from research_week_20261204.joint_action_selection.preserve import CAP,TEAM,disk_use,digest

HERE=Path(__file__).resolve().parent

def archive():
    base=HERE
    fit,=base.glob('GPU_*/verified.json')
    qualified,=base.glob('CPU_*/verified.json')
    score=json.loads(qualified.read_text())
    files={}
    if score['eligible']:
        files=json.loads((base/'results/verified.json').read_text())['assets']
        assert len(files)==240
    identity=json.loads(fit.read_text())
    files[str(fit.parent/'coefficients.json')]=identity['coefficients']
    files[str(fit.parent/'validation_predictions.json')]=identity['predictions']
    for f in base.glob('direct_*/*/*/metadata.json'):
        m=json.loads(f.read_text())
        if m.get('status')=='infrastructure_error' and not (f.parent/'verified.json').exists():
            for item in f.parent.glob('*.npy'):files[str(item)]=digest(item)
    dest=TEAM/'assets/cosmos_visual_alignment/initial_visual_grasp_dec04'
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        reserve=max(0,1_300_000_000-disk_use(dest.parent/'teacher_mean_alignment'))+512_000_000
        upper=sum(Path(k).stat().st_size+16384 for k in files)+1_000_000
        assert before+reserve+upper<CAP,(before,reserve,upper)
        for k,v in files.items():
            src=Path(k)
            target=dest/src.relative_to(base)
            assert digest(src)==v
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp,src.open('rb') as inp:
                    shutil.copyfileobj(inp,tmp);tmp.flush();os.fsync(tmp.fileno())
                os.chmod(tmp.name,0o640)
                try:os.link(tmp.name,target)
                finally:os.unlink(tmp.name)
            assert digest(target)==v
        after=disk_use(TEAM)
        assert after+reserve<CAP
        for k,h in files.items():
            src=Path(k)
            target=dest/src.relative_to(base)
            if not src.is_symlink():
                link=src.with_name(src.name+'.shared-ref')
                link.symlink_to(target);os.replace(link,src)
            assert src.samefile(target) and digest(src)==h
        (base/'shared_receipt.json').write_text(json.dumps(dict(before=before,after=after,reserved=reserve,root=str(dest),files=files),indent=2))
        print('verified shared archive',len(files),after)


if __name__=='__main__':archive()
