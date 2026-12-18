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
    result,=base.glob('CPU_*/verified.json')
    files=json.loads(result.read_text())['assets']
    assert len(files)==10
    deadline=HERE.parent/'acquisition_release/deadlines.json'
    files[str(deadline)]=digest(deadline)
    charts=HERE.parent/'overdue_acquisition/results'
    for name in ('paired_ood.pdf','paired_ood.png'):
        chart=charts/name
        files[str(chart)]=digest(chart)
    dest=TEAM/'assets/cosmos_visual_alignment/initial_object_approach_dec04'
    def destination(src):
        if src.is_relative_to(base):return dest/src.relative_to(base)
        if src==deadline:return dest.parent/'acquisition_release_dec04'/src.name
        assert src.parent==charts
        return dest.parent/'overdue_acquisition_dec04/results'/src.name
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        reserve=max(0,1_300_000_000-disk_use(dest.parent/'teacher_mean_alignment'))+512_000_000
        upper=sum(Path(k).stat().st_size+16384 for k in files)+1_000_000
        assert before+reserve+upper<CAP,(before,reserve,upper)
        for k,v in files.items():
            src=Path(k).absolute()
            target=destination(src)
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
            src=Path(k).absolute()
            target=destination(src)
            if not src.is_symlink():
                link=src.with_name(src.name+'.shared-ref')
                link.symlink_to(target);os.replace(link,src)
            assert src.samefile(target) and digest(src)==h
        (base/'shared_receipt.json').write_text(json.dumps(dict(before=before,after=after,reserved=reserve,root=str(dest),files=files),indent=2))
        print('verified shared archive',len(files),after)


if __name__=='__main__':archive()
