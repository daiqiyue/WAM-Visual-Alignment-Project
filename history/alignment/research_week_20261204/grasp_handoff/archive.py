"""Verify and archive numeric products under the course storage limit."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
from research_week_20261204.joint_action_selection.preserve import CAP,TEAM,disk_use,digest

HERE=Path(__file__).resolve().parent

def publish(base, files, folder, receipt, *, reserved_bytes=None):
    dest=TEAM/'assets/cosmos_visual_alignment'/folder
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        reserve = reserved_bytes
        if reserve is None:
            reserve = max(0,1_300_000_000-disk_use(dest.parent/'teacher_mean_alignment'))+512_000_000
        assert reserve >= 0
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
        (base/receipt).write_text(json.dumps(dict(before=before,after=after,reserved=reserve,root=str(dest),files=files),indent=2))
        print('verified shared archive',len(files),after)


def archive():
    files = dict(json.loads((HERE / 'fit/verified.json').read_bytes())['assets'])
    results = HERE / 'results/verified.json'
    if results.exists():
        trials = json.loads(results.read_text())['assets']
        assert len(trials) == 160
        files.update(trials)
    for f in HERE.glob('direct_*/*/*/metadata.json'):
        m = json.loads(f.read_text())
        if m.get('status') == 'infrastructure_error' and not (f.parent / 'verified.json').exists():
            for item in f.parent.glob('*.npy'):
                files[str(item)] = digest(item)
    receipt = 'shared_receipt.json' if results.exists() else 'fit_archive.json'
    publish(HERE, files, 'grasp_handoff_dec04', receipt)


if __name__=='__main__':archive()
