"""Archive the clean fitted weights and native trajectory tables with hash checks."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use, digest
from .review import HERE, read

def main(stage):
    if stage=='development':
        files={Path(p):v for p,v in read(HERE/'development/completed.json')['assets'].items()}
        assert len(files)==240
        receipt='shared_development_receipt.json'
    else:
        assert stage=='fit'
        files={}
        for proof_path in sorted(HERE.glob('GPU_*/completed.json')):
            proof=read(proof_path)
            for entry in proof['weights']:
                files[proof_path.parent/entry['file']]=entry['sha256']
        assert any(p.name=='checkpoint_616.pt' for p in files)
        receipt='shared_receipt.json'
    # The source CSVs are numerical extraction assets; protocol and human reports remain in scratch.
    dest=TEAM/'assets/cosmos_visual_alignment/final_wrist_alignment_dec04'
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        reserve=max(0,1_300_000_000-disk_use(dest.parent/'teacher_mean_alignment'))+512_000_000
        assert before+reserve+sum(p.stat().st_size+16384 for p in files)+4_000_000<CAP
        for p,h in files.items():
            target=dest/p.relative_to(HERE)
            assert digest(p)==h
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp,p.open('rb') as src:
                    shutil.copyfileobj(src,tmp);tmp.flush();os.fsync(tmp.fileno())
                os.chmod(tmp.name,0o640);os.link(tmp.name,target);os.unlink(tmp.name)
            assert digest(target)==h
        after=disk_use(TEAM);assert after+reserve<CAP
        for p,h in files.items():
            target=dest/p.relative_to(HERE)
            if not p.is_symlink():
                link=p.with_name(p.name+'.shared-link');link.symlink_to(target);os.replace(link,p)
            assert p.samefile(target) and digest(p)==h
        (HERE/receipt).write_text(json.dumps(dict(bytes_before=before,bytes_after=after,reserve=reserve,
            root=str(dest),assets={str(p):h for p,h in files.items()}),indent=2))
        print('verified',len(files),after)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'fit')
