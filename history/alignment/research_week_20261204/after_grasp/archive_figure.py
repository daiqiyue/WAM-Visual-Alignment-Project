import fcntl,json,os,tempfile
from pathlib import Path
from research_week_20261204.joint_action_selection.preserve import TEAM,CAP,disk_use,digest

HERE=Path(__file__).resolve().parent
def main():
    dst=TEAM/'assets/cosmos_visual_alignment/full_scene_visual_dec04/figures'
    with (HERE.parents[1]/'v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM);reserve=max(0,1_300_000_000-disk_use(dst.parents[1]/'teacher_mean_alignment'))+512_000_000
        assets=[HERE/('control_results.'+ext) for ext in ('png','pdf')]
        assert before+sum(f.stat().st_size+16384 for f in assets)+reserve+65536<CAP
        dst.mkdir(parents=True,exist_ok=True)
        for f in assets:
            out=dst/f.name;payload=f.read_bytes()
            if not out.exists():
                with tempfile.NamedTemporaryFile(dir=dst,delete=False) as tmp:
                    tmp.write(payload);tmp.flush();os.fsync(tmp.fileno())
                os.chmod(tmp.name,0o640)
                try:os.link(tmp.name,out)
                finally:os.unlink(tmp.name)
            assert out.read_bytes()==payload
        after=disk_use(TEAM);assert after+reserve<CAP
        for f in assets:
            out=dst/f.name
            if not f.is_symlink():
                link=f.with_suffix(f.suffix+'.shared-ref');link.symlink_to(out);os.replace(link,f)
            assert f.samefile(out)
        (HERE/'figure_archive.json').write_text(json.dumps(dict(after=after,reserved=reserve,files={str(dst/f.name):digest(f) for f in assets}),indent=2))
if __name__=='__main__':main()
