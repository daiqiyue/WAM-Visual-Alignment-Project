from pathlib import Path
import zipfile,hashlib,json,io,os
base=Path.cwd()
assert base.name=='terminal_guidance_20261215'
pending=base/'package_study.py'
assert hashlib.sha256(pending.read_bytes()).hexdigest().startswith('b2c4c55c52c0')
data={}
for p in sorted(base.glob('physics_*.json')):
    assert p.stem[8:]=='pilot' or p.stem[8:].isdigit()
    obj=json.loads(p.read_text())
    assert obj['job']=='7767901' and obj['cases']==4
    for suffix in ['.npz','.csv']:
        q=p.with_suffix(suffix)
        assert not q.is_symlink() and q.stat().st_nlink==1
        data[q.name]=q.read_bytes()
        assert hashlib.sha256(data[q.name]).hexdigest()==obj['files'][str(q)]
assert len(data)==122
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('package_study.py',pending.read_bytes())
    for name,b in data.items():z.writestr(name,b)
dest=base/'replay_store.zip'
assert not dest.exists()
def check(x):
    with zipfile.ZipFile(x) as z:
        assert z.testzip()is None and len(z.namelist())==123
        for name,b in data.items():assert z.read(name)==b==Path(name).read_bytes()
        assert hashlib.sha256(z.read('package_study.py')).hexdigest().startswith('b2c4c55c52c0')
check(buf)
pending.rename(dest)
with dest.open('wb')as f:
    f.write(buf.getvalue());f.flush();os.fsync(f.fileno())
check(dest)
print('verified',len(data),dest,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
for name in data:Path(name).unlink()
print('packed and preserved 61 new replay groups')
