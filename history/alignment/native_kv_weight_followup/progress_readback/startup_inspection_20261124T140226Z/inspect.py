import json,os
from pathlib import Path
assert os.environ['SLURM_JOB_ID']=='7284625'
rows=[]
for d in Path('/proc').iterdir():
 if not d.name.isdecimal():continue
 try:
  if d.stat().st_uid!=os.getuid():continue
  cg=(d/'cgroup').read_text()
  if 'job_7284625' not in cg:continue
  status=dict(line.split(':',1) for line in (d/'status').read_text().splitlines() if ':' in line)
  fds=[]
  for fd in (d/'fd').iterdir():
   try:
    target=os.readlink(fd)
    if '/path/to/shared/' in target or '/path/to/Conv_AI/' in target:fds.append(target)
   except OSError:pass
  rows.append(dict(pid=int(d.name),name=status.get('Name','').strip(),state=status.get('State','').strip(),parent=status.get('PPid','').strip(),wchan=(d/'wchan').read_text(),io=(d/'io').read_text(),project_open_files=fds[:8]))
 except (OSError,PermissionError,ProcessLookupError):continue
print(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],GPU_calls=0,processes=sorted(rows,key=lambda x:x['pid'])),indent=2))
