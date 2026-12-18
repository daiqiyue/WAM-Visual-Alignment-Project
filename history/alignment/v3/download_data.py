from .common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import prepare_assets
from threading import Lock
lock=Lock()
def record(argv):
 with lock,(BASE/'evidence/download_commands.jsonl').open('a') as out:out.write(json.dumps({'UTC':utc(),'argv':argv})+'\n')
prepare_assets.record=record
plan=json.loads((BASE/'data_assets_plan.json').read_text());results=[]
with ThreadPoolExecutor(max_workers=6) as pool:
 jobs=[pool.submit(prepare_assets.download_one,a) for a in plan['files']]
 for job in as_completed(jobs):
  results.append(job.result())
  if len(results)%30==0:write(BASE/'evidence/data_download.json',{'files':results,'verified':sum(x['status']=='verified' for x in results),'planned':len(jobs)})
write(BASE/'evidence/data_download.json',{'files':results,'verified':sum(x['status']=='verified' for x in results),'planned':len(jobs)})
assert all(x['status']=='verified' for x in results)
print('ALL DATA VERIFIED',len(results),flush=True)
