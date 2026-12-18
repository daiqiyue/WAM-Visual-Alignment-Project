"""Paired episode-level validation changes, conditional on the single training seed."""
from .common import *
import numpy as np
from .report import csv_write

def main():
 rows=[];tasks=[];rng=np.random.default_rng(20261027)
 for folder in sorted((BASE/'outputs/pilot').glob('*/seed0')):
  initial_path=folder/'validation_00000.json'
  if not initial_path.exists():continue
  initial=json.loads(initial_path.read_text());original={r['sample']:r['action_loss'] for r in initial['samples']}
  for path in sorted(folder.glob('validation_*.json')):
   step=int(path.stem.split('_')[-1]);d=json.loads(path.read_text());assert len(d['samples'])==142
   differences={}
   for r in d['samples']:differences.setdefault(r['sample'].split(':')[0],[]).append(r['action_loss']-original[r['sample']])
   episode_diffs=np.array([np.mean(differences[e]) for e in sorted(differences)]);bootstrap=episode_diffs[rng.integers(0,len(episode_diffs),(10000,len(episode_diffs)))].mean(1)
   rows.append({'mode':folder.parent.name,'seed':0,'step':step,'validation_action_loss':d['mean_action_loss'],'relative_change_from_C0_percent':(d['mean_action_loss']/initial['mean_action_loss']-1)*100,'paired_episode_loss_change':float(episode_diffs.mean()),'conditional_low95':float(np.quantile(bootstrap,.025)),'conditional_high95':float(np.quantile(bootstrap,.975)),'episodes':len(episode_diffs),'scope':'paired old heldout episodes, one training seed; not OOD success and not training-seed confidence'})
   for task in range(10):
    selected=[r for r in d['samples'] if r['task_index']==task];tasks.append({'mode':folder.parent.name,'seed':0,'step':step,'task_index_dataset':task,'windows':len(selected),'mean_action_loss':sum(r['action_loss'] for r in selected)/len(selected)})
 csv_write(ROOT/'validation_changes_v3.csv',rows);csv_write(ROOT/'validation_per_task_v3.csv',tasks)
 print('Updated paired validation episode changes and task means')
if __name__=='__main__':main()
