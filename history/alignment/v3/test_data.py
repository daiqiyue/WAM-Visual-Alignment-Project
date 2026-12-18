from .common import *
from .data import ExpandedWindows
from collections import Counter
import numpy as np

def main():
 train=ExpandedWindows('train');val=ExpandedWindows('validation')
 assert {e['episode_index'] for e in train.episodes}.isdisjoint(e['episode_index'] for e in val.episodes)
 old=json.loads((ROOT/'alignment/data_manifest.json').read_text());assert {e['episode_index'] for e in old['episodes'] if e['split']=='validation'}=={e['episode_index'] for e in val.episodes}
 specs=[train.spec(i) for i in range(5000)];episodes={s['episode_index'] for s in specs};windows={(s['episode_index'],s['frame']) for s in specs}
 assert len(episodes)==308
 tails=[]
 for ep in train.episodes[:2]:
  item=train.at({'episode_index':ep['episode_index'],'frame':ep['length']-1,'split':'train'})
  assert item['action_mask'].sum()==7 and not item['future_valid'].any()
  assert item['action_mask'][0,:7].sum()==7 and item['action_mask'][1:].sum()==0
  assert np.array_equal(item['future_rgb'][0],item['future_rgb'][-1])
  tails.append({'episode':ep['episode_index'],'frame':ep['length']-1,'valid_action_dimensions':7,'future_mask':[False]*4})
 report={'passed':True,'all_old71_validation_episodes_preserved':True,'eligible_training_episodes':308,'planned_5000_updates_unique_episodes':len(episodes),'planned_5000_unique_windows':len(windows),'planned_task_counts':dict(Counter(s['task_index'] for s in specs)),'tail_tests':tails,'not_actual_training_coverage':True}
 write(BASE/'evidence/data_tests.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
