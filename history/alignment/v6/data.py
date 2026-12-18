"""Reuse the episode split and preprocessing; cover episodes before repeating."""
from v3.data import ExpandedWindows
from v3.common import digest

class Windows(ExpandedWindows):
    def spec(self,index):
        if self.split != 'train':
            return super().spec(index)
        task=index%10;visit=index//10;group=self.groups[task]
        ep=group[visit%len(group)]
        # Cover all episodes before revisiting, while mixing early/middle/late
        # immediately; each episode rotates stage on its next cycle.
        stage=((visit%len(group))+(visit//len(group)))%3
        lo=int(ep['length']*stage/3)
        hi=max(lo+1,int(ep['length']*(stage+1)/3))
        frame=lo+int(digest(['v6_window',index,ep['episode_index']])[:16],16)%(hi-lo)
        return dict(episode_index=ep['episode_index'],frame=frame,task_index=task,split='train')
