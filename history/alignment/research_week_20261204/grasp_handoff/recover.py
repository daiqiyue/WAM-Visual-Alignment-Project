import json,sys
from . import direct
class Observed(direct.Handoff):
    def action(self,current,seed):
        if self.calls==0:
            actual=dict(zip(('image_sha256','wrist_sha256','proprio_sha256'),map(direct.array_hash,(current.image,current.wrist_image,current.proprio))),
                        instruction=current.instruction)
            (self.dest/'start_comparison.json').write_text(json.dumps(dict(actual=actual,
                matches={k:v==self.start[k] for k,v in actual.items()})))
        return super().action(current,seed)
if __name__=='__main__':
    direct.Handoff=Observed
    direct.main(int(sys.argv[1]))
