"""Start the clean wrist donor only when the original policy misses its clean deadline."""
import sys
from pathlib import Path

from research_week_20261204.acquisition_release import direct
from research_week_20261204.acquisition_release.detector import features,probability

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'acquisition_release'

class DeadlineGate:
    def __init__(self,inner,detector,delays,instructions):
        self.inner=inner
        self.detector=detector
        self.delays=delays
        self.instructions=instructions
        self.task=None
        self.history=[]
        self.previously_acquired=False
        self.trigger=None

    def advance(self,pose):
        step=8*len(self.history)
        self.history.append(pose.copy())
        self.inner.advance(pose)
        onset=self.inner.trigger
        score=probability(self.detector,features(self.history))
        if onset is not None and score>=self.detector['settings']['observed']:
            self.previously_acquired=True
        if onset is not None and self.trigger is None and not self.previously_acquired and step>=onset+self.delays[str(self.task)]:
            self.trigger=step
        return score,self.trigger is not None and not self.previously_acquired

class Policy(direct.SwitchPolicy):
    def reset(self):
        result=super().reset()
        self.gate=DeadlineGate(self.gate,self.detector,direct.read(BASE/'deadlines.json')['delays'],
                    direct.read(direct.W/'motion_direct/clean_motion_weights.json')['instruction_map'])
        return result

    def action(self,current,seed):
        self.gate.task=self.gate.instructions[current.instruction]
        assert self.arm=='observed'
        value=super().action(current,seed)
        e=self.events[-1]
        e.update(original_onset=self.gate.inner.trigger,acquired=self.gate.previously_acquired)
        expected=self.gate.trigger is not None and not self.gate.previously_acquired
        assert (e['mode']=='donor')==expected
        return value

if __name__=='__main__':
    from .runner import main
    main(int(sys.argv[1]))
