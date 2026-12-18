from pathlib import Path
from v21.common import ROOT,read,sha,digest,checked
HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def full_directory():
    training=read(BASE/'evidence/training_plan.json')
    from v32.training_common import MODE
    return BASE/'outputs'/training['labels']['full']/MODE/'seed0'
