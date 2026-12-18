"""Accept a physical-only witness in the frozen two-render confirmation harness."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import confirm_execution as experiment


HERE = Path(__file__).resolve().parent
AMENDMENT = HERE/'confirmation_headless_amendment.json'
CAMERAS = ('image_sha256','wrist_sha256')
PHYSICS = ('post_warmup_simulator_state_sha256','robot','noise_code','goal_before_policy')
PRE_ACTION = experiment.pre_action


def pre_action(pipe, case, witness):
    assert all(key in witness for key in PHYSICS)
    existing = [key in witness for key in CAMERAS]
    assert all(existing) or not any(existing)
    # The legacy renderer reads both camera fields to log differences from an
    # archived image. The physical witness has no archived image to compare.
    completed = dict(witness)
    if not any(existing):
        completed.update({key:None for key in CAMERAS})
    return PRE_ACTION(pipe,case,completed)


def freeze():
    assert not AMENDMENT.exists()
    lock = experiment.checked(experiment.LOCK)
    rendered = [cell['witness'] for cell in lock['records'].values() if CAMERAS[0] in cell['witness']]
    assert len(rendered)==16 and len(lock['records'])==160
    pending_verification = []
    for path in experiment.RUNS.glob('GPU_*/*/**/metadata.json'):
        if not path.with_name('verified.json').exists():
            pending_verification.append(str(path))
    assert not pending_verification,pending_verification
    paths = (Path(__file__),HERE/'CONFIRM_HEADLESS.sbatch',HERE/'CONFIRM_HEADLESS_DISPATCH.sbatch',
             experiment.LOCK,Path(experiment.__file__),Path(experiment.renderer.__file__),
             HERE/'confirmation_original_jobs.tsv')
    experiment.write(AMENDMENT,dict(sources={str(p):experiment.sha(p) for p in paths},
        locked_cases=160,physical_only_witnesses=144,rendered_witnesses=16,
        repair='Supply missing optional archive fields only. Both live RGB hashes and physical signatures must still agree.',
        changes_to_policies_scores_cases_or_thresholds=0))


def run(slot):
    note = experiment.read(AMENDMENT)
    assert all(experiment.sha(Path(p))==digest for p,digest in note['sources'].items())
    with patch.object(experiment,'pre_action',pre_action):
        experiment.run(slot)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('scope',choices=('freeze','run'))
    parser.add_argument('slot',nargs='?',type=int,choices=range(experiment.SHARDS))
    args = parser.parse_args()
    freeze() if args.scope=='freeze' else run(args.slot)
