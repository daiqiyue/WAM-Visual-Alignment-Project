"""Split unfinished frozen cases while leaving scoring and policy identical."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write

from . import broad


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'broad_resume_lock.json'


def freeze(slot):
    old = read(broad.LOCK)
    slow, regular, completed = [], [], []
    duration = {}
    sources = {str(p): sha(p) for p in (Path(__file__), HERE / 'BROAD_RESUME.sbatch', broad.LOCK)}
    for cid in old['slots'][slot]:
        found = list(broad.RUNS.glob(f'GPU_*/{cid}/router/verified.json'))
        if found:
            proof, = found
            stored = read(proof)
            assert stored['execution'] == sha(broad.LOCK) and stored['case'] == cid
            assert sha(proof.with_name('actions.npy')) == stored['assets']['actions.npy']
            completed.append(cid)
            sources[str(proof)] = sha(proof)
            continue
        comparator = Path(old['references'][cid]['router'])
        elapsed = comparator.with_name('metadata.json').stat().st_mtime - comparator.with_name('reset.json').stat().st_mtime
        assert elapsed >= 0.
        duration[cid] = elapsed
        (slow if elapsed > 120. else regular).append(cid)
    groups = [[cid] for cid in slow] + ([regular] if regular else [])
    assert groups and len(set(completed) | set(duration)) == len(old['slots'][slot]) and not set(completed) & set(duration)
    write(LOCK, dict(broad=sha(broad.LOCK), original_slot=slot, subsets=groups, already_verified=completed,
                     prior_router_wall_seconds=duration, sources=sources, selection_used_policy_scores=False))
    print('Allocated frozen unfinished cases by known run length', [len(group) for group in groups], flush=True)


def run(group):
    resumed = read(LOCK)
    assert resumed['broad'] == sha(broad.LOCK) and not resumed['selection_used_policy_scores']
    assert all(sha(Path(path)) == value for path, value in resumed['sources'].items())
    slot, chosen = resumed['original_slot'], resumed['subsets'][group]
    original = broad.checked_inputs

    def restricted_inputs():
        plan, policy, cases = original()
        assert set(chosen) <= set(plan['slots'][slot])
        plan['slots'][slot] = chosen
        return plan, policy, cases

    with patch.object(broad, 'checked_inputs', restricted_inputs):
        broad.run(slot)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    parser.add_argument('index', type=int)
    args = parser.parse_args()
    {'freeze': freeze, 'run': run}[args.mode](args.index)
