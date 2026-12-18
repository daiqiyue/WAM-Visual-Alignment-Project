"""Reuse the audited v14 renderer body, in new output/plan namespaces only."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from v14 import render_cache as original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PLAN = HERE / 'render_plan.json'


def read(path):
    return json.loads(Path(path).read_text())


def load_plan(episode=None):
    plan = read(PLAN)
    assert original.digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    inputs = {str(Path(e[k])) for e in plan['episodes'] for k in ['raw_arrays_path', 'raw_XML_path']}
    selected = {str(Path(e[k])) for e in plan['episodes'] if e['episode_index'] == episode
                for k in ['raw_arrays_path', 'raw_XML_path']}
    for name, expected in plan['sources'].items():
        if episode is not None and name in inputs and name not in selected:
            continue
        assert original.sha(ROOT / name) == expected, name
    assert len(plan['episodes']) == 61 and all(e['split'] == 'validation' for e in plan['episodes'])
    proof = read(HERE / 'render_CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    return plan


def invoke(shard, episode):
    load_plan(episode)
    original.BASE, original.PLAN = HERE, PLAN
    # The renderer, camera orientation, seed, physics and proprio code are unchanged.
    original.render_episode(shard, episode)


def parent(phase, shard):
    plan = load_plan()
    original.BASE, original.PLAN = HERE, PLAN
    original.gate()  # Original allocation guard, before CUDA/GL imports.
    if phase == 'smoke':
        selected = [next(e for e in plan['episodes'] if e['episode_index'] == plan['smoke_episode'])]
        target = HERE / 'paired_data/smoke_render.json'
    else:
        admission = read(HERE / 'smoke_render_admission.json')
        assert admission['passed'] and admission['plan_sha256'] == plan['identity_sha256']
        assert shard in range(4)
        selected = [e for e in plan['episodes'] if e['shard'] == shard]
        target = HERE / f'paired_data/render_shard{shard}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    status = dict(status='running', phase=phase, shard=shard, job_id=os.environ['SLURM_JOB_ID'],
                  plan_sha256=plan['identity_sha256'], planned_episodes=len(selected),
                  completed_episodes=[], new_training_updates=0, new_policy_rollouts=0)
    with target.open('x') as stream:
        stream.write(json.dumps(status, indent=2) + '\n')
    try:
        for episode in selected:
            index = episode['episode_index']
            metadata = Path(plan['asset_root']) / f'episode_{index:06d}/metadata.json'
            reused = metadata.exists()
            if reused:
                assert phase == 'full' and index == plan['smoke_episode']
            else:
                subprocess.run([sys.executable, '-u', '-m',
                    'v20.retry1.diagnostics.validation71.cache', '--phase', phase,
                    '--shard', str(episode['shard']), '--episode', str(index)], check=True)
            result = read(metadata)
            assert result['status'] == 'completed_episode_image_cache'
            assert result['plan_sha256'] == plan['identity_sha256']
            assert original.sha(result['RGB_array_path']) == result['RGB_array_sha256']
            status['completed_episodes'].append(dict(episode_index=index, metadata=str(metadata),
                metadata_sha256=original.sha(metadata), reused_smoke=reused, origin_GPU_job=result['job_id']))
            target.write_text(json.dumps(status, indent=2) + '\n')
        status['status'] = 'completed_render_smoke' if phase == 'smoke' else 'completed_render_shard'
    except Exception:
        import traceback
        status.update(status='failed_render_not_policy_failure', traceback=traceback.format_exc())
        raise
    finally:
        status['finished_UTC'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        target.write_text(json.dumps(status, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--episode', type=int)
    args = parser.parse_args()
    invoke(args.shard, args.episode) if args.episode is not None else parent(args.phase, args.shard)


if __name__ == '__main__':
    main()
