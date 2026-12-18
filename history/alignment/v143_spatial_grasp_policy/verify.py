"""Accept a completed qualification only from paired Slurm and clean data evidence."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    submission = read(BASE / 'submission.json')
    job = submission['GPU_qualification_job']
    accounting = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job,
                                          '-o', 'JobID,State,ExitCode,ElapsedRaw'], text=True).strip().split('|')
    assert accounting[:3] == [job, 'COMPLETED', '0:0'], accounting
    plan_path = BASE / 'plan.json'
    plan = read(plan_path)
    identity = plan.pop('identity_sha256')
    assert identity == hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert all(sha(k) == v for k, v in plan['sources'].items())
    source = BASE / f'GPU_{job}' / 'completed.json'
    raw = read(source)
    assert raw['status'] == 'completed_matched_grasp_map_qualification' and raw['identity_sha256'] == identity
    assert raw['plus_frames'] == raw['rollouts'] == raw['persistent_checkpoints'] == 0
    assert raw['retained_updates'] == 2 * len(plan['train']) == 256
    expected = plan['schedule'][:len(plan['train'])]
    expected_keys = [f"episode{r['window']['episode_index']}:frame{r['window']['frame']}" for r in expected]
    score = {}
    for arm in ('detached', 'aligned'):
        result = raw['results'][arm]
        assert result['checkpoint_roundtrip'] is True
        assert result['train_coverage']['windows'] == sorted(set(expected_keys))
        for update, index, key in zip(result['updates'], plan['train'], expected_keys, strict=True):
            assert (update['step'], update['key']) == (index + 1, key)
            assert all(math.isfinite(update[k]) for k in ('action', 'auxiliary', 'video') if update[k] is not None)
        assert sum(r['auxiliary'] is not None for r in result['updates']) == sum(r['label'] is not None for r in expected) == 32
        norms = result['gradient']
        assert math.isfinite(norms['raw_video_LoRA_norm'])
        assert (norms['raw_video_LoRA_norm'] > 0) == norms['only_current_wrist_has_direct_gradient'] == (arm == 'aligned')
        validation = result['validation']
        assert len(validation['actions']) == 142 and len(validation['labels']) == 124
        for group in ('actions', 'labels'):
            assert [r['key'] for r in validation[group]] == [r['key'] for r in raw['initial'][group]]
        score[arm] = {
            metric: mean(row[metric if metric != 'target_error' else 'error_tokens'] for row in validation[group])
            for metric, group in (('mae', 'actions'), ('first_four', 'actions'), ('kl', 'labels'), ('target_error', 'labels'))
        }
        assert all(math.isfinite(value) and value == validation[metric] for metric, value in score[arm].items())
    target_learning = all(v['kl'] < raw['initial']['kl'] for v in score.values())
    clean_stability = all(score['aligned'][m] <= 1.05 * min(raw['initial'][m], score['detached'][m])
                          for m in ('mae', 'first_four'))
    response = dict(job=job, GPU_seconds=int(accounting[3]), qualification_verified=True,
                    stage='offline clean correctness and learning screen', initial={k: raw['initial'][k] for k in score['aligned']},
                    metrics=score, target_learning=target_learning, clean_stability=clean_stability,
                    eligible_for_capacity_admission=target_learning and clean_stability,
                    new_rollouts=0, source_sha256={str(p): sha(p) for p in (source, plan_path, Path(__file__))})
    with (BASE / 'verified_qualification.json').open('x') as stream:
        json.dump(response, stream, indent=2)
        stream.write('\n')
    print(json.dumps(response, indent=2), flush=True)


if __name__ == '__main__':
    main()
