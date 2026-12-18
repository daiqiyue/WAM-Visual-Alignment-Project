"""Recompute independent clean results and the native-control equivalence prefix."""

from pathlib import Path
from statistics import mean
import time

from v33.common import ROOT, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation.evaluation import LIVE

from .qualify import ARMS, BASE, START, STEPS, checked, read


def previous_control(rows):
    root = ROOT / 'alignment/v107_action_key_main'
    found = read(root / 'none_completed.json')
    assert sha(found['result']) == found['sha256']
    native = read(found['result'])
    assert native['arm'] == 'none' and observe(str(native['GPU_job'])) == ('COMPLETED', '0:0')
    path = Path(found['result']).with_name('updates.jsonl')
    import json

    with path.open() as stream:
        logs = [r for line in stream if START < (r := json.loads(line))['step'] <= START + STEPS]
    assert len(rows) == len(logs) == STEPS
    checks = []
    for actual, expected in zip(rows, logs, strict=True):
        assert expected['sample'] == actual['sample'] and expected['step'] == actual['index'] + 1
        checks.append(dict(action_bitwise=actual['action_FM'] == expected['action_loss'],
                           video_bitwise=actual['video_FM'] == expected['video_loss']))
    return dict(checked_updates=len(checks), exact_action=sum(r['action_bitwise'] for r in checks),
                exact_video=sum(r['video_bitwise'] for r in checks), training_trace_sha256=sha(path),
                boundary='same 64 loss entries and common 5k proof, full control equivalence requires exact runtime and state')


def verify(job):
    p = checked()
    path = BASE / f'GPU_{job}/completed.json'
    r = read(path)
    assert r['status'] == 'completed_matched_wrist_correspondence' and r['plan_sha256'] == p['identity_sha256']
    assert r['Plus_data_or_rollouts'] == 0 and not r['online_head_or_teacher']
    base, aligned = (r['arms'][a] for a in ARMS)
    for arm in (base, aligned):
        assert arm['exact_restore'] and [x['index'] for x in arm['updates']] == p['train_indices']
        assert [x['index'] for x in arm['validation']['rows']] == [x['index'] for x in p['validation']]
        assert arm['validation']['positive_ranked_first'] == sum(x['margin'] > 0 for x in arm['validation']['rows'])
        for x in arm['validation']['metrics']:
            assert arm['validation']['metrics'][x] == mean(y[x] for y in arm['validation']['rows'])
    proof = [x['gradients'] for x in aligned['updates'] if x['gradients']]
    assert proof and all(x['partner_detached'] and x['external_direct_gradient'] == 0. and
                         min(x['current_wrist'], x['future_wrist'], x['native_video_lora']) > 0. for x in proof)
    pairs = [y['margin'] - x['margin'] for x, y in zip(base['validation']['rows'], aligned['validation']['rows'], strict=True)]
    return dict(utc=now(), job=job, source_sha256=sha(path), matched_control=base['validation'], aligned=aligned['validation'],
                initial=r['initial'], window_count=len(pairs), improved_margin_windows=sum(d > 0 for d in pairs),
                confirmed_wrist_gradient=proof, history=previous_control(base['updates']))


def main():
    job = read(BASE / 'submission.json')['stdout'].split(';')[0]
    while True:
        state, code = observe(job)
        if state not in LIVE:
            break
        time.sleep(25)
    if (state, code) == ('COMPLETED', '0:0'):
        result = verify(job)
        write(BASE / 'qualification_verified.json', result)
        print(result['matched_control']['metrics'], result['aligned']['metrics'], flush=True)
    else:
        write(BASE / f'qualification_terminal_{job}.json', dict(utc=now(), state=state, exit_code=code, job=job))


if __name__ == '__main__':
    main()
