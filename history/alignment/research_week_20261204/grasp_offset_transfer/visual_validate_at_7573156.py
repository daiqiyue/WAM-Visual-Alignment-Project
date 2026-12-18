"""Test the frozen offset readout on the verified clean on-policy states."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import statistics
import sys

import h5py
import numpy as np

from .visual_fit import HERE, RangeFile, Vision, labels, load_calibration, read, score_parameters, setup, sha
from .visual_fit import sha_frame


def evaluate(train, snapshots):
    alloc = setup()
    out = HERE / f"vision_validation_{alloc['JobId']}"
    out.mkdir()
    from bind_egl_cuda import bind_egl_to_current_cuda

    bind_egl_to_current_cuda(out)
    fit_proof = read(train / 'trained.json')
    fit_file = train / 'models.json'
    assert fit_proof['protocol'] == sha(HERE / 'visual_protocol.md')
    assert sha(fit_file) == fit_proof['sources'][str(fit_file)]
    models = read(fit_file)
    train_ids = {e for m in models['groups'].values() for e in m['episodes']}
    cal = load_calibration()
    model = Vision()

    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv

    source = read(HERE / 'CPU_7572758/verified.json')
    assert source['visual_fit_gate']
    specs = labels.checked()['tasks']
    files = {}
    predictions = {}
    for task in range(10):
        folder = snapshots / f'task_{task}'
        saved = read(folder / 'captures.json')
        for p in (folder / 'captures.json', folder / 'states.npz', folder / 'audit.jsonl'):
            files[str(p)] = sha(p)
        # Score coverage only after fitting; empty tasks remain in the receipts.
        if not saved:
            continue
        spec = specs[str(task)]
        records = {r['episode']: r for r in spec['records']}
        with (RangeFile(spec['url'], byte_limit=384 * 1024**2) as stream,
              h5py.File(stream, 'r') as db,
              np.load(folder / 'states.npz', allow_pickle=False) as arrays):
            env = OffScreenRenderEnv(bddl_file_name=spec['bddl'], camera_widths=128, camera_heights=128)
            try:
                env.seed(7)
                env.reset()
                previous = None
                for key, record in sorted(saved.items(), key=lambda item: item[1]['episode']):
                    episode = record['episode']
                    event = record['event']
                    assert episode not in train_ids and records[episode]['split'] == 'validation'
                    if episode != previous:
                        demo = db['data'][records[episode]['raw_demo']]
                        xml = demo.attrs['model_file']
                        if isinstance(xml, bytes):
                            xml = xml.decode()
                        env.reset_from_xml_string(labels.probe.relocated(
                            xml, (labels.probe.mine.VENDOR / 'libero/libero').resolve()))
                    previous = episode
                    state = arrays[key + '_state']
                    pose = arrays[key + '_pose']
                    obs = env.set_init_state(state)
                    # MuJoCo normalizes restored quaternion coordinates in forward().
                    restored = env.get_sim_state()
                    np.testing.assert_allclose(restored, state, atol=1e-12, rtol=0)
                    state_delta = float(np.max(np.abs(restored - state)))
                    rgb = [np.ascontiguousarray(obs[x][::-1, ::-1]) for x in
                           ('agentview_image', 'robot0_eye_in_hand_image')]
                    group = f"{task}/{event['subject']}"
                    values, visible = score_parameters(models, group, model.grid(rgb), pose, cal[task], event['local'])
                    predictions[key] = dict(task=task, episode=episode, group=group, values=values,
                                            view_candidates=visible, input=sha_frame(np.stack(rgb), pose),
                                            state_max_abs_error=state_delta)
            finally:
                env.close()
    assert len(predictions) == source['arms']['base']['captured_events']
    assert len({v['episode'] for v in predictions.values()}) == source['arms']['base']['captured_episodes']
    pred_file = out / 'predictions.json'
    pred_file.write_text(json.dumps(predictions))
    score(out, snapshots, source, fit_proof, files, alloc)


def score(out, snapshots, oracle, fit, files, alloc):
    path = out / 'predictions.json'
    predictions = read(path)
    metrics = defaultdict(lambda: defaultdict(list))
    rows = []
    for task in range(10):
        folder = snapshots / f'task_{task}'
        recovered = folder / 'audit.jsonl'
        original = HERE / f'CPU_7572758/task_{task}/audit.jsonl'
        baseline = [r for line in original.read_text().splitlines() if (r := json.loads(line))['arm'] == 'base']
        assert [json.loads(line) for line in recovered.read_text().splitlines()] == baseline
        source = {(r['episode'], int(k)): v for r in baseline for k, v in r['captured'].items()}
        for key, record in read(folder / 'captures.json').items():
            measured = record['measurement']
            case = (record['episode'], record['event']['end'])
            assert measured == source[case]
            p = predictions[key]
            assert case[0] == p['episode'] and p['task'] == task
            target = np.asarray(measured['local'])
            for model, v in p['values'].items():
                err = (np.asarray(v) - target) * 100
                error = float(np.linalg.norm(err))
                metrics[model][case[0]].append(error)
                rows.append(dict(key=key, episode=case[0], task=task, release=case[1], group=p['group'],
                                 arm=model, error_3d_cm=error, error_x_cm=err[0], error_y_cm=err[1],
                                 error_z_cm=err[2], external_candidates=p['view_candidates']['external'],
                                 wrist_candidates=p['view_candidates']['wrist']))
    scores = {a: {e: statistics.mean(v) for e, v in items.items()} for a, items in metrics.items()}
    episodes = sorted(scores['dino'])
    assert all(sorted(v) == episodes for v in scores.values())
    means = {a: statistics.mean(v.values()) for a, v in scores.items()}
    nonvisual = min(('donor', 'prior', 'proprio'), key=means.get)
    wins = [e for e in episodes if scores['dino'][e] < scores[nonvisual][e]]
    losses = [e for e in episodes if scores['dino'][e] > scores[nonvisual][e]]
    gate = means['dino'] < min(v for a, v in means.items() if a != 'dino') and len(wins) > len(losses)
    table = out / 'cases.csv'
    with table.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(job=alloc['JobId'], train_examples=fit['examples'], train_episodes=fit['episodes'],
                  eligible_validation_episodes=oracle['episodes'], validation_episodes=len(episodes),
                  validation_events=len(predictions),
                  max_restored_state_error=max(p['state_max_abs_error'] for p in predictions.values()),
                  episode_equal_3d_error_cm=means,
                  best_nonvisual=nonvisual, wins=wins, losses=losses, clean_policy_fit_gate=gate,
                  per_episode_3d_error_cm=scores, snapshots=files, predictions=sha(path), cases=sha(table))
    (out / 'verified.json').write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k not in ('snapshots', 'per_episode_3d_error_cm')}, flush=True)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
