"""Fit one donor-relative calibration coefficient on held-out clean train folds."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from .visual_fit import collect, fit_examples, load_calibration, score_parameters, setup, HERE
from research_week_20261204.scene_visual.validate import load
from research_week_20261204.scene_registered_demo.run import choose
from research_week_20261204.grasp_handoff.model import read, sha


def calibrate(bank):
    alloc = setup()
    out = HERE / f"calibration_{alloc['JobId']}"
    out.mkdir()
    examples, rgb, train = collect(bank)
    fitted = HERE / 'vision_train_7572978'
    original = read(fitted / 'trained.json')
    assert rgb == read(fitted / 'rgb_manifest.json')
    assert len(train) == original['episodes']
    cal = load_calibration()
    donors = {}
    for t in range(10):
        _, library = load(t)
        donors.update({b['e']: b for b in library})

    rows = []
    unsupported = []
    for fold in range(4):
        inside = {g: [v for v in ex if v[0] % 4 != fold] for g, ex in examples.items()}
        inside = {g: v for g, v in inside.items() if v}
        models = fit_examples(inside, cal)
        for group, ex in examples.items():
            task = int(group.split('/', 1)[0])
            pool = {v[0]: v for v in inside.get(group, [])}
            for e, pose, grid, truth in ex:
                if e % 4 != fold:
                    continue
                if not pool:
                    unsupported.append((e, group))
                    continue
                current = donors[e]
                donor = choose([donors[k] for k in sorted(pool)], current['pose'][0], current['points'])
                assert donor['e'] != e and donor['e'] % 4 != fold
                prior = pool[donor['e']][3]
                predicted, _ = score_parameters(models, group, grid, pose, cal[task], prior)
                delta = np.asarray(predicted['dino']) - prior
                target = np.asarray(truth) - prior
                rows.append(dict(episode=e, group=group, fold=fold, donor=donor['e'], prior=prior,
                                 truth=truth, predicted=predicted, product=float(delta @ target),
                                 norm2=float(delta @ delta)))
        print('finished held-out train fold', fold, len(rows), flush=True)
    assert len(rows) + len(unsupported) == original['examples']
    by_episode = defaultdict(list)
    for r in rows:
        by_episode[r['episode']].append(r)
    def total(field):
        return sum(float(np.mean([r[field] for r in group])) for group in by_episode.values())
    denom = total('norm2')
    assert denom > 0
    scale = float(np.clip(total('product') / denom, 0, 1))
    train_file = out / 'training_fold_predictions.json'
    train_file.write_text(json.dumps(rows))
    receipt = dict(job=alloc['JobId'], scalar=scale, eligible_train_events=len(rows),
                   fit_episodes=len(by_episode), unsupported=unsupported,
                   training_predictions=sha(train_file), original_model=original['sources'][str(fitted/'models.json')],
                   protocol=sha(HERE / 'calibration_protocol.md'))
    (out / 'calibration.json').write_text(json.dumps(receipt, indent=2))
    check(out, scale)


def check(out, scale):
    val = HERE / 'vision_validation_7573156'
    pred_path = val / 'predictions.json'
    proof = read(val / 'verified.json')
    assert sha(pred_path) == proof['predictions']
    predictions = read(pred_path)
    metrics = defaultdict(lambda: defaultdict(list))
    for f in (HERE / 'snapshots_7572969').glob('task_*/captures.json'):
        assert sha(f) == proof['snapshots'][str(f)]
        for key, v in read(f).items():
            p = predictions[key]
            y = np.asarray(v['measurement']['local'])
            values = {k: np.asarray(p['values'][k]) for k in ('donor', 'dino', 'shuffled')}
            for model in ('dino', 'shuffled'):
                values[model + '_correction'] = values['donor'] + scale * (values[model] - values['donor'])
            for a, pred in values.items():
                metrics[a][p['episode']].append(float(100 * np.linalg.norm(y-pred)))
    per_episode = {a: {e: float(np.mean(x)) for e, x in values.items()} for a, values in metrics.items()}
    d = per_episode['dino_correction']
    base = per_episode['donor']
    vals = {a: float(np.mean(list(v.values()))) for a, v in per_episode.items()}
    result = dict(clean_development_episodes=len(d), events=len(predictions), mean_cm=vals,
                  wins_vs_donor=[e for e in d if d[e]<base[e]], losses_vs_donor=[e for e in d if d[e]>base[e]],
                  by_episode=per_episode, parent_predictions=sha(pred_path))
    (out / 'development_check.json').write_text(json.dumps(result, indent=2))
    print('clean development check', vals, 'scale fitted before loading development cases', scale, flush=True)


if __name__ == '__main__':
    calibrate(Path(sys.argv[1]))
