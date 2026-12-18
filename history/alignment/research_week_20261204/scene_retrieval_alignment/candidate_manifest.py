"""Seal the reproducible high-OOD candidate without opening confirmatory cases."""

from pathlib import Path

import numpy as np

from .full_panel import ALIGN, BASE, HERE, LOCK, W, checked_lock, read, sha, write


def main():
    lock = checked_lock()
    source = W/'scene_visual/bank_7557976'
    samples = ALIGN/'v320_contact_lead_visual_probe/plan.json'
    task_spec = read(samples)['tasks']
    raw_split = ALIGN.parent/'dataset_split_v3.json'
    training, validation = set(), set()
    libraries = {}
    for task in range(10):
        folder = source/f'task_{task}'
        manifest = folder/'verified.json'
        data = read(manifest)
        active, hold = set(data['train_ids']), set(data['val_ids'])
        assert active.isdisjoint(hold)
        recorded = {r['episode']:r['split'] for r in task_spec[str(task)]['samples']}
        assert active=={i for i,v in recorded.items() if v=='train'}
        assert hold=={i for i,v in recorded.items() if v=='validation'}
        assert not (active | hold) & (training | validation)
        training.update(active)
        validation.update(hold)
        path = folder/'library.npz'
        assert sha(path)==data['bank']
        with np.load(path,allow_pickle=False) as arrays:
            assert set(arrays.files)=={f'e{e}_{field}' for e in active for field in ('pose','cmd','points')}
        libraries[str(task)] = dict(path=str(path),sha256=data['bank'],data_split_sha256=sha(manifest),
                                     train=len(active), validation=len(hold))
    assert len(training)==308 and len(validation)==70
    fit_path = Path(lock['models']).with_name('verified.json')
    fit = read(fit_path)
    assert fit['train']==len(training) and fit['val']==len(validation)
    prior = W/'motion_direct/lock.json'
    scored = HERE/'full_panel_results/verified.json'
    docs = read(scored)
    assert docs['plus_training_inputs']==0 and len(docs['rows'])==140
    tables = docs['tables']['all']
    clean_loss = 100*(tables['Clean']['native']-tables['Clean']['retrieval'])/tables['Clean']['n']
    sources = [LOCK, samples, raw_split, fit_path, prior, scored, BASE/'plan.json', Path(__file__)]
    receipt = dict(
        identity='Frozen DINOv2 geometric scene retrieval, selected donor, eight-action wrist feedback, v184 continuation',
        calibration_model=str(lock['models']), actuator_checkpoint_sha256=read(prior)['checkpoint_sha256'],
        libraries=libraries, train_episodes=len(training), independent_clean_demonstration_episodes=len(validation),
        plus_training_inputs=0, deployment_cases='Exposed visual development only',
        checked_development={k:{m:tables[k][m] for m in ('n','native','retrieval')} for k in ('Clean','OOD')},
        clean_loss_points=clean_loss, clean_retention_limit_points=5,
        retained_clean_screen=clean_loss<=5, reserved_confirmatory_cases='sealed',
        sources={str(p):sha(p) for p in sources})
    out = HERE/'visual_candidate_manifest.json'
    assert not out.exists()
    write(out,receipt)
    print('Verified libraries and checkpoint',len(training),len(validation),sha(out),flush=True)


if __name__=='__main__':
    main()
