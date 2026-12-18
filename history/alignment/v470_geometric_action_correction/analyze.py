"""Decompose geometry-induced pose changes with the fixed clean action reference."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v464_projected_grasp_attention import probe as exterior
from v469_dynamic_wrist_readout import probe as wrist


ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / 'v445_archived_policy_coverage/completed.json'
ARCHIVE = exterior.replay.slots.parent.OLD_ACTIONS
READOUTS = {'exterior':exterior, 'wrist':wrist}
read = exterior.read


def decompose(native, variant, clean):
    required, delta = clean - native, variant - native
    projection = float(2 * np.mean(required * delta))
    energy = float(np.mean(delta**2))
    in_error = float(np.mean(required**2))
    out_error = float(np.mean((clean - variant)**2))
    gain = projection - energy
    assert np.isclose(in_error - out_error, gain, rtol=1e-7, atol=1e-13)
    denominator = np.sqrt(in_error * energy)
    return dict(baseline_mse=in_error, change_rms=float(np.sqrt(energy)), corrected_mse=out_error, gain=gain,
                projection=projection, change_energy=energy,
                direction_cos=float(np.mean(required * delta) / denominator) if denominator else None)


def summarize(rows, arm):
    vals = [r['arms'][arm] for r in rows]
    gains = np.asarray([v['gain'] for v in vals])
    alignment = [v['direction_cos'] for v in vals if v['direction_cos'] is not None]
    return dict(cases=len(rows), median_direction_cos=float(np.median(alignment)) if alignment else None,
                mean_gain_mse=float(gains.mean()), mean_native_mse=float(np.mean([v['baseline_mse'] for v in vals])),
                median_change_rms=float(np.median([v['change_rms'] for v in vals])),
                improves=sum(v['gain'] > 0 for v in vals), worsens=sum(v['gain'] < 0 for v in vals),
                relative_mse_reduction=float(gains.sum() / sum(v['baseline_mse'] for v in vals)))


def run(kind):
    probe = READOUTS[kind]
    adopted = probe.checked()
    source = probe.ROOT / 'verified.json'
    evidence = read(source)
    assert evidence['plan'] == adopted['identity_sha256']
    assert evidence['optimizer_updates'] == evidence['new_rollouts'] == evidence['plus_fit_inputs'] == 0
    assert all(sha(f) == h for f, h in evidence['sources'].items())
    archive = read(ARCHIVE)['rows']
    reference = read(HISTORY)
    hard = set(reference['synopsis']['Background Textures']['failed_all'])
    cases = {key.rsplit(':', 1)[0] for key in evidence['rows']}
    assert len(hard) == 23 and len(cases) == 40 and hard < cases
    assert hard == {case for case in cases if not any(arm[case] for arm in reference['matrix'].values())}
    assert set(archive) == set(evidence['rows'])

    check = decompose(np.zeros(4), .25 * np.ones(4), np.ones(4))
    assert check['gain'] == .4375 and check['direction_cos'] == 1
    rows = []
    for key, packet in evidence['rows'].items():
        old = archive[key]
        assert packet['blocks']['native'] == old['blocks']['ood']
        assert packet['physics'] == old['exact_physics'] and packet['seed'] == old['seed']
        clean = np.asarray(old['blocks']['clean'], dtype=np.float64)[:4, :3]
        native = np.asarray(old['blocks']['ood'], dtype=np.float64)[:4, :3]
        arms = {arm:decompose(native, np.asarray(packet['blocks'][arm], dtype=np.float64)[:4, :3], clean)
                for arm in ('task_region', 'shifted_region')}
        for arm, values in arms.items():
            assert np.isclose(np.sqrt(values['corrected_mse']), packet['metrics'][arm]['xyz'], atol=1e-10)
        case, lead = key.rsplit(':', 1)
        assert int(lead) == packet['lead']
        rows.append(dict(case=case, lead=packet['lead'], task=packet['task'], hard=case in hard, arms=arms))
    output = {}
    for lead in (32, 16):
        cohort = [r for r in rows if r['lead'] == lead]
        assert len(cohort) == 40
        groups = dict(all=cohort, common_failures=[r for r in cohort if r['hard']],
                      other_background=[r for r in cohort if not r['hard']])
        output[lead] = {name:{arm:summarize(group, arm) for arm in ('task_region', 'shifted_region')}
                        for name, group in groups.items()}
    dest = ROOT / f'{kind}.json'
    assert not dest.exists()
    write(dest, dict(sources={str(x):sha(x) for x in (Path(__file__), source, ARCHIVE, HISTORY)},
                     method=kind, groups='Shared failure labels from the previous fourteen complete policies.',
                     metric='First four commands, XYZ. Required correction comes from a frozen action on the clean twin.',
                     summary=output, rows=rows, training_updates=0, new_rollouts=0, formal_holdout_accessed=False))
    print('GRASP_ACTION_CORRECTION_DECOMPOSED', kind, output, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('kind', choices=READOUTS)
    run(cli.parse_args().kind)
