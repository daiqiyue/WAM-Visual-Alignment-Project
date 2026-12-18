"""Compare paired start-image errors with finished rollouts of the same operator."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from .screen import read


BRANCHES = {
    'blind_sensor_correction': ('v386_clean_sensor_calibration', 'fixed_start_diagnostic.json'),
    'multiscale_luminance': ('v387_multiscale_luminance', 'initial_diagnostic.json'),
    'clean_edge_restoration': ('v388_clean_edge_restoration', 'initial_diagnostic.json'),
    'clean_color_cast': ('v389_clean_color_cast', 'initial_diagnostic.json'),
}


def score(rollouts_file):
    report = read(rollouts_file)
    directory, filename = BRANCHES[report['candidate']]
    source = Path(__file__).resolve().parents[1] / directory / filename
    diagnostics = read(source)
    grouped = diagnostics.get('observations') or diagnostics['rows']
    initial = {r['case']: (category, r) for category, rows in grouped.items() for r in rows}
    assert len(initial) == 140 and len(report['rows']) == len({row['case'] for row in report['rows']})
    totals = defaultdict(Counter)
    effects = defaultdict(list)
    detail = []
    chromatic = report['candidate'] == 'clean_color_cast'
    for evaluation in report['rows']:
        case = evaluation['case']
        group, pixel = initial[case]
        assert group == evaluation['category'] and (chromatic or pixel['matched_state'])
        if chromatic:
            initial_pixels = pixel['trace']['pixels']
            original, corrected = pixel['original_chroma_rmse'], pixel['corrected_chroma_rmse']
        elif 'trace' in pixel:
            initial_pixels = pixel['trace']['pixels']
            original, corrected = pixel['original'], pixel['candidate']
        else:
            initial_pixels = pixel['changed_pixels']
            original, corrected = pixel['original_error'], pixel['candidate_error']
        assert initial_pixels == evaluation['first_edited_pixels']
        delta = float(corrected - original)
        direction = 'closer' if delta < 0 else 'farther' if delta > 0 else 'unchanged'
        net = int(evaluation['success']) - int(evaluation['reference_success'])
        label = 'gain' if net > 0 else 'loss' if net < 0 else 'same_outcome'
        for name in ((group, 'Plus') if group != 'Clean' else ('Clean',)):
            totals[name][(direction, label)] += 1
            if label != 'same_outcome':
                effects[name].append(delta)
        detail.append(dict(case=case, category=group, first_pixels_changed=initial_pixels,
                           first_pixel_rmse_delta=delta, outcome=label,
                           first_action_changed=not evaluation['same_first_block'],
                           first_changed_step=evaluation['first_changed_action_index']))
    results = {group: {direction: {label: histogram[(direction, label)]
                for label in ('gain', 'loss', 'same_outcome')}
                for direction in ('closer', 'farther', 'unchanged')} for group, histogram in totals.items()}
    return dict(arm=report['candidate'], complete=report['complete'], actual=report['actual'], comparison=results,
                pixel_metric='chroma RMSE' if chromatic else 'RGB RMSE',
                event_median_pixel_rmse_delta={k: float(np.median(values)) for k, values in effects.items()},
                sources={str(p): sha(p) for p in (source, rollouts_file)}, rows=detail)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('rollouts', nargs='+', type=Path)
    args = cli.parse_args()
    arms = [score(p) for p in args.rollouts]
    assert len(arms) == len({arm['arm'] for arm in arms}) and not args.output.exists()
    write(args.output, dict(utc=now(), scope='first rendered observation and actual fixed closed-loop outcomes',
                            policy_updates=0, new_rollouts=0, arms=arms))
    print({a['arm']: a['comparison'].get('Background Textures') for a in arms}, flush=True)
