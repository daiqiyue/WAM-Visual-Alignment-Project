"""Compare actual joint K/V intervention with the sum of its separate action changes."""

import json
from pathlib import Path

import numpy as np

from v33.common import sha, write


BASE = Path(__file__).resolve().parent
PRIVILEGED = BASE.parent / 'v479_action_key_value'
SPECTRUM = BASE.parent / 'v481_clean_value_alignment'
FILENAMES = (PRIVILEGED / 'verified.json', SPECTRUM / 'verified.json', PRIVILEGED / 'plan.json')


def read(path):
    return json.loads(Path(path).read_text())


def collect(audit, field, sources):
    rows = {}
    for source, checksum in audit['sources'].items():
        assert sha(source) == checksum
        sources[source] = checksum
        packet = read(source)
        assert packet['plan'] == audit['plan'] and packet['optimizer_updates'] == 0
        if packet['part'] == 'held':
            continue
        records = packet['rows']
        records = records.values() if isinstance(records, dict) else records
        for row in records:
            key = f"{row['case']}:{row['lead']}"
            assert key not in rows
            rows[key] = row[field]
    assert len(rows) == 80
    return rows


def compare(commands, keys, values, joint, clean, coordinates):
    native, key_only, value_only, both, target = [np.asarray(block, dtype=np.float64)[:4, coordinates]
                                                 for block in (commands['native'], commands[keys],
                                                               commands[values], commands[joint], clean)]
    assert all(block.shape == (4, 3) and np.isfinite(block).all() for block in (native, key_only, value_only, both, target))
    summed = key_only + value_only - native
    residual = both - summed

    def rms(value):
        return float(np.sqrt(np.mean(value**2)))

    return dict(native=rms(native-target), keys=rms(key_only-target), values=rms(value_only-target),
                sum_of_separate_action_deltas=rms(summed-target), joint=rms(both-target),
                interaction=rms(residual), actual_joint_delta=rms(both-native),
                joint_improves_over_sum=bool(rms(both-target)+1e-12 < rms(summed-target)))


def main():
    sources = {str(path): sha(path) for path in (*FILENAMES, Path(__file__))}
    oracle, spectrum, lock = map(read, FILENAMES)
    assert oracle['plan'] == lock['identity_sha256'] and oracle['privileged_diagnostic']
    hard = set(lock['hard_cases'])
    actual = collect(oracle, 'actions', sources)
    alternate = collect(spectrum, 'commands', sources)
    assert actual.keys() == alternate.keys() == oracle['rows'].keys() == spectrum['states'].keys()
    rows = []
    for key, observed in sorted(actual.items()):
        alternative = alternate[key]
        assert observed['native'] == alternative['native']
        clean = observed['matched_clean']
        entry = oracle['rows'][key]
        row = dict(case=entry['case'], lead=entry['lead'], task=entry['task'], common_failure=entry['case'] in hard)
        for component, coordinates in [('translation',slice(0,3)),('rotation',slice(3,6))]:
            row[component] = {'matched_clean_KV': compare(observed, 'keys', 'values', 'keys_and_values', clean, coordinates),
                              'clean_spectrum_KV': compare(alternative, 'keys_only', 'values_only', 'both', clean, coordinates)}
        assert np.isclose(row['translation']['matched_clean_KV']['joint'],entry['metrics']['keys_and_values']['xyz_rms'])
        assert np.isclose(row['translation']['clean_spectrum_KV']['joint'],spectrum['states'][key]['metrics']['both']['xyz_rms'])
        rows.append(row)
    summary = {}
    for lead in (32, 16):
        for group in ('all', 'common_failure'):
            cases = [row for row in rows if row['lead'] == lead and (group == 'all' or row['common_failure'])]
            assert len(cases) == (40 if group == 'all' else 23)
            result = {}
            for component in ('translation','rotation'):
                for branch in ('matched_clean_KV','clean_spectrum_KV'):
                    observed = [row[component][branch] for row in cases]
                    metrics = {name: float(np.mean([point[name] for point in observed])) for name in observed[0]
                               if name != 'joint_improves_over_sum'}
                    result[f'{component}_{branch}'] = dict(cases=len(cases), **metrics,
                        joint_improves_over_sum=sum(point['joint_improves_over_sum'] for point in observed))
            summary[f'{lead}_{group}'] = result
    output = BASE / 'verified.json'
    assert not output.exists()
    write(output, dict(sources=sources, rows=rows, summary=summary, first_steps=4,
                       optimizer_updates=0, new_rollout_scores=0, formal_holdout_opened=False))
    for key, result in summary.items():
        print(key,{name: (round(m['sum_of_separate_action_deltas'],5),round(m['joint'],5),m['joint_improves_over_sum'])
                   for name,m in result.items()})


if __name__ == '__main__':
    main()
