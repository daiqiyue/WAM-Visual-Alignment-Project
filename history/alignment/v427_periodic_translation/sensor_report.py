"""Break the 40 verified sensor rollouts down by the simulator's noise IDs."""

from collections import defaultdict
from statistics import median

from . import experiment as protocol


FAMILIES = ('motion_blur', 'gaussian_blur', 'zoom_blur', 'fog', 'glass_blur')


def summary(rows):
    times = [r['first_action_edit_step'] for r in rows if r['first_action_edit_step'] is not None]
    return dict(cases=len(rows), native=sum(r['native'] for r in rows), texture=sum(r['texture'] for r in rows),
                candidate=sum(r['success'] for r in rows), changed=len(times),
                pixel_edit_blocks=sum(r['edited_blocks'] for r in rows), earliest_change=min(times, default=None),
                median_first_change=median(times) if times else None,
                gains=[r['case'] for r in rows if r['success'] and not r['native']],
                losses=[r['case'] for r in rows if r['native'] and not r['success']])


def run():
    path = protocol.BASE / 'verified_060.json'
    source = protocol.read(path)
    assert source['original_rotation_gripper_preserved_at_actual_state'] and len(source['rows']) == 60
    defaults = {r['case_id']: r for r in protocol.screen.cohort() if r['category'] == 'Sensor Noise'}
    sensor = {r['case']: r for r in source['rows'] if r['category'] == 'Sensor Noise'}
    assert set(defaults) == set(sensor) and len(sensor) == 40
    groups = defaultdict(list)
    for case, row in sensor.items():
        number = int(defaults[case]['perturbation'].rsplit('_noise_', 1)[1])
        assert 1 <= number <= 50 and (row['task'], row['native']) == (defaults[case]['task_index'], bool(defaults[case]['success']))
        family = FAMILIES[(number-1) // 10]
        groups[family].append(dict(row, noise_id=number, severity=(number-1) % 10 + 1))
    result = {name: summary(groups[name]) for name in FAMILIES}
    totals = summary(list(sensor.values()))
    assert sum(r['cases'] for r in result.values()) == totals['cases']
    assert totals['candidate'] == source['results']['Sensor Noise']['counts']['success']
    wrapper = protocol.BASE.parent / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py'
    protocol.write(protocol.BASE / 'sensor_by_family.json', dict(source_sha256=protocol.sha(path),
                   wrapper_sha256=protocol.sha(wrapper), overall=totals, families=result,
                   rows=[r for name in FAMILIES for r in groups[name]]))
    print('PERIODIC_TRANSLATION_SENSOR_FAMILIES', totals, result, flush=True)


if __name__ == '__main__':
    run()
