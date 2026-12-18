"""Read back changes in the first executed commands on matched physical starts."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..qualify import read, sha, write


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'control_lock.json'
RESULT = HERE / 'independent_control.json'
ARMS = ('native', 'retrieval', 'canonical')


def first_packet(row, identity, arm):
    receipt = Path(row[arm]['receipt'])
    verified = read(receipt)
    assert verified['execution'] == identity and verified['case'] == row['case'] and verified['variant'] == arm
    array = receipt.with_name('actions.npy')
    assert sha(array) == verified['assets']['actions.npy']
    actions = np.load(array, allow_pickle=False)
    assert actions.shape == (row[arm]['steps'], 7) and len(actions) >= 8
    initial = verified['first']
    clean_key = initial['post_warmup_simulator_state_sha256'], initial['instruction']
    return clean_key, initial, actions[:8]


def main():
    identity = sha(LOCK)
    report = read(RESULT)
    assert report['lock'] == identity and report['new_scored_rollouts'] == 180
    clean, camera = {}, {}
    for row in report['rows']:
        packets = {arm: first_packet(row, identity, arm) for arm in ARMS}
        key, initial, _ = packets['native']
        assert all(value[:2] == (key, initial) for value in packets.values())
        if row['category'] == 'Clean':
            assert key not in clean
            clean[key] = row, packets
        else:
            assert row['category'] == 'Camera Viewpoints' and row['case'] not in camera
            camera[row['case']] = (key, row, packets)
    assert len(clean) == 20 and len(camera) == 40
    effects = []
    for key, row, packets in camera.values():
        anchor, clean_packets = clean[key]
        initial = packets['native'][1]
        clean_initial = clean_packets['native'][1]
        assert all(initial[field] == clean_initial[field] for field in ('wrist_sha256', 'proprio_sha256', 'instruction'))
        assert initial['image_sha256'] != clean_initial['image_sha256']
        translation = {arm: float(np.linalg.norm(packets[arm][2][:, :3] - clean_packets[arm][2][:, :3], axis=1).mean())
                       for arm in ARMS}
        effects.append(dict(case=row['case'], clean_case=anchor['case'],
                            template_correction=row['canonical']['decision']['reason'],
                            correction_applied=row['canonical']['decision']['applied'],
                            success={arm: row[arm]['success'] for arm in ARMS},
                            first_eight_mean_translation_delta=translation,
                            first_packet_exact_vs_clean={arm: bool(np.array_equal(packets[arm][2], clean_packets[arm][2]))
                                                         for arm in ARMS}))
    summary = {}
    for arm in ARMS:
        values = [row['first_eight_mean_translation_delta'][arm] for row in effects]
        summary[arm] = dict(mean=float(np.mean(values)), median=float(np.median(values)),
                            exact=sum(row['first_packet_exact_vs_clean'][arm] for row in effects))
    write(HERE / 'paired_first_packet.json',
          dict(source=sha(RESULT), cases=effects, first_eight_action_command_delta=summary,
               correction_reasons=dict(Counter(row['template_correction'] for row in effects)),
               scope='Eight executed normalized commands issued on the same physics, different images; not a trajectory claim.'))
    print(summary)


if __name__ == '__main__':
    main()
