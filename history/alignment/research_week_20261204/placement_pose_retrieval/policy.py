"""Choose a compatible clean release pose at the original control cadence."""

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands


ARMS = ('base', 'wait', 'source', 'retrieved')
WAIT = 24
MAX_SHIFT = .05
MAX_GRASP_OFFSET_CHANGE = .02


def desired_pose(item, receiver, grasp_offset):
    wrist = Rotation.from_rotvec(item['orientation'])
    position = receiver + np.asarray(item['object_relative']) - wrist.apply(grasp_offset)
    return position, wrist


def select(items, source, receiver, current):
    grasp_offset = np.asarray(source['grasp_offset'])
    observed = Rotation.from_rotvec(current[3:6])
    radius = np.linalg.norm(grasp_offset)
    ranked = []
    for item in items:
        if np.linalg.norm(np.asarray(item['grasp_offset']) - grasp_offset) > MAX_GRASP_OFFSET_CHANGE:
            continue
        position, rotation = desired_pose(item, receiver, grasp_offset)
        delta_xyz = np.linalg.norm(position - current[:3])
        delta_angle = (rotation * observed.inv()).magnitude()
        cost = float(np.hypot(delta_xyz, radius * delta_angle))
        ranked.append((cost, item is not source, item['episode'], item['frame'], item))
    assert ranked
    return min(ranked, key=lambda row: row[:4])[-1]


class PlacementPoseClock:
    def __init__(self, donor, shift, windows, points, roles, bank, arm):
        assert arm in ARMS
        self.donor = donor
        self.shift = shift
        self.windows = windows
        self.receivers = dict(zip(roles, points, strict=True))
        self.bank = bank
        self.arm = arm
        self.source = 0
        self.pending = 0
        self.active = None
        self.completed_slots = set()
        self.checks = []
        self.insertions = []

    def packet(self, hand, physical_step):
        if self.pending:
            return self.settle(hand)
        k = self.source
        if k >= len(self.donor['cmd']):
            return None
        value = commands(self.donor, self.shift, hand, k)
        slot = next((index for index in range(k, k + len(value))
                     if index in self.windows and index not in self.completed_slots), None)
        if slot is not None:
            item = self.windows[slot]
            record = dict(source=slot, physical=physical_step + slot - k, goal=item['goal'],
                          source_episode=item['episode'], exemplar_episode=None, sampled_followup_ticks=0)
            self.checks.append(record.copy())
            self.completed_slots.add(slot)
            if self.arm != 'base':
                prefix = slot - k
                idle = 8 - prefix
                self.pending = WAIT - idle
                self.source = slot
                self.active = dict(record=record, item=item, anchor=None)
                self.insertions.append(record)
                return np.concatenate([value[:prefix], np.zeros((idle, 7))])
        self.source += len(value)
        return value

    def settle(self, hand):
        event = self.active
        record = event['record']
        if event['anchor'] is None:
            source = event['item']
            receiver = self.receivers[source['goal'][2]]
            item = select(self.bank[tuple(source['goal'])], source, receiver, hand) if self.arm == 'retrieved' else source
            position, orientation = desired_pose(item, receiver, np.asarray(source['grasp_offset']))
            event['anchor'] = hand[:3].copy()
            shift = position - event['anchor']
            distance = float(np.linalg.norm(shift))
            event['position'] = event['anchor'] + shift * (MAX_SHIFT / distance if distance > MAX_SHIFT else 1.)
            event['rotation'] = orientation
            record.update(exemplar_episode=item['episode'], exemplar_frame=item['frame'],
                          changed_exemplar=item is not source,
                          target_position=event['position'].tolist(), target_orientation=orientation.as_rotvec().tolist(),
                          raw_shift_m=float(np.linalg.norm(position - event['anchor'])))
        if self.arm == 'wait':
            feedback = np.zeros(6)
        else:
            delta = (event['rotation'] * Rotation.from_rotvec(hand[3:6]).inv()).as_rotvec()
            feedback = np.clip(.25 * np.r_[(event['position'] - hand[:3]) / .05, delta / .5], -.4, .4)
        length = min(self.pending, 8)
        record['sampled_followup_ticks'] += 1
        output = np.repeat(np.r_[feedback, 0.][None], length, axis=0)
        self.pending -= length
        if self.pending == 0 and length < 8:
            release = commands(self.donor, self.shift, hand, self.source)[:8 - length]
            self.source += len(release)
            output = np.concatenate((output, release))
        return output


def fixture():
    source = dict(episode=1, frame=15, grasp_offset=[0., 0., .1], orientation=[0., 0., 0.],
                  object_relative=[.04, 0., .1], goal=['on', 'cup', 'plate'])
    peer = dict(source, episode=2, object_relative=[.005, 0., .1])
    incompatible = dict(peer, episode=3, grasp_offset=[.04, 0., .1])
    origin = np.zeros(3)
    hand = np.r_[.004, np.zeros(7)]
    assert select([source, peer, incompatible], source, origin, hand) is peer
    donor = dict(cmd=np.zeros((40, 7)), pose=np.zeros((40, 8)))
    donor['cmd'][:, 6] = 1
    donor['cmd'][15:, 6] = -1
    for arm in ARMS:
        clock = PlacementPoseClock(donor, np.zeros((40, 3)), {15: source}, [origin], ['plate'],
                                   {tuple(source['goal']): [source, peer]}, arm)
        first_release = next(step + index for step in range(0, 64, 8)
                             for index in np.flatnonzero(clock.packet(hand, step)[:, 6]))  # includes the exact release command
        assert first_release == (15 if arm == 'base' else 39)
