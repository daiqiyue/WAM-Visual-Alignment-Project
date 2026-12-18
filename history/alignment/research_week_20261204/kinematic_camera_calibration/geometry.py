"""Four gripper landmarks derived from the installed clean Panda model."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


def vector(element, name, default):
    return np.fromstring(element.get(name, default), sep=' ')


def rotation(element):
    q = vector(element, 'quat', '1 0 0 0')
    return Rotation.from_quat(np.r_[q[1:], q[0]])


class Gripper:
    def __init__(self, xml: Path):
        model = ElementTree.parse(xml).getroot().find('worldbody/body')
        base = rotation(model)
        assert np.all(vector(model, 'pos', '0 0 0') == 0.)
        site = model.find("body[@name='eef']")
        grip = vector(site, 'pos', '0 0 0') + rotation(site).apply(vector(site.find("site[@name='grip_site']"), 'pos', '0 0 0'))
        flange = model.find("site[@name='ft_frame']")
        centers = [np.zeros(3), base.apply(vector(flange, 'pos', '0 0 0') - grip)]
        axes = []
        for i, name in enumerate(('leftfinger', 'rightfinger'), 1):
            finger = model.find(f"body[@name='{name}']")
            pad = finger.find(f"body/geom[@name='finger{i}_pad_collision']")
            tip = finger.find('body')
            local = vector(tip, 'pos', '0 0 0') + rotation(tip).apply(vector(pad, 'pos', '0 0 0'))
            centers.append(base.apply(vector(finger, 'pos', '0 0 0') + rotation(finger).apply(local) - grip))
            axes.append(base.apply(rotation(finger).apply(vector(finger.find('joint'), 'axis', '0 0 1'))))
        self.centers, self.axes = np.array(centers), np.array(axes)

    def world_points(self, pose):
        hand = Rotation.from_rotvec(np.asarray(pose[3:6]))
        centers = self.centers.copy()
        centers[2:] += np.asarray(pose[6:8])[:, None] * self.axes
        return hand.apply(centers) + np.asarray(pose[:3])
