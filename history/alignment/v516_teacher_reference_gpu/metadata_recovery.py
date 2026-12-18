"""Normalize diagnostic metadata to its archived JSON types, preserving all tensors."""

import json
from unittest.mock import patch

from v67_arps.teacher import Teacher

from . import probe


original_targets = Teacher.targets


def normalized_targets(self,item,data):
    current,future,valid,metadata = original_targets(self,item,data)
    normalized = json.loads(json.dumps(metadata))
    assert normalized['episode']==metadata['episode'] and normalized['frame']==metadata['frame']
    assert normalized['endpoints']==metadata['endpoints']
    return current,future,valid,normalized


if __name__=='__main__':
    with patch.object(Teacher,'targets',normalized_targets):
        probe.run()
