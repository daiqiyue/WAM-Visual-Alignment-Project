"""Use the original independent verifier on the new matching run."""

import sys
from unittest.mock import patch

from v154_wrist_metric_correspondence import verify as original

from .qualify import BASE


if __name__=='__main__':
    with patch.object(original,'BASE',BASE):
        original.audit(sys.argv[1])
