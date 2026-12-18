"""Perform the same fixed paired-image diagnostic after fitting is locked."""

from unittest.mock import patch

from v387_multiscale_luminance import diagnostic as shared
from . import filter,screen


if __name__=="__main__":
    with patch.multiple(shared,filter=filter,screen=screen):
        shared.run()
