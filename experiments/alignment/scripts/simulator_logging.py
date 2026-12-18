"""Route robosuite's fixed /tmp log to this run, leaving its install untouched."""
import importlib
import logging
import os
from pathlib import Path


def prepare_simulator_logging(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    original=logging.FileHandler
    class RunFileHandler(original):
        def __init__(self,filename,*args,**kwargs):
            if os.fspath(filename)=='/tmp/robosuite.log':filename=out/'robosuite.log'
            super().__init__(filename,*args,**kwargs)
    logging.FileHandler=RunFileHandler
    try:importlib.import_module('robosuite')
    finally:logging.FileHandler=original
