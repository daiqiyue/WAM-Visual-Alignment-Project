#!/usr/bin/env python3
"""Restore vendor repositories to the exact commits in the existing manifest."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
urls={"Light-WAM":"https://github.com/L1ziang/Light-WAM.git","DiT4DiT":"https://github.com/Mondo-Robotics/DiT4DiT.git","LIBERO":"https://github.com/Lifelong-Robot-Learning/LIBERO.git"}
manifest=json.loads((ROOT/'asset_manifest.json').read_text())
for name,sha in manifest['code_commits'].items():
    path=ROOT/'vendor'/name
    if path.exists():
        actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
        if actual!=sha:
            raise RuntimeError(f'{name}: existing checkout {actual} differs from pinned {sha}; refusing to overwrite')
    else:
        subprocess.run(['git','clone','--no-checkout',urls[name],str(path)],check=True)
        subprocess.run(['git','-C',str(path),'checkout','--detach',sha],check=True)
