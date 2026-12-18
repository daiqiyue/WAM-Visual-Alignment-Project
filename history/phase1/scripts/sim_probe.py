import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('SLURM_JOB_ID'), 'Simulator check must run in Slurm'
sys.path.insert(0,str(ROOT/'vendor/LIBERO'))
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import torch
from PIL import Image
import numpy as np

suite=benchmark.get_benchmark_dict()['libero_10']()
instruction=json.loads((ROOT/'cases.jsonl').read_text().splitlines()[0])['instruction']
task_id=next(i for i in range(suite.n_tasks) if suite.get_task(i).language==instruction)
task=suite.get_task(task_id)
env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
env.seed(7)
env.reset()
states=torch.load(Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file,weights_only=False,map_location='cpu')
obs=env.set_init_state(states[0])
for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
Image.fromarray(np.ascontiguousarray(obs['agentview_image'][::-1,::-1])).save(ROOT/'evidence/simulator_probe.png')
np.save(ROOT/'evidence/simulator_probe_state.npy',env.sim.get_state().flatten())
print('Simulator reset/render/step OK; task_id',task_id,'actual success',env.check_success(),flush=True)
env.close()
