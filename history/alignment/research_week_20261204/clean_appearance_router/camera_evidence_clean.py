"""Check the two modified clean starts against their original scene labels."""

from pathlib import Path

import h5py
import numpy as np
import torch

from research_week_20261204.local_grasp_likelihood import run as readout
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from research_week_20261204.scene_visual.vision import estimate as original_estimate
from . import camera_evidence as method
from .appearance import descriptors, pack


def matrix(n, k, seed):
    return torch.randn((n,k), generator=torch.Generator().manual_seed(seed)).cuda()/k**.5


@torch.no_grad()
def main():
    alloc = readout.live_allocation()
    out = method.HERE/f"camera_evidence_clean_{alloc['JobId']}"
    out.mkdir()
    audit = panel.read(method.AUDIT)
    assert all(panel.sha(Path(p)) == sha for p,sha in audit['sources'].items())
    assert audit['validation_episodes'] == 70 and not audit['plus_training_inputs']
    flagged = [r for r in audit['rows'] if min(r['reliability']) < 1.]
    assert len(flagged) == audit['attenuated_clean_starts'] == 2
    appearance = panel.read(Path(panel.read(method.LOCK)['weights']))
    plan = panel.checked_lock()
    names = {v:k for k,v in panel.read(Path(plan['names']))['instruction_map'].items()}
    cameras = panel.read(Path(plan['calibration']))['camera_calibration']
    visual_path = Path(plan['models'])
    receipt = panel.read(visual_path.with_name('verified.json'))
    assert panel.sha(visual_path) == receipt['assets'][str(visual_path)] and receipt['train'] == 308
    reference_path = visual_path.with_name('validation_predictions.json')
    assert panel.sha(reference_path) == receipt['assets'][str(reference_path)]
    models, reference = panel.read(visual_path),panel.read(reference_path)
    task_plan = panel.ALIGN/'v320_contact_lead_visual_probe/plan.json'
    samples = panel.read(task_plan)['tasks']
    bank_receipt, = (panel.W/'scene_visual').glob('bank_*/verified.json')

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    teacher, loading = readout.Dinov2WithRegistersModel.from_pretrained(str(readout.enc.DINO),
        local_files_only=True, output_loading_info=True)
    assert not any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    teacher.eval().requires_grad_(False).cuda()
    proj, reduction = matrix(768,64,24601),matrix(64,32,26502)
    rows = []
    sources = [Path(__file__),method.AUDIT,visual_path,reference_path,bank_receipt,task_plan]
    for record in flagged:
        task, episode = record['task'],record['episode']
        source = samples[str(task)]
        sample, = [s for s in source['samples'] if s['episode'] == episode]
        assert sample['split'] == 'validation'
        task_bank = bank_receipt.parent/f'task_{task}'
        approval = panel.read(task_bank/'verified.json')
        labels = task_bank/'validation_labels.json'
        assert episode in approval['val_ids'] and episode not in approval['train_ids']
        assert panel.sha(labels) == approval['labels']
        sources.extend((labels,task_bank/'verified.json'))
        from research_week_20261204.scene_visual.fit import RangeFile
        with RangeFile(source['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as db:
            demo = db['data'][sample['raw_demo']]
            images = [np.ascontiguousarray(demo['obs/'+k][0][::-1,::-1])
                      for k in ('agentview_rgb','eye_in_hand_rgb')]
            pose = np.r_[demo['obs/ee_states'][0],demo['obs/gripper_states'][0]].astype(np.float32)
        params = pack(appearance['models'][str(task)])
        scores, reliability = method.camera_weights(descriptors(images),params,appearance['threshold'])
        np.testing.assert_array_equal(scores,record['scores'])
        np.testing.assert_array_equal(reliability,record['reliability'])
        observation = readout.CurrentObservation(*images,pose,names[task])
        grid = (readout.teacher_grid(teacher,observation,proj)@reduction).reshape(2,14,14,32).cpu().numpy()
        calibration = cameras[names[task]]['geometry']
        model = models[str(task)]
        joint = original_estimate(grid,pose,calibration,model,'dino')
        np.testing.assert_allclose(joint,reference[str(episode)]['dino'],atol=2.e-6,rtol=0)
        np.testing.assert_array_equal(joint,method.estimate(grid,pose,calibration,model,np.ones(2)))
        weighted = method.estimate(grid,pose,calibration,model,reliability)
        truth = np.asarray(panel.read(labels)[str(episode)])
        assert truth.shape == joint.shape == weighted.shape
        rows.append(dict(episode=episode,task=task,reliability=record['reliability'],
                         landmarks=[dict(name=item['name'],fixed=item['fixed'],
                           original_cm=float(np.linalg.norm(p-y)*100),
                           weighted_cm=float(np.linalg.norm(q-y)*100),displacement_cm=float(np.linalg.norm(q-p)*100))
                           for item,p,q,y in zip(model,joint,weighted,truth,strict=True)]))
        print(rows[-1],flush=True)
    panel.write(out/'verified.json',dict(job=alloc['JobId'],checked_starts=rows,unchanged_clean_starts=68,
        qualification='clean physical-label readout only',policy_rollouts=0,plus_training_inputs=0,
        sources={str(p):panel.sha(p) for p in sources}))


if __name__ == '__main__':
    main()
