"""CPU reference from cached frozen-teacher targets; no encoder/policy forward."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def identity(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    config = read(BASE / 'diagnostics/theia_target_protocol.json')
    for path, expected in config['source_sha256'].items(): assert sha(ROOT / path) == expected, path
    for path, expected in config['input_sha256'].items(): assert sha(ROOT / path) == expected, path
    cache = ROOT / config['cache']
    teacher = read(cache / 'identity.json'); teacher_hash = identity(teacher)
    assert teacher_hash[:16] == cache.name and teacher['kind'] == 'theia'
    manifest = read(ROOT / 'dataset_split_v3.json')
    assert teacher['dataset_split'] == manifest['identity_sha256']
    episodes = {e['episode_index']: e for e in manifest['episodes']}
    import torch
    from torch.nn import functional as F
    assert not torch.cuda.is_initialized()
    files = {}; rows = []
    for case in config['cases']:
        episode = case['episode_index']; current = case['frame']; valid = current + 2 < episodes[episode]['length']
        assert episodes[episode]['split'] == 'validation'
        for view in range(2):
            paths = [cache / f'validation_e{episode}_f{min(current+offset,episodes[episode]["length"]-1)}_v{view}.pt' for offset in [0, 2]]
            tensors = []
            for path in paths:
                payload = torch.load(path, map_location='cpu', weights_only=False)
                assert payload['teacher_identity'] == teacher_hash
                value = payload['feature'].float()
                assert value.shape == (14, 14, 768) and torch.isfinite(value).all()
                tensors.append(value); files[str(path.relative_to(ROOT))] = sha(path)
            present, future = tensors
            distance = 1-F.cosine_similarity(present, future, dim=-1)
            self_distance = 1-F.cosine_similarity(present, present, dim=-1)
            rows.append(dict(sample=case['sample'], task_index=case['task_index'], episode_index=episode,
                frame=current, view='external' if view == 0 else 'wrist', future_offset=2, future_valid=valid,
                future_repeat_current_1_cosine=float(distance.mean()) if valid else None,
                current_repeat_current_1_cosine=float(self_distance.mean()),
                current_plus_future_repeat_1_cosine=float((self_distance.mean()+distance.mean())/2) if valid else float(self_distance.mean()),
                future_minus_current_RMS=float((future-present).square().mean().sqrt()) if valid else None,
                current_teacher_RMS=float(present.square().mean().sqrt()), future_teacher_RMS=float(future.square().mean().sqrt()),
                current_file=str(paths[0]), future_file=str(paths[1])))
    assert len(rows) == 40 and not torch.cuda.is_initialized()
    summary = {}
    for view in ['all_views', 'external', 'wrist']:
        selected = rows if view == 'all_views' else [r for r in rows if r['view'] == view]
        summary[view] = dict(windows=len(selected), unique_episodes=len({r['episode_index'] for r in selected}),
            valid_future_count=sum(r['future_valid'] for r in selected),
            future_repeat_current_1_cosine=statistics.mean(r['future_repeat_current_1_cosine'] for r in selected if r['future_valid']),
            current_plus_future_repeat_1_cosine=statistics.mean(r['current_plus_future_repeat_1_cosine'] for r in selected),
            future_minus_current_RMS=statistics.mean(r['future_minus_current_RMS'] for r in selected if r['future_valid']))
    output = BASE / 'diagnostics/cached_teacher_reference'; output.mkdir(exist_ok=True)
    with (output / 'per_window_view.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = dict(status='completed_CPU_cached_teacher_reference_no_model_forward',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cases=len(config['cases']), episodes=10, source_cache_identity=teacher_hash, teacher_identity=teacher,
        cached_payload_sha256=files, summary=summary, CUDA_initialized=False, GPU_computation=False,
        new_teacher_features_generated=0, new_rollouts=0,
        prediction_current_future_view_breakdown='unavailable; existing validation logged only aggregated prediction metrics',
        reference_role='oracle current Theia representation repeated at first future; diagnostic, not a policy control or free inference alternative')
    (output / 'reference.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# Cached Theia teacher temporal reference', '',
        'CPU read of all20 fixed posttraining-validation windows,10 episodes,2 views,RGB offsets0/2. No teacher encoder, policy or simulator forward. No new target cache written.', '',
        '|View|Valid future window/views|Repeat-current teacher future1-cosine|Current+future aggregate1-cosine|Future-current teacher RMS|',
        '|---|---:|---:|---:|---:|']
    for view, r in summary.items():
        lines.append(f"|{view}|{r['valid_future_count']}|{r['future_repeat_current_1_cosine']:.8f}|{r['current_plus_future_repeat_1_cosine']:.8f}|{r['future_minus_current_RMS']:.8f}|")
    lines += ['', 'The repeated representation comes from the real current-frame frozen Theia encoder. This is a diagnostic oracle reference, not an executable matched policy without online teacher cost. Cosine uses the same FP32 channel-wise convention as the auxiliary objective; current identity can show tiny floating-point residuals.',
        'Only teacher-target temporal variation is measured. Predicted current/future/view losses were not separately logged, so this cannot establish learned future-specific quality or identify a control-failure cause. RGBoffset2 is the existing first representative future, not supervision of every future RGB frame.',
        'All rows remain available, including any invalid-future masks. Two windows within an episode and the two camera views are not independent demonstrations. C0 previously sawlibero_all; these episodes are posttraining-disjoint, not a pretraining-heldout guarantee.']
    (output / 'reference.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'], summary=summary, new_teacher_features_generated=0)))


if __name__ == '__main__': main()
