"""CPU checks of all four qualification artifacts; no new training."""
import json
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import now, sha, write
from v34.verify_training import same_values
from .runtime import BASE, ARMS
from .train import location, plan


def main():
    identity = plan()
    torch.set_num_threads(1)
    states, records = {}, []
    for stage, steps in [('smoke16', 16), ('smallfit512', 512)]:
        for arm in ARMS:
            folder = location(arm, stage)
            status = json.loads((folder / 'status.json').read_text())
            assert status['status'] == 'completed' and status['updates_completed'] == steps
            assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
            assert status['inference_test']['routing'] == list(range(8)) * 4
            assert json.loads((folder / 'all_state_restore.json').read_text())['passed']
            assert json.loads((folder / 'action_reads_projector.json').read_text())['action_gradient_projector_norm'] > 0
            if arm == 'semantic_theia':
                assert json.loads((folder / 'inference_without_label_teacher.json').read_text())['teacher_targets_never_called']
            if stage == 'smallfit512':
                assert status['small_fit']['improved']
            locked = folder / f'step_{steps:05d}_locked.pt'
            state = torch.load(locked, map_location='cpu', weights_only=False)
            latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
            assert state['step'] == steps and state['sources'] == source_identity()
            for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
                assert same_values(state[key], latest[key]), key
            assert state['initialization']['v39_plan_sha256'] == identity['identity_sha256']
            assert all(torch.isfinite(p).all() for p in state['parameters'].values())
            states[(stage, arm)] = dict(initialization=state['initialization'],
                action_parameters={n: p for n, p in state['parameters'].items() if n.startswith('action_model.')})
            rows = [json.loads(x) for x in (folder / 'updates.jsonl').read_text().splitlines()]
            assert [r['step'] for r in rows] == list(range(1, steps + 1))
            data = Windows('train')
            for row in rows:
                spec = data.spec((row['step'] - 1) % 4 if stage == 'smallfit512' else row['step'] - 1)
                assert row['sample'] == f"episode{spec['episode_index']}:frame{spec['frame']}"
                assert row['alignment_weight'] == (.1 if arm == 'semantic_theia' else 0.)
            assert rows[0]['diagnostics']['action_gradient_H8_norm'] > 0
            if arm == 'semantic_theia':
                assert rows[0]['diagnostics']['weighted_alignment_gradient_H8_norm'] > 0
                assert rows[0]['diagnostics']['teacher_requires_grad'] is False
            else:
                assert all(r['alignment_loss'] == 0 for r in rows)
            records.append(dict(arm=arm, stage=stage, steps=steps, checkpoint_sha256=sha(locked),
                exact_restore=True, native_sampler=True, fitting=status.get('small_fit')))
            del state, latest
    controls = [s['initialization'] for s in states.values()]
    for key in ['initial_action_and_bridge_sha256', 'initial_projector_sha256', 'video_C0', 'action_parameters']:
        assert len({json.dumps(s[key], sort_keys=True) for s in controls}) == 1, key
    assert not same_values(states[('smoke16', ARMS[0])]['action_parameters'], states[('smoke16', ARMS[1])]['action_parameters'])
    write(BASE / 'qualification_verified.json', dict(status='completed', utc=now(),
        plan_sha256=identity['identity_sha256'], both_small_fits_improved=True,
        all_parameters_optimizer_RNG_exact=True, same_initial_actor_and_projector=True,
        native_inference_without_label_teacher=True, action_and_alignment_reach_real_memory=True,
        four_runs=records, new_rollouts=0, new_main_updates=1056, restore_probe_updates=8))


if __name__ == '__main__':
    main()
