"""Exercise the actual process boundary used by replica evaluations."""

from functools import partial
import multiprocessing as mp
from pathlib import Path

import torch

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from v33.common import allocation
from . import certified_replica_renderer as certified, expanded_panel as runner


def main():
    place = allocation()
    digest = panel.sha(certified.CERTIFICATE)
    proof = certified.load(certified.CERTIFICATE, digest)
    _, _, cases, witnesses = runner.locked_inputs()
    identity, _ = runner.checked_execution(cases)
    folder = runner.HERE / f"replica_renderer_transport_{place['JobId']}"
    folder.mkdir()
    torch.set_num_threads(4)
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    worker = partial(certified.worker, certificate=str(certified.CERTIFICATE), digest=digest)
    proc = ctx.Process(target=worker, args=(child, folder / 'renderer', 'warm_baseline'))
    proc.start()
    child.close()
    rows = []
    try:
        for code, path in sorted(certified.REPLAYS.items()):
            probe = panel.read(path)
            assert code in proof['glass_codes'] and probe['execution'] == identity
            case = cases[probe['case']]
            archived = panel.read(Path(probe['archived']))
            parent.send(('qualify', case, witnesses[case['case_id']]))
            assert parent.poll(180)
            response, recorded = parent.recv()
            assert response == 'qualified', recorded
            assert recorded['first'] == recorded['second'] == archived['first']
            rows.append(dict(code=code, case=case['case_id'], local_resets=2,
                             matches_archived_policy_input=True, first=recorded['first']))
            print('replica renderer reset', code, case['case_id'], flush=True)
    finally:
        if proc.is_alive():
            try:
                parent.send(('stop',))
            except OSError:
                pass
        parent.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join(10)
    boot = panel.read(folder / 'renderer/glass_certificate.json')
    assert boot['sha256'] == digest and boot['glass_codes'] == proof['glass_codes']
    panel.write(folder / 'verified.json', dict(allocation=place, certificate=digest, cases=rows,
        policy_actions=0, scored_rollouts=0, science=identity))


if __name__ == '__main__':
    main()
