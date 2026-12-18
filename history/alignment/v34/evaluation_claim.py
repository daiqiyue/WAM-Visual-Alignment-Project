"""Prevent ambiguous Slurm receipts from creating concurrent shard writers."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import time

from v33.common import now, write


@contextmanager
def claim(base, arm, shard):
    base = Path(base)
    assert re.fullmatch('[a-z_]+', arm) and shard in range(7)
    slot = base / 'evaluation_claims' / arm / f'shard{shard}'
    slot.parent.mkdir(parents=True, exist_ok=True)
    owner = dict(job=os.environ.get('SLURM_JOB_ID'), pid=os.getpid(), host=socket.gethostname(),
                 started_utc=now(), nonce=time.time_ns(), arm=arm, shard=shard)
    try:
        # Directory creation is atomic across the shared filesystem. No timeout
        # steals a claim: hard-kill leftovers require authoritative recovery.
        slot.mkdir()
    except FileExistsError:
        existing = slot / 'owner.json'
        write(base / 'evaluation_claim_refusals' / f'{owner["job"]}_{owner["nonce"]}.json',
              dict(**owner, reason='active or unresolved shard owner',
                   existing_owner=json.loads(existing.read_text()) if existing.exists() else None))
        raise RuntimeError(f'Refusing duplicate or unresolved evaluation owner: {slot}')
    try:
        write(slot / 'owner.json', owner)
        status = base / 'evaluation' / arm / f'shard{shard}/status.json'
        if status.exists() and json.loads(status.read_text()).get('status') == 'completed':
            write(base / 'evaluation_claim_refusals' / f'{owner["job"]}_{owner["nonce"]}.json',
                  dict(**owner, reason='shard already completed; preserve its status and latency data'))
            raise RuntimeError(f'Refusing to overwrite completed evaluation: {status}')
        yield owner
    finally:
        assert json.loads((slot / 'owner.json').read_text()) == owner
        write(base / 'evaluation_claim_history' / f'{owner["job"]}_{owner["nonce"]}.json',
              dict(**owner, released_utc=now()))
        (slot / 'owner.json').unlink()
        slot.rmdir()


@contextmanager
def from_cli(base):
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--arm')
    parser.add_argument('--shard', type=int)
    args, _ = parser.parse_known_args()
    if args.arm is None or args.shard is None:
        # Preserve the original evaluator's help and argument-error handling.
        yield None
        return
    with claim(base, args.arm, args.shard) as owner:
        yield owner
