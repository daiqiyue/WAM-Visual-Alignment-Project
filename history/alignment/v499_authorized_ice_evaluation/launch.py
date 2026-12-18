"""Run the original clean audit and submit ICE fallbacks through the checked launcher."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

from v494_pregrasp_policy_switch import evaluate as switch


HERE=Path(__file__).resolve().parent
ORIGINAL= switch.submit


def submit_with_gpu_dispatch(target):
    def submit(primary,alternate):
        if '--partition=ice-gpu' in alternate:
            script=Path(alternate[-2])
            assert script.name=='GPU.sbatch' and alternate[-1].isdecimal()
            alternate=[*alternate[:-2],f'--output={script.parent / "gpu-%j.log"}',
                       str(HERE/'GPU.sbatch'),target,alternate[-1]]
        return ORIGINAL(primary,alternate)
    return submit


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('target',choices=('path','envelope'))
    cli.add_argument('job')
    args=cli.parse_args()
    assert args.job.isdecimal()
    with patch.object(switch,'submit',submit_with_gpu_dispatch(args.target)):
        if args.target=='path':
            switch.launch(args.job)
        else:
            from v497_early_envelope_policy_switch import evaluate as envelope
            with patch.object(sys,'argv',[sys.argv[0],'launch',args.job]):
                envelope.main()


if __name__=='__main__':
    main()
