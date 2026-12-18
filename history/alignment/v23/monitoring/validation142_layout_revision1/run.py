"""Separate cosmetic revision; retain the frozen original and byte-exact CSVs."""
import inspect
import json
import os
from pathlib import Path

from v23.analysis import validation as original
from v23.common import sha

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = json.loads((HERE / 'plan.json').read_text())
    assert sha(__file__) == plan['script_sha256']
    assert sha(original.__file__) == plan['original_source_sha256']
    for path, expected in plan['original_CSV_sha256'].items():
        assert sha(path) == expected
    source = inspect.getsource(original.main)
    replacements = {
        "f'validation142_CPU_{os.environ[\"SLURM_JOB_ID\"]}'":
            "f'validation142_layout1_CPU_{os.environ[\"SLURM_JOB_ID\"]}'",
        "fig.suptitle(f'Fixed5,000 endpoint: {title}',fontsize=12,y=1.07)":
            "fig.suptitle(f'Fixed5,000 endpoint: {title}',fontsize=12,y=1.20)",
        "fig.legend(*axes[0].get_legend_handles_labels(),fontsize=8,loc='outside upper center',ncol=2)":
            "fig.legend(*axes[0].get_legend_handles_labels(),fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.09),ncol=2,frameon=False)",
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, (old, source.count(old))
        source = source.replace(old, new)
    namespace = dict(vars(original), HERE=HERE)
    exec(compile(source, 'identical142_values_only_legend_title_and_new_output_directory', 'exec'), namespace)
    namespace['main']()
    for filename in ['validation142_endpoints.csv', 'validation142_contrasts.csv']:
        assert sha(HERE / filename) == sha(Path(original.__file__).parent / filename)
    proof = dict(
        passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        purpose='Only title/legend layout and unique output paths changed after actual original-image inspection',
        every_endpoint_and_contrast_CSV_byte_exact=True,
        original_figures_and_frozen_sources_preserved=True,
        new_GPU_jobs=0, new_rollouts=0,
        plan_sha256=sha(HERE / 'plan.json'),
        AI_image_review='pending actual inspection', human_reviews=0, goal_achieved=False,
    )
    with (HERE / 'completed.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
