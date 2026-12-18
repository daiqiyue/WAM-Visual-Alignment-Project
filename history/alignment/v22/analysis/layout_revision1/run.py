"""Cosmetic legend placement only; original sources/figures and every value retained."""
import inspect
import json
import os
from pathlib import Path
from v22.analysis import validation as original
from v22.common import sha

HERE=Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=json.loads((HERE/'plan.json').read_text())
    assert sha(__file__)==plan['script_sha256'] and sha(original.__file__)==plan['original_source_sha256']
    for path,expected in plan['original_CSV_sha256'].items():assert sha(path)==expected
    source=inspect.getsource(original.main)
    replacements={
        "f'validation142_CPU_{os.environ[\"SLURM_JOB_ID\"]}'":"f'validation142_layout1_CPU_{os.environ[\"SLURM_JOB_ID\"]}'",
        "fig.suptitle(f'Fixed5,000 endpoint: {title}',fontsize=12)":"fig.suptitle(f'Fixed5,000 endpoint: {title}',fontsize=12,y=1.10)",
        "axes[0].legend(fontsize=7,loc='best')":"fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.045),ncol=2,frameon=False,fontsize=9)",
        "dpi=180)":"dpi=180,bbox_inches='tight')"}
    for old,new in replacements.items():
        assert source.count(old)==1,(old,source.count(old));source=source.replace(old,new)
    namespace=dict(vars(original),HERE=HERE)
    exec(compile(source,'same_all142_values_only_legend_title_and_unique_output_layout','exec'),namespace)
    namespace['main']()
    for filename in ['validation142_endpoints.csv','validation142_contrasts.csv']:
        assert sha(HERE/filename)==sha(HERE.parent/filename),filename
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],purpose='Legend/title layout only; no recomputed metric or experiment change',
        every_endpoint_and_contrast_CSV_byte_exact=True,original_figures_and_sources_preserved=True,new_GPU_jobs=0,new_rollouts=0,
        plan_sha256=sha(HERE/'plan.json'),AI_image_review='pending actual inspection',goal_achieved=False)
    with (HERE/'completed.json').open('x') as f:f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
