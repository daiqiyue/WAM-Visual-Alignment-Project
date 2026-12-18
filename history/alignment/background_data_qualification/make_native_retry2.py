"""Use CPU-compiled support-surface rules; preserve both failed GPU versions."""
from pathlib import Path
import ast
import json

BASE=Path(__file__).resolve().parent


def once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def main():
    layout=json.loads((BASE/'evidence/layout_CPU_retry_result.json').read_text())
    assert layout['status']=='completed_CPU_support_surface_layout' and layout['XML_episodes_checked']==379 and layout['models_compiled']==10
    path=BASE/'native_retry2.py';assert not path.exists()
    text=(BASE/'native_retry.py').read_text()
    text=text.replace('native10_retry_plan.json','native10_retry2_plan.json').replace('native10_retry_result.json','native10_retry2_result.json').replace("BASE/'native_retry.sbatch'","BASE/'native_retry2.sbatch'").replace('background_native10_probe_20261108/retry_attempt1','background_native10_probe_20261108/retry_attempt2')
    text=once(text,"assert summary['status']=='completed_all10_data_qualification'", """assert summary['status']=='completed_all10_data_qualification'
    layout_path=BASE/'evidence/layout_CPU_retry_result.json';layout=json.loads(layout_path.read_text())
    assert layout['status']=='completed_CPU_support_surface_layout' and layout['XML_episodes_checked']==379 and layout['models_compiled']==10""")
    text=once(text,"sources=[Path(__file__),failed_path", "sources=[Path(__file__),layout_path,BASE/'layout_cpu_retry.py',BASE/'native_retry.py',BASE/'evidence/native10_retry_result.json',failed_path")
    text=once(text,"reused_completed_tasks=failed['tasks']", "support_surface_rules=layout['rules'],reused_completed_tasks=failed['tasks']")
    old="body_name,material_name=('living_room_table','living_room_table') if selected['task_id'] in [4,5,6,7,8] else ('study_table','desk')"
    text=once(text,old,"rule=plan['support_surface_rules'][str(selected['task_id'])]\n            body_name,material_name=rule['body_name'],rule['material_name']")
    ast.parse(text);path.write_text(text)
    batch=(BASE/'native_retry.sbatch').read_text().replace('background-native10-retry','background-native10-retry2').replace('native10-retry-%j.log','native10-retry2-%j.log').replace('background_data_qualification.native_retry','background_data_qualification.native_retry2')
    (BASE/'native_retry2.sbatch').write_text(batch)
    path=BASE/'environment_contract_retry2.py';assert not path.exists()
    text=(BASE/'environment_contract_retry.py').read_text()
    for old,new in [('environment_contract_retry_plan.json','environment_contract_retry2_plan.json'),('environment_contract_retry_result.json','environment_contract_retry2_result.json'),('native10_retry_plan.json','native10_retry2_plan.json'),('native10_retry_result.json','native10_retry2_result.json'),("BASE/'environment_contract_retry.sbatch'","BASE/'environment_contract_retry2.sbatch'"),("BASE/'native_retry.py'","BASE/'native_retry2.py'"),('from .native_retry import gate as parent_gate','from .native_retry2 import gate as parent_gate'),('environment_contract_retry_attempt1','environment_contract_retry_attempt2')]:text=text.replace(old,new)
    ast.parse(text);path.write_text(text)
    batch=(BASE/'environment_contract_retry.sbatch').read_text().replace('background-env-contract-retry','background-env-contract-retry2').replace('environment-retry-%j.log','environment-retry2-%j.log').replace('background_data_qualification.environment_contract_retry','background_data_qualification.environment_contract_retry2')
    (BASE/'environment_contract_retry2.sbatch').write_text(batch)
    (BASE/'evidence/native_retry2_scope.json').write_text(json.dumps(dict(cause='living_room_table visual geom belongs to child body living_room_table_col; first retry selected parent body',
        CPU_verification='all379 XML and all10 compiled representative models; exactly one noncollision visual geom and exclusive texture user',
        failed_GPU_jobs={'6887675':51,'6887740':10},cancelled_never_started_dependencies=['6887708','6887741'],
        affected_scope='New data generator diagnostic only, zero policy results or training affected.',
        reused_completed_tasks=[0,1,2,3],new_tasks=[4,5,6,7,8,9],original_sources_preserved=True),indent=2)+'\n')
    print('CPU-qualified retry2 versions created; no old source/result overwritten.')


if __name__=='__main__':main()
