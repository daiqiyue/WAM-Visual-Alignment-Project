"""CPU-only descriptive breakdown of completed historical v3 OOD outcomes."""
from .common import *
import csv
from collections import defaultdict

METHODS = ['continued_baseline', 'frozen_video_baseline', 'svam_structure_control',
           'svam_cosmos', 'robustwam_query_control', 'robustwam_cosmos', 'agra_cosmos']
CATEGORIES = ['Light Conditions', 'Background Textures', 'Sensor Noise']

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def csv_out(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    verify()
    inputs = [ROOT/'formal_by_case_v3.csv', ROOT/'final_protocol_v3.json',
              ROOT/'formal_by_seed_v3.csv', ROOT/'formal_seed_statistics_v3.csv',
              BASE/'case_mapping_v3.csv']
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    all_rows = read_csv(inputs[0])
    assert len(all_rows) == 3278
    rows = [r for r in all_rows if r['split'] == 'plus' and r['method'] in METHODS]
    assert len(rows) == 7*3*89
    mapping = [r for r in read_csv(BASE/'case_mapping_v3.csv') if r['suite'] == 'plus']
    assert len(mapping) == 89
    grouped = defaultdict(list)
    for row in rows:
        assert row['reset_verified'] == 'True'
        grouped[row['method'], int(row['variant'])].append(row)
    long_variants = []
    wide_variants = []
    for spec in mapping:
        shared = {k: spec[k] for k in ['case_directory', 'task_index_0_based', 'task_zh',
                  'base_task_name', 'libero_plus_id', 'suite_index', 'category',
                  'difficulty_level', 'variant_suffix', 'corruption_kind',
                  'noise_code', 'corruption_severity_1_to_10']}
        wide = dict(shared)
        for method in METHODS:
            own = sorted(grouped[method, int(spec['libero_plus_id'])],
                         key=lambda r: int(r['training_seed']))
            assert [r['training_seed'] for r in own] == ['0', '1', '2']
            assert all(r['base_task_name'] == spec['base_task_name'] and
                       r['category'] == spec['category'] for r in own)
            successes = sum(int(r['success']) for r in own)
            long_variants.append({**shared, 'method': method,
                'seed0_success': int(own[0]['success']), 'seed1_success': int(own[1]['success']),
                'seed2_success': int(own[2]['success']), 'successes': successes,
                'rollouts': 3, 'success_rate': successes/3,
                'scope': 'one fixed variant/init0; three trained policies, one rollout each; not three repeats of one policy'})
            wide[method] = f'{successes}/3 ({100*successes/3:.1f}%)'
        wide_variants.append(wide)
    task_categories = []
    wide_task_categories = []
    categories = []
    task_ids = list(dict.fromkeys(s['task_index_0_based'] for s in mapping))
    for task_id in task_ids:
        for category in CATEGORIES:
            specs = [s for s in mapping if s['task_index_0_based'] == task_id and s['category'] == category]
            assert len(specs) in [2, 3]
            shared = {k: specs[0][k] for k in ['task_index_0_based', 'task_zh', 'base_task_name']}
            shared.update(category=category, variant_count=len(specs), training_seeds=3)
            wide = dict(shared)
            for method in METHODS:
                own = [r for r in long_variants if r['method'] == method and
                       r['task_index_0_based'] == task_id and r['category'] == category]
                n = sum(r['rollouts'] for r in own)
                successes = sum(r['successes'] for r in own)
                task_categories.append({**shared, 'method': method, 'successes': successes,
                                        'rollouts': n, 'success_rate': successes/n})
                wide[method] = f'{successes}/{n} ({100*successes/n:.1f}%)'
            wide_task_categories.append(wide)
    historical = {r['method']: r for r in read_csv(ROOT/'formal_seed_statistics_v3.csv')}
    prefix = dict(zip(CATEGORIES, ['light', 'background', 'noise']))
    for method in METHODS:
        for category in CATEGORIES:
            own = [r for r in task_categories if r['method'] == method and r['category'] == category]
            successes = sum(r['successes'] for r in own)
            n = sum(r['rollouts'] for r in own)
            assert n == (87 if category == 'Light Conditions' else 90)
            rate = successes/n
            assert abs(rate-float(historical[method][prefix[category]+'_micro_rate_mean'])) < 1e-12
            categories.append({'method': method, 'category': category, 'tasks': 10,
                'variants_per_seed': n//3, 'training_seeds': 3, 'successes': successes,
                'rollouts': n, 'micro_success_rate': rate,
                'task_macro_success_rate': sum(r['success_rate'] for r in own)/10})
    outputs = {'ood_success_by_variant.csv': long_variants,
               'ood_variant_comparison.csv': wide_variants,
               'ood_success_by_task_category.csv': task_categories,
               'ood_task_category_comparison.csv': wide_task_categories,
               'ood_success_by_category.csv': categories}
    for name, data in outputs.items():
        csv_out(BASE/name, data)
    lines = ['# Existing formal OOD success breakdown', '',
        '仅整理已完成的 v3 历史正式结果；没有新 rollout，也不混入 v5 开发消融。', '',
        '每任务×类别通常3个不同变体，每变体由训练seed0/1/2各运行一次，因此通常9条。task07光照仅2个变体，共6条。固定具体变体的成功率分母为3，来自三个不同已训练策略，不是同一策略三次独立重复。每变体固定init0与原随机数规则。', '',
        '类别汇总采用micro：光照87条、背景90条、传感器90条/方法。光照有一个任务少一个变体，因此micro与任务等权macro不同，CSV同时保留。', '',
        '|method|Light Conditions|Background Textures|Sensor Noise|',
        '|---|---:|---:|---:|']
    for method in METHODS:
        own = [next(r for r in categories if r['method'] == method and r['category'] == c) for c in CATEGORIES]
        lines.append('|'+method+'|'+'|'.join(f"{r['successes']}/{r['rollouts']} ({100*r['micro_success_rate']:.1f}%)" for r in own)+'|')
    lines += ['', '[每具体变体，89行横向对照](ood_variant_comparison.csv) · [每任务×类别，30行横向对照](ood_task_category_comparison.csv)', '',
        '单个具体变体只有3个训练seed结果，只能提供粗粒度描述，不能据此声称稳定成功概率或显著方法优势。类别内也混合不同变体，并不意味着固定了同一个光照/纹理参数。历史final已经暴露，这些新拆分是描述性整理，不用于重新选checkpoint或调参。', '',
        '## 各任务在各扰动类别下的成功数', '',
        '|task|类别|'+'|'.join(METHODS)+'|', '|---|---|'+'|'.join(['---:']*len(METHODS))+'|']
    for r in wide_task_categories:
        lines.append('|'+r['task_index_0_based']+' '+r['task_zh']+'|'+r['category']+'|'+'|'.join(r[m] for m in METHODS)+'|')
    (BASE/'ood_success_breakdown.md').write_text('\n'.join(lines)+'\n')
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    verify()
    write(BASE/'evidence/ood_breakdown_verification.json', {'status': 'passed', 'created_UTC': utc(),
        'historical_input_rollouts': 3278, 'trained_policy_OOD_rollouts_used': len(rows),
        'variants': 89, 'methods': 7, 'training_seeds': [0,1,2], 'init_state_id_per_Plus_variant': 0,
        'category_totals_match_existing_formal_tables': True, 'new_rollouts': 0,
        'immutable_input_sha256': before, 'analysis_source_sha256': sha(Path(__file__)),
        'output_sha256': {n:sha(BASE/n) for n in [*outputs, 'ood_success_breakdown.md']}})
    print(json.dumps({'category_results': categories,
        'fixed_examples_first_variant_per_category': [r for r in wide_variants if r['case_directory'] in ['case000','case003','case006']]}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
