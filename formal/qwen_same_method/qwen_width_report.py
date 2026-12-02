"""Render manuscript-ready tables and the reproducibility receipt."""
import argparse
from pathlib import Path

from qwen_width_stats import read

LABELS = {'vqa_v2': 'VQA v2', 'vizwiz': 'VizWiz', 'textvqa': 'TextVQA', 'chartqa': 'ChartQA'}


def percent(value):
    return f'{100 * value:.2f}%'


def points(value):
    return f'{100 * value:+.2f}'


def interval(values):
    return '[' + ', '.join(map(points, values)) + ']'


def conclusion(method, values):
    lo, hi = values['interval']
    if lo > 0:
        return f'{method} 从 W8 降到 W4 后，四源等权严格反转率上升 {100 * values["difference"]:.2f} 个百分点。'
    if hi < 0:
        return f'{method} 从 W8 降到 W4 后，四源等权严格反转率下降 {abs(100 * values["difference"]):.2f} 个百分点。'
    return f'{method} 的配对差值为 {points(values["difference"])} 个百分点，区间覆盖零。'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    evidence = args.evidence
    results = read(evidence / 'RESULT.json')
    route = read(evidence / 'ROUTE.json')
    lock = read(evidence / 'LOCK.json')
    primary, common = results['method_specific'], results['common_to_all_five']

    lines = ['# Qwen3-VL-8B 同方法位宽补充实验', '',
             '在 v6.4 已揭盲的固定队列上开展同图补充分析。VQA v2、VizWiz、TextVQA、ChartQA 各 256 张图。',
             '逐图比较同一量化方法的 W4 与 W8，先在每个题源内取均值，再对四源等权。'
             '严格反转指两个候补的领先顺序相对 BF16 完全对调。'
             '两项主比较分别报告按题源分层、逐图配对重抽 10,000 次所得的双侧 97.5% 区间。', '',
             '## 正文表', '',
             '| 量化方法 | W4 严格反转率 | W8 严格反转率 | W4−W8（百分点） | 97.5% 区间（百分点） | 有效图 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method, v in primary.items():
        lines.append(f'| {method} | {percent(v["w4"])} | {percent(v["w8"])} | {points(v["difference"])} | '
                     f'{interval(v["interval"])} | {v["valid_images"]} |')
    lines.extend(['', ''.join(conclusion(method, v) for method, v in primary.items()),
                  '', '## 逐源附表', '',
                  '每种方法在 BF16、W4、W8 共享同一唯一首选的图上计算。'
                  '剔除涉及参考答案或共同首选的候选对。BF16 并列对从分母移除。'
                  'W4 或 W8 的并列保留在分母内，严格反转计为零。', ''])
    for title, stats in (('各方法有效样本', primary), ('五臂共同有效样本', common)):
        lines.extend([f'### {title}', '',
                      '| 方法 | 题源 | 有效图 | 可比较对 | BF16 并列对 | W4/W8 并列对 | W4/W8 严格反转对 | '
                      'W4 | W8 | 差值（百分点） | 97.5% 区间（百分点） |',
                      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for method, aggregate in stats.items():
            for source, v in aggregate['sources'].items():
                ties = '/'.join(map(str, v['quantized_ties']))
                inversions = '/'.join(map(str, v['strict_inversions']))
                lines.append(f'| {method} | {LABELS[source]} | {v["valid_images"]} | {v["comparable_pairs"]} | '
                             f'{v["excluded_bf16_ties"]} | {ties} | {inversions} | '
                             f'{percent(v["w4"])} | {percent(v["w8"])} | {points(v["difference"])} | '
                             f'{interval(v["interval"])} |')
        lines.append('')
    lines.extend(['| 五臂共同样本 | W4 | W8 | 差值（百分点） | 97.5% 区间（百分点） | 有效图 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for method, v in common.items():
        lines.append(f'| {method} | {percent(v["w4"])} | {percent(v["w8"])} | {points(v["difference"])} | '
                     f'{interval(v["interval"])} | {v["valid_images"]} |')

    path = route['path']
    receipts = [read(evidence / path / 'receipts' / f'target_{arm}.json') for arm in route['target_arms']]
    lines.extend(['', '## 工程验证与运行', '',
                  f'- 实例 `{lock["instance"]}`，单卡 RTX 4090D，批大小 1。检查点修订 `{lock["revision"]}`。',
                  '- 原 160 张校准图、252 个语言层线性投影、组长 128 和 BF16 激活。'
                  'GPTQ 保留 1% 阻尼规则，AWQ 在 20 点搜索网格上为 W8 重新选择缩放系数。',
                  '- 扩展后的打包路径与归档工程分数完全一致的图数为 '
                  + '、'.join(f'{arm} {value}/{route["archival_rows"][arm]}'
                             for arm, value in route['archival_exact_rows'].items()) + '。'])
    for arm, by_source in route['packed_vs_same_code_dense'].items():
        count = sum(v['images'] for v in by_source.values())
        exact = sum(v['exact_logits'] for v in by_source.values())
        top = sum(v['top_sets_agree'] for v in by_source.values())
        pair = sum(v['all_pair_signs_agree'] for v in by_source.values())
        flips = sum(v['all_strict_flips_agree'] for v in by_source.values())
        ties = sum(v['all_ties_agree'] for v in by_source.values())
        max_delta = max(v['max_absolute_logit_delta'] for v in by_source.values())
        lines.append(f'- {arm} 打包与同码 BF16 在 {count} 张工程图上比较。四项分数一致 {exact} 张，'
                     f'首选集合一致 {top} 张，全部候选对的排序一致 {pair} 张，严格反转判定一致 {flips} 张，'
                     f'并列判定一致 {ties} 张，最大单项分差 {max_delta:.4f}。')
    explanation = ('四个量化臂从各自整数码反量化到 BF16，在统一推理路径重跑。AWQ 保留激活缩放。'
                   if path == 'dense' else '工程验证通过，复用原 GPTQ-W4、AWQ-W4 分数，打包路径评分两个 W8 臂。')
    minutes = sum(r['seconds'] for r in receipts) / 60
    peak = max(r['peak_gpu_bytes'] for r in receipts) / 2**30
    for arm in ('GPTQ8', 'AWQ8'):
        fit = read(evidence / 'quantization' / f'{arm}.json')
        maximum = max(max(v['relative_error'].values()) for v in fit['shapes'].values())
        lines.append(f'- {arm} 全部 252 层通过整数码往返核验。代表形状与同码 BF16 线性层的最大相对误差 '
                     f'{100 * maximum:.3f}%。校准用时 {fit["fit_seconds"]:.1f} 秒，'
                     f'峰值 GPU 分配显存 {fit["peak_gpu_bytes"] / 2**30:.2f} GiB。')
    lines.extend([f'- {explanation} BF16 参照沿用原评分。',
                  f'- 新增目标前向 {route["planned_target_forwards"]:,} 次。逐臂实测合计 {minutes:.1f} 分钟（含模型加载），'
                  f'峰值 GPU 分配显存 {peak:.2f} GiB。工程试跑外推预算 {route["pilot_budget_seconds"] / 60:.1f} 分钟。',
                  '- 目标评分逐臂用时与峰值显存为 '
                  + '、'.join(f'{r["arm"]} {r["seconds"]:.1f} 秒／{r["peak_gpu_bytes"] / 2**30:.2f} GiB'
                             for r in receipts) + '。', '',
                  '## 复算', '',
                  '从任意工作目录运行 `python qwen_width_stats.py reproduce --root <证据解包目录>`。'
                  '脚本从逐臂分数和原参考答案重建两项终点、逐源计数、共同样本敏感性结果和区间，并逐项核对归档。', ''])
    report = evidence.parent / '同方法位宽对照_实验结果.md'
    report.write_text('\n'.join(lines), encoding='utf8')
    print(report)


if __name__ == '__main__':
    main()
