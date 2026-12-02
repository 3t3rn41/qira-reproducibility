"""Write the main and sensitivity tables from audited Gemma results."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def percent(value):
    return f'{100 * value:.2f}%'


def difference(value):
    return f'{100 * value:+.2f}'


def interval(values):
    return f'[{difference(values[0])}, {difference(values[1])}]'


def rates(v):
    return f'{percent(v["w4"])} | {percent(v["w8"])} | {difference(v["difference"])} | {interval(v["interval"])}'


def detail_table(summary, n=256):
    rows = ['| 量化方法 | W4 反转率 | W8 反转率 | W4−W8（百分点） | 双侧 97.5% 区间（百分点） | '
            '有效图 | 可比较对 | BF16 并列对 | W4/W8 并列对 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method, v in summary.items():
        details = v['sources']['vqa_v2']
        valid = v['valid_images']
        ties = '/'.join(map(str, details['quantized_ties']))
        rows.append(f'| {method} | {rates(v)} | {valid}/{n}（{valid / n:.1%}） | '
                    f'{details["comparable_pairs"]} | {details["excluded_bf16_ties"]} | {ties} |')
    return rows


def conclusion(stats):
    supported = [method for method, v in stats.items() if v['interval'][0] > 0]
    if len(supported) == 2:
        return 'GPTQ 与 AWQ 在 Gemma 的 VQA v2 上都复现了 Qwen 的方向，从 W8 降到 W4 后严格反转率上升。'
    text = []
    for method, v in stats.items():
        lo, hi = v['interval']
        if lo > 0:
            text.append(f'{method} 复现了 Qwen 的方向，从 W8 降到 W4 后严格反转率上升。')
        elif hi < 0:
            text.append(f'{method} 的差值反向，从 W8 降到 W4 后严格反转率下降。')
        else:
            text.append(f'{method} 的差值区间覆盖零。')
    return ''.join(text)


def completed(evidence, lock):
    result = read(evidence / 'RESULT.json')
    main = result['method_specific']
    common = result['common_to_all_five']
    qwen = read(evidence / 'QWEN_VQA_V2.json')
    report = ['# Gemma-3-4B-IT 同方法位宽跨家族复验', '',
              '使用 v6.9 冻结的 256 张 VQA v2 目标图，每个图像组件一题。'
              '严格反转指两个候补选项相对 BF16 的先后顺序完全对调。', '',
              '## Gemma 正文表', '', *detail_table(main), '', conclusion(main), '',
              '逐方法筛入 BF16、W4、W8 共享同一唯一首选且至少有一个可比较候选对的图。'
              '候选对剔除参考答案和共同首选。BF16 并列对从分母移除。量化并列保留在分母内，计为零次严格反转。'
              '先算逐图 W4−W8 差值，再在有效图取均值。以 10,000 次整图配对重抽的 1.25% 与 98.75% 分位数形成区间，'
              '两项主比较使用 Bonferroni 校正，共享重抽索引。', '',
              '## 五臂共同样本附表', '',
              *detail_table(common), '',
              '## 跨家族 VQA v2 对照', '',
              'Gemma 与 Qwen 分别使用各自的 256 张 VQA v2 目标图。两批图的上游别名交集为零。', '',
              '| 模型与队列 | 量化方法 | W4 | W8 | W4−W8（百分点） | 双侧 97.5% 区间（百分点） | 有效图 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for model, data in (('Gemma · v6.9 冻结队列', main), ('Qwen · v6.4 已揭盲补充队列', qwen)):
        for method, v in data.items():
            report.append(f'| {model} | {method} | {rates(v)} | {v["valid_images"]} |')

    report.extend(['', '## 工程验证与运行', '',
                   '| 评分臂 | 控制块 1 | 控制块 2 | 自然工程图逐项复现 | 目标前向 | 评分时间（秒） | 峰值显存（GiB） |',
                   '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    timings = []
    for arm in lock['arm_order']:
        qual = read(evidence / 'qualification' / f'{arm}.json')
        runtime = read(evidence / 'runtime' / f'{arm}.json')
        timings.append(runtime['total_seconds'])
        a, b = [v['correct'] for v in qual['controls'].values()]
        report.append(f'| {arm} | {a}/16 | {b}/16 | {qual["engineering_exact_repeat"]}/32 | '
                      f'{runtime["target_forwards"]} | {runtime["score_seconds"]:.1f} | {runtime["peak_gpu_bytes"] / 2**30:.2f} |')
    gate = read(evidence / 'GATE.json')
    audit = read(evidence / 'ROLE_AUDIT.json')
    report.extend(['',
                   f'- 检查点修订 `{lock["revision"]}`。四个量化臂使用原 160 张校准图、238 个语言线性投影、组长 128。'
                   '恢复归档 W4 整数码，并分别拟合 W8。四臂同码反量化到 BF16 评分，保留 AWQ 输入通道缩放。',
                   f'- CPU 复核 {audit["historical_scored_ids"]:,} 个历史评分 ID，目标与校准、工程、试点及已评分图像组件均无交集。'
                   '五臂共 1,280 条目标分数封存后接入答案键。',
                   f'- 单卡 RTX 4090D，批大小 1。工程外推 {gate["predicted_target_total_seconds"] / 60:.1f} 分钟，'
                   f'目标逐臂完整用时合计 {sum(timings) / 60:.1f} 分钟（含加载和恢复）。',
                   '', '## 只读复算', '',
                   '解包后执行 `python gemma_analysis.py reproduce --root .`。'
                   '脚本核对五臂分数与样本顺序，复算两项差值、区间、逐图有效性和并列计数，并与归档逐项比较。', ''])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    evidence = args.evidence
    lock = read(evidence / 'LOCK.json')
    lines = completed(evidence, lock)
    out = evidence.parent / 'Gemma跨家族复验_实验结果.md'
    out.write_text('\n'.join(lines), encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
