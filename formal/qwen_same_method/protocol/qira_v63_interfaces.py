"""Compare the single registered alternate prompt on already exposed controls."""
import argparse

import torch

from qira_v62_interface_gate import scored_cell, stage_reader
from qira_v62_model_probe import NewReader
from qira_v63_gpu import roster, score_control, wait_file
from qira_v63_roles import LETTERS, OLD, ROOT, SOURCES, read, save, verify_control


ORIGINAL = 'Answer with a single uppercase option letter.'
ALTERNATE = 'Use the printed label beside your answer. Reply with one uppercase letter.'
LAYOUT_MODELS = ('qwen8', 'intern8', 'idefics2')
LAYOUT_SOURCES = ('vqa_v2', 'visual4')
LAYOUTS = ('D_last', 'D_inner', 'K_last', 'K_inner')


def traced_preparation(engine, marker):
    traces = {}
    if isinstance(engine, NewReader):
        processor = engine.processor
        render = processor.apply_chat_template

        def render_prompt(message, **kwargs):
            if marker == 'alternate':
                content = message[0]['content'][-1]
                assert content['text'].endswith(ORIGINAL)
                content['text'] = content['text'][:-len(ORIGINAL)]+ALTERNATE
            text = render(message, **kwargs)
            current['prompt'] = text
            return text

        processor.apply_chat_template = render_prompt
    else:
        body = engine.text

        def render_prompt(row, mapping):
            text = body(row, mapping)
            assert text.count(ORIGINAL) == 1
            if marker == 'alternate':
                text = text.replace(ORIGINAL, ALTERNATE, 1)
            current['prompt'] = text
            return text

        engine.text = render_prompt
    current = {}
    prepare = engine.prepare

    def traced(row, view=None, **kwargs):
        current.clear()
        data = prepare(row, **kwargs) if view is None else prepare(row, view)
        batch, tokens = data
        pixels = batch.get('pixel_values', batch.get('input_image_embeds'))
        assert torch.is_tensor(pixels) and pixels.numel() > 0 and len(set(tokens)) == 4
        traces.setdefault(row['sample_id'], {})[repr(row['views']['R'] if view is None else row['views'][view])] = {
            'rendered_message': current['prompt'], 'input_tail_token_ids': batch['input_ids'][0, -16:].tolist(),
            'output_token_ids': tokens, 'image_tensor_shape': list(pixels.shape)}
        return data

    engine.prepare = traced
    return traces


def scored(engine, traces, model, arm, prompt, tier, name):
    rows = roster(name)
    root = ROOT/'secondary_interface'/prompt/model/arm
    p = root/f'{name}.json'
    if p.exists():
        return read(p)['cells']
    received, wall = scored_cell(engine, rows, tier, 'lookup', arm, verify=True)
    by_id = {r['sample_id']: r for r in rows}
    for entry in received:
        view = entry['view']
        ident = entry['sample_id']
        row = by_id[ident]
        entry['top_semantic'] = [j for j, x in enumerate(entry['semantic_logits']) if x == max(entry['semantic_logits'])]
        entry['rendered'] = traces[ident][repr(row['views'][view])]
        assert entry['rendered']['output_token_ids'] == entry['tokens']
        assert all(entry['semantic_logits'][entry['letter_map'][a]] == z for a, z in zip(LETTERS, entry['printed_logits']))
    if name.endswith('_lookup'):
        old = read(OLD/'private'/f'{name}_keys.json')
        checks = {}
        for entry in received:
            view = entry['view']
            state = checks.setdefault(view, {'correct': 0, 'n': 0})
            state['correct'] += entry['top_semantic'] == [old[entry['sample_id']]['gold']]
            state['n'] += 1
        assert all(cell['n'] == 16 for cell in checks.values())
    else:
        checks = score_control(received, verify_control(rows))
    save(p, {'cells': checks, 'rows': received, 'pipeline_seconds': wall})
    print('V63_SECONDARY_INTERFACE', model, arm, prompt, name, {v: c['correct'] for v, c in checks.items()}, flush=True)
    return checks


def old_passes(model, sources, tier, arm='BF16'):
    status = read(OLD/'interface'/model/arm/'STATUS.json')['cells']
    return all(min(status[f'{s}_{tier}_lookup']['lookup_unique_correct'].values()) >= 15 for s in sources)


@torch.inference_mode()
def run(model, arm, scope, prompt):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    engine, revision, layers = stage_reader(model, arm, False)
    traces = traced_preparation(engine, prompt)
    if scope == 'exposed':
        groups = [('common', SOURCES)]
        if model in LAYOUT_MODELS:
            groups.append(('layout', LAYOUT_SOURCES))
        results = {}
        for tier, sources in groups:
            results[tier] = {}
            for s in sources:
                results[tier][s] = scored(engine, traces, model, arm, prompt, tier, f'{s}_{tier}_lookup')
    else:
        tier = scope
        sources = LAYOUT_SOURCES if tier == 'layout' else SOURCES
        results = {}
        for source in sources:
            results[source] = {}
            for number in (1, 2):
                name = f'{source}_{tier}_qual{number}'
                wait_file(ROOT/'media'/f'{name}_QA.json')
                results[source][str(number)] = scored(engine, traces, model, arm, prompt, tier, name)
    payload = {'model': model, 'scope': scope, 'arm': arm, 'revision': revision, 'prompt': prompt, 'cells': results,
               'runtime_layer_receipt': layers, 'gpu_peak_bytes': torch.cuda.max_memory_allocated()}
    save(ROOT/'secondary_interface'/prompt/model/arm/f'{scope}_RESULT.json', payload)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=('qwen8', 'phi', 'gemma4b', 'intern8', 'idefics2'))
    p.add_argument('arm', choices=('BF16', 'RTN4', 'RTN8'))
    p.add_argument('scope', choices=('exposed', 'common', 'layout'))
    p.add_argument('prompt', choices=('direct', 'alternate'))
    a = p.parse_args()
    run(a.model, a.arm, a.scope, a.prompt)
