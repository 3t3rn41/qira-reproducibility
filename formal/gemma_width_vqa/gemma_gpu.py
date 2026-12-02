"""Restore Gemma W4, fit W8, and score the registered BF16 path."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from gemma_preflight import ARMS, QWEN, REVISION, ROOT, V67, V69
import qira_v64_gpu as gpu
from qira_v6_assets import read, save
from qira_v6_formats import GROUP, gptq, replay
from qira_v63_gpu import score_control
from qira_v63_roles import verify_control
from qira_v67_native import calibration, install, verify_scoring
from qira_v62_interface_gate import stage_reader

sys.path.insert(0, str(QWEN))
from qwen_width_gpu import DenseFromCodes, PackedWidth, affine8, search_awq8, unpack

SCRATCH = Path('/dev/shm/gemma_width_vqa_20261122')
MODEL = 'gemma4b'
REPLAY_FIELDS = ('sample_id', 'view', 'printed_logits', 'semantic_logits', 'letter_map', 'tokens',
                 'top_semantic', 'quantized_layers_called')


def open_reader(lock):
    reader, revision, _ = stage_reader(MODEL, 'BF16', False)
    assert revision == lock['revision'] == REVISION and reader.names == lock['target_layers']
    gpu.fixed_alternate(reader)
    return reader


def packed_from_file(path, bits, dimensions):
    values = load_file(path, device='cuda:0')
    layer = PackedWidth.__new__(PackedWidth)
    nn.Module.__init__(layer)
    layer.bits = bits
    layer.out_features, layer.in_features = dimensions
    for key in ('packed', 'scales', 'zeros', 'factor', 'bias'):
        layer.register_buffer(key, values.get(key))
    return layer


def verify_buffers(packed, original, arm):
    bits = packed.bits
    limit = (1 << bits) - 1
    assert original.weight.dtype == torch.bfloat16
    assert tuple(original.weight.shape) == (packed.out_features, packed.in_features)
    groups = (packed.in_features + GROUP - 1) // GROUP
    assert packed.scales.shape == packed.zeros.shape == (packed.out_features, groups)
    assert packed.scales.dtype == (torch.float32 if arm.startswith('GPTQ') else torch.bfloat16)
    assert packed.zeros.dtype == torch.int16 and packed.packed.dtype == torch.int32
    assert bool(torch.isfinite(packed.scales).all() and (packed.scales >= 0).all())
    assert 0 <= int(packed.zeros.min()) <= int(packed.zeros.max()) <= limit
    if arm.startswith('AWQ'):
        assert packed.factor.dtype == torch.bfloat16 and packed.factor.shape == (packed.in_features,)
        assert bool(torch.isfinite(packed.factor).all() and (packed.factor > 0).all())
    else:
        assert packed.factor is None and bool((packed.zeros == (1 << (bits - 1))).all())
    assert torch.equal(packed.bias, original.bias) if original.bias is not None else not packed.bias.count_nonzero()
    codes = unpack(packed)
    assert 0 <= int(codes.min()) <= int(codes.max()) <= limit
    regenerated = PackedWidth(codes, packed.scales, packed.zeros, packed.factor, original.bias, bits)
    assert torch.equal(regenerated.packed, packed.packed)
    return codes, {'group': GROUP, 'bits': bits, 'shape': list(original.weight.shape),
                   'codes_range': [int(codes.min()), int(codes.max())],
                   'zero_range': [int(packed.zeros.min()), int(packed.zeros.max())],
                   'scale_range': [float(packed.scales.min()), float(packed.scales.max())],
                   'integer_roundtrip_exact': True, 'bias_exact': True,
                   'activation_scaling': packed.factor is not None}


def compare_dense(packed, codes, engine, arm, generator, real_sample=None):
    width = packed.in_features
    scales = packed.scales.repeat_interleave(GROUP, dim=1)[:, :width]
    zeros = packed.zeros.repeat_interleave(GROUP, dim=1)[:, :width]
    expected = ((codes.float() - zeros.float()) * scales.float()).bfloat16().contiguous()
    assert torch.equal(expected, engine.weight)
    batch = torch.randn((33, width), device='cuda', dtype=torch.bfloat16, generator=generator)
    inputs = {'synthetic': batch}
    if real_sample is not None:
        inputs['real_decoder_input'] = real_sample
    output = {}
    for tag, x in inputs.items():
        scaled = (x.float() / packed.factor.float()).bfloat16() if arm.startswith('AWQ') else x
        manual = F.linear(scaled.contiguous(), expected, packed.bias)
        actual = engine(x)
        assert torch.equal(actual, manual)
        output[tag] = {'shape': list(x.shape), 'max_abs_error': float((actual - manual).abs().max())}
    return output


def restore(reader, arm, lock):
    base = V67 / 'native' / MODEL / arm if arm.endswith('4') else SCRATCH / arm
    weights = base / 'packed' if arm.endswith('4') else base
    receipt = read(base / 'PACKED_QUALIFICATION.json') if arm.endswith('4') else read(ROOT / 'quantization' / f'{arm}.json')
    assert receipt['revision'] == REVISION and set(receipt['layers']) == set(lock['target_layers'])
    assert receipt['calibration_ids'] == [r['sample_id'] for r in lock['calibration']]
    gen = torch.Generator(device='cuda').manual_seed(671010)
    layers, shapes = {}, {}
    for name in reader.names:
        original = reader.model.get_submodule(name)
        path = weights / f'{name}.safetensors'
        packed = packed_from_file(path, int(arm[-1]), receipt['layers'][name]['shape'])
        codes, layers[name] = verify_buffers(packed, original, arm)
        dense = DenseFromCodes(packed)
        dims = (*original.weight.shape, original.bias is not None)
        if dims not in shapes:
            shapes[dims] = compare_dense(packed, codes, dense, arm, gen)
        install(reader, name, dense)
    if arm.endswith('4'):
        save(ROOT / 'quantization' / f'{arm}.json', {
            'status': 'PASS', 'origin': str(base), 'revision': REVISION, 'group': GROUP, 'activation': 'BF16',
            'layers': layers, 'shapes': {str(k): v for k, v in shapes.items()},
            'calibration_ids': receipt['calibration_ids'], 'historical_quantization': receipt})
    verify_scoring(reader)


def build8(reader, arm, lock):
    tick = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    blocks = defaultdict(list)
    for name in reader.names:
        block, module, layer = name.rsplit('.', 2)
        blocks[block].append(f'{module}.{layer}')
    assert len(blocks) == 34
    captures, ids = calibration(reader, blocks)
    assert ids == [row['sample_id'] for row in lock['calibration']]
    folder = SCRATCH / arm
    folder.mkdir(parents=True, exist_ok=True)
    coverage, measured = {}, {}
    gen = torch.Generator(device='cuda').manual_seed(671010)
    for block, names in blocks.items():
        inputs = captures.pop(block)
        fields = {'_names': names}
        unused, calls, samples = replay(reader.model.get_submodule(block), inputs, fields, arm[:-1] + '4')
        del unused, inputs
        for leaf in names:
            name = f'{block}.{leaf}'
            original = reader.model.get_submodule(name)
            factor = None
            if arm.startswith('AWQ'):
                sums, count, positions = fields[calls[leaf]]
                factor, ratio, costs = search_awq8(original.weight, torch.cat(positions), sums / count)
                codes, scales, zeros = affine8(original.weight.float() * factor.float())
                codes = codes[:, :original.in_features]
                details = {'selected_scale_ratio': ratio, 'scale_search_costs': costs}
            else:
                hessian, count = fields[calls[leaf]]
                try:
                    codes, scales, damping = gptq(original.weight, hessian.clone().mul_(2 / count), 8)
                    solver = 'cuda'
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    codes, scales, damping = gptq(original.weight, hessian.cpu().mul_(2 / count), 8)
                    solver = 'cpu'
                zeros = torch.full_like(scales, 128, dtype=torch.int16)
                details = {'solver': solver, 'damping': damping}
            packed = PackedWidth(codes, scales, zeros, factor, original.bias, 8)
            decoded, record = verify_buffers(packed, original, arm)
            assert torch.equal(decoded, codes)
            dense = DenseFromCodes(packed)
            dims = (*original.weight.shape, original.bias is not None)
            if dims not in measured:
                measured[dims] = compare_dense(packed, decoded, dense, arm, gen, samples[calls[leaf]])
            install(reader, name, dense)
            temp = folder / f'{name}.partial'
            save_file({k: t.cpu().contiguous() for k, t in packed.named_buffers()}, temp)
            temp.replace(folder / f'{name}.safetensors')
            coverage[name] = record | details
            del original, dense, packed, decoded, codes, scales, zeros
        print('CALIBRATED', arm, len(coverage), round(perf_counter() - tick, 1), flush=True)
    assert set(coverage) == set(reader.names)
    save(ROOT / 'quantization' / f'{arm}.json', {'status': 'PASS', 'revision': REVISION,
         'arm': arm, 'group': GROUP, 'activation': 'BF16', 'calibration_ids': ids, 'layers': coverage,
         'shapes': {str(k): v for k, v in measured.items()},
         'calibration_seconds': perf_counter() - tick, 'peak_gpu_bytes': torch.cuda.max_memory_allocated()})
    verify_scoring(reader)


def rank_summary(scores):
    n = sum(len(row['top_semantic']) != 1 for row in scores)
    pair_ties = sum(sum(z[i] == z[j] for i in range(4) for j in range(i+1, 4))
                    for row in scores for z in [row['semantic_logits']])
    return {'top_tie_images': n, 'candidate_pair_ties': pair_ties}


def qualify(reader, arm, lock, load_seconds):
    tick = perf_counter()
    controls = {}
    for panel, rows in lock['controls'].items():
        predictions = gpu.records(reader, MODEL, arm, 'engineering', panel, rows, role='lookup')
        controls[panel] = score_control(predictions, verify_control(rows))['R']
    [(panel, rows)] = lock['engineering'].items()
    first = gpu.records(reader, MODEL, arm, 'engineering', panel, rows, role='engineering', validate=True)
    second = gpu.records(reader, MODEL, arm, 'engineering_repeat', panel, rows, role='score')
    assert all(x['pixel_tensor_shape'][0] > 0 for x in first + second)
    pairs = list(zip(first, second))
    repeated = sum(all(a[k] == b[k] for k in REPLAY_FIELDS) for a, b in pairs)
    archived_exact, archived_delta = None, None
    historical_folder = V69 / 'scores/qualification' / MODEL / arm
    historical = historical_folder / f'{panel}_00000.json'
    if historical.is_file():
        old = read(historical)['rows']
        assert [(r['sample_id'], r['tokens'], r['letter_map'], r['pixel_tensor_shape']) for r in old] == [
            (r['sample_id'], r['tokens'], r['letter_map'], r['pixel_tensor_shape']) for r in first]
        archived_exact = sum(all(a[k] == b[k] for k in REPLAY_FIELDS) for a, b in zip(first, old))
        archived_delta = max(abs(x-y) for a, b in zip(first, old)
                             for x, y in zip(a['semantic_logits'], b['semantic_logits']))
    passed = all(x['correct'] >= lock['control_min_correct'] for x in controls.values()) and repeated == 32
    assert first[0]['prefetch_direct_replay_exact'] and all(r['scored_repeats'] == 2 for r in first[:4])
    if arm == 'BF16':
        passed &= archived_exact == 32
    receipt = {'status': 'PASS' if passed else 'HOLD_QUALIFICATION', 'arm': arm, 'revision': REVISION,
               'scoring_path': lock['scoring_path'], 'batch': 1, 'controls': controls,
               'engineering_exact_repeat': repeated, 'natural_images': len(first),
               'archived_natural_scores_exact': archived_exact, 'archived_max_absolute_logit_delta': archived_delta,
               'engineering_forwards': 101, 'scoring_seconds': perf_counter() - tick,
               'setup_seconds': load_seconds, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
               **rank_summary(first)}
    save(ROOT / 'qualification' / f'{arm}.json', receipt)
    print('QUAL', arm, receipt['status'], [r['correct'] for r in controls.values()], repeated, flush=True)


def target(reader, arm, lock, started):
    assert read(ROOT / 'GATE.json')['status'] == 'ALL_FIVE_PASS'
    assert not (ROOT / 'TARGET_KEYS.json').is_file()
    frames = lock['targets']
    seconds = 0
    for offset in range(0, len(frames), 32):
        gpu.records(reader, MODEL, arm, 'target', lock['panel'], frames[offset:offset+32], offset)
        seconds += read(gpu.path_for('target', MODEL, arm, lock['panel'], offset))['seconds']
    save(ROOT / 'runtime' / f'{arm}.json', {'arm': arm, 'target_forwards': len(frames), 'batch': 1,
         'score_seconds': seconds, 'total_seconds': perf_counter() - started,
         'peak_gpu_bytes': torch.cuda.max_memory_allocated()})


@torch.inference_mode()
def run(stage, arm):
    lock = read(ROOT / 'LOCK.json')
    if stage == 'target':
        assert read(ROOT / 'GATE.json')['status'] == 'ALL_FIVE_PASS'
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    gpu.ROOT = ROOT
    started = perf_counter()
    reader = open_reader(lock)
    if arm != 'BF16':
        if stage == 'engineering' and arm.endswith('8') and not (ROOT / 'quantization' / f'{arm}.json').is_file():
            build8(reader, arm, lock)
            torch.cuda.reset_peak_memory_stats()
        else:
            restore(reader, arm, lock)
    if stage == 'engineering':
        qualify(reader, arm, lock, perf_counter() - started)
    else:
        target(reader, arm, lock, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('engineering', 'target'))
    parser.add_argument('arm', choices=ARMS)
    args = parser.parse_args()
    run(args.stage, args.arm)
