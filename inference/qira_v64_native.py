"""Calibrate the registered full Qwen W4 projections using real packed operators."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from qira_v6_formats import Captured, GROUP, affine4, awq_scale, gptq, kernel_trace, move, replay
from qira_v62_interface_gate import scored_cell, stage_reader
from qira_v62_packed_probe import forward, pack_unsigned
from qira_v63_gpu import roster, score_control
from qira_v63_roles import OLD, read, save
from qira_v64_roles import ROOT, V63, SOURCES
from safetensors.torch import load_file, save_file


class PackedW4(nn.Module):
    def __init__(self, codes, scales, zeros, factor, bias):
        super().__init__()
        self.out_features, self.in_features = codes.shape
        padded = F.pad(codes.to(torch.int32), (0, -self.in_features % 8))
        if padded.shape[1] > self.in_features:
            padded[:, self.in_features:] = zeros[:, -1:]
        packed = pack_unsigned(padded)
        positions = torch.arange(padded.shape[1], device=padded.device)
        observed = (packed[:, positions//8] >> ((positions % 8)*4)) & 15
        assert torch.equal(observed, padded)
        assert scales.shape == zeros.shape == (self.out_features, (self.in_features+GROUP-1)//GROUP)
        self.register_buffer('packed', packed)
        self.register_buffer('scales', scales.contiguous())
        self.register_buffer('zeros', zeros.contiguous())
        self.register_buffer('factor', factor)
        self.register_buffer('bias', bias.clone() if bias is not None else torch.zeros(
            self.out_features, device=codes.device, dtype=torch.bfloat16))

    def forward(self, x):
        assert x.dtype == torch.bfloat16 and x.is_cuda
        scaled = self.scaled(x)
        output = forward(scaled, self.packed, self.scales, self.zeros, self.bias)
        return output.reshape(*x.shape[:-1], self.out_features)

    def scaled(self, x):
        x = x.reshape(-1, self.in_features)
        return x.contiguous() if self.factor is None else (x.float()/self.factor.float()).to(x.dtype).contiguous()


def acquire(reader, early):
    batches = {name: [] for name in early}

    def capture(name, args, kwargs):
        batches[name].append((move(args, 'cpu'), move(kwargs, 'cpu')))
        if name == early[-1]:
            raise Captured()

    hooks = [reader.model.get_submodule(name).register_forward_pre_hook(
        lambda _, args, kw, name=name: capture(name, args, kw), with_kwargs=True) for name in early]
    ids = []
    try:
        for source in ('vqa_v2', 'vizwiz', 'ai2d', 'chartqa'):
            rows = read(OLD/'rosters'/f'{source}_common_calibration.json')['rows']
            assert len(rows) == 40
            for row in rows:
                assert Path(row['image']).is_file()
                batch, _ = reader.on_device(reader.prepare(row, 'R'))
                try:
                    reader.forward(batch)
                except Captured:
                    ids.append(row['sample_id'])
                else:
                    raise RuntimeError('Required decoder block was not reached')
    finally:
        for hook in hooks:
            hook.remove()
    assert len(set(ids)) == 160 and all(len(v) == 160 for v in batches.values())
    return ids, batches


def check(layer, codes, sample, gen):
    axes = torch.arange(layer.in_features, device=codes.device)
    z = layer.zeros.index_select(1, axes//GROUP)
    scales = layer.scales.index_select(1, axes//GROUP)
    weight = ((codes.to(torch.int16)-z).float()*scales.float()).bfloat16()
    error = {}
    for tag, activation in [('real_decoder_input', sample), *[(f'synthetic_{n}', torch.randn(
            (n, layer.in_features), device=codes.device, dtype=torch.bfloat16, generator=gen)) for n in (1, 16, 33, 257)]]:
        expect = F.linear(layer.scaled(activation), weight, layer.bias).float()
        predicted = layer(activation).float()
        denominator = expect.norm()
        error[tag] = float((predicted-expect).norm()/denominator if denominator else (predicted-expect).abs().max())
    test = torch.zeros((2, layer.in_features), device=codes.device, dtype=torch.bfloat16)
    bias_ok = torch.equal(layer(test), layer.bias.expand(2, -1))
    assert bias_ok and max(error.values()) <= .02, (bias_ok, error)
    return {'relative_error': error, 'exact_zero_input_bias': bias_ok, 'kernels': kernel_trace(layer, sample)}


@torch.inference_mode()
def build(arm):
    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    dest = ROOT/'native'/arm
    tick = perf_counter()
    reader, revision, _ = stage_reader('qwen8', 'BF16', False)
    names = list(reader.names)
    blocks = defaultdict(list)
    for name in names:
        pieces = name.split('.')
        split = pieces.index('layers')+2
        blocks['.'.join(pieces[:split])].append('.'.join(pieces[split:]))
    early = list(blocks)[:1+len(reader.model.config.vision_config.deepstack_visual_indexes)]
    ids, captured = acquire(reader, early)
    gen = torch.Generator(device='cuda').manual_seed(63405)
    coverage, shapes = {}, {}
    inputs = None
    for block, projections in blocks.items():
        if block in captured:
            inputs = captured.pop(block)
        stats = {'_names': projections}
        later, calls, samples = replay(reader.model.get_submodule(block), inputs, stats, arm)
        for item in projections:
            name = f'{block}.{item}'
            old = reader.model.get_submodule(name)
            dims = (*old.weight.shape, old.bias is not None)
            factor = None
            if arm == 'AWQ4':
                sums, count, tokens = stats[calls[item]]
                factor, ratio, costs = awq_scale(old.weight, torch.cat(tokens), sums/count)
                codes, scales, zeros = affine4(old.weight.float()*factor.float())
                params = {'scale_ratio': ratio, 'local_scale_search_costs': costs}
                codes = codes[:, :old.in_features]
            else:
                h, count = stats[calls[item]]
                try:
                    codes, scales, damp = gptq(old.weight, h.clone().mul_(2/count), 4)
                    solver = 'cuda'
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    codes, scales, damp = gptq(old.weight, h.cpu().mul_(2/count), 4)
                    solver = 'cpu'
                zeros = torch.full_like(scales, 8, dtype=torch.int16)
                params = {'damping': damp, 'solver': solver}
            layer = PackedW4(codes, scales, zeros, factor, old.bias)
            assert not list(layer.parameters()) and not any(x.shape == old.weight.shape for x in layer.buffers())
            if dims not in shapes:
                shapes[dims] = check(layer, codes, samples[calls[item]], gen)
            parent, leaf = name.rsplit('.', 1)
            setattr(reader.model.get_submodule(parent), leaf, layer)
            coverage[name] = {'shape': list(old.weight.shape), 'group': GROUP, 'zero_point_min': int(zeros.min()),
                              'zero_point_max': int(zeros.max()), 'integer_unpack_exact': True,
                              'bytes': sum(x.numel()*x.element_size() for x in layer.buffers()), **params}
            del codes, scales, zeros, old
        inputs = later
        print('V63_NATIVE_BLOCK', arm, block, len(coverage), flush=True)
    assert set(coverage) == set(names)
    def add_counter(name):
        def count(_, _x, _y):
            reader.counts[name] += 1
        return count

    reader.runtime = coverage
    reader.arm = arm
    for name in names:
        reader.model.get_submodule(name).register_forward_hook(add_counter(name))
    save(dest/'PACKED_QUALIFICATION.json', {'status': 'PACKED_ALL_TARGET_LAYERS', 'arm': arm, 'calibration_ids': ids,
          'revision': revision, 'layers': coverage, 'shapes': {str(k): v for k, v in shapes.items()},
          'maximum_gpu_bytes': torch.cuda.max_memory_allocated(), 'fit_seconds': perf_counter()-tick})
    compare_old(reader, arm)
    persisted = {}
    folder = dest/'packed'
    folder.mkdir(exist_ok=True)
    for block, names_in_block in blocks.items():
        values = {}
        for leaf in names_in_block:
            name = block+'.'+leaf
            layer = reader.model.get_submodule(name)
            for field, tensor in layer.named_buffers():
                values[f'{leaf}:{field}'] = tensor.detach().cpu().contiguous()
        tmp = folder/(block+'.part')
        save_file(values, tmp)
        final = folder/(block+'.safetensors')
        tmp.replace(final)
        persisted[block] = {'bytes': final.stat().st_size, 'projections': names_in_block}
    save(dest/'PACKED_STORAGE.json', {'status': 'READY', 'blocks': persisted, 'recipe': arm, 'revision': revision})
    return reader


def compare_old(reader, arm):
    fields = ('sample_id', 'view', 'letter_map', 'tokens', 'printed_logits', 'semantic_logits', 'quantized_layers_called')
    result = {}
    for source in SOURCES:
        name = f'{source}_common_engineering'
        prior_file = V63/'native'/arm/f'{name}.json'
        prior = read(prior_file)['rows']
        current, elapsed = scored_cell(reader, roster(name), 'common', 'replay', arm, verify=True)
        match = sum(all(a[k] == b[k] for k in fields) for a, b in zip(current, prior))
        assert len(current) == len(prior) == 32
        result[source] = {'exact': match, 'duration': elapsed, 'forwards': 33}
        save(ROOT/'native'/arm/f'REPLAY_{source}.json', {'rows': current, 'exact': match})
    receipt = {'status': 'PASS' if all(v['exact']==32 for v in result.values()) else 'HOLD_REPLAY', 'sources': result}
    save(ROOT/'native'/arm/'REPLAY.json', receipt)
    print('NATIVE_OLD_REPLAY', arm, receipt['status'], result, flush=True)
    return receipt['status']=='PASS'


@torch.inference_mode()
def restore(arm):
    base = ROOT/'native'/arm
    store = read(base/'PACKED_STORAGE.json')
    prior = read(base/'PACKED_QUALIFICATION.json')
    assert store['status'] == 'READY' and store['revision'] == prior['revision']
    assert read(base/'REPLAY.json')['status'] == 'PASS'
    reader, rev, _ = stage_reader('qwen8', 'BF16', False)
    assert rev == prior['revision']
    for block, spec in store['blocks'].items():
        f = base/'packed'/f'{block}.safetensors'
        assert f.stat().st_size == spec['bytes']
        tensors = load_file(f, device='cuda')
        for leaf in spec['projections']:
            name = block+'.'+leaf
            layer = PackedW4.__new__(PackedW4)
            nn.Module.__init__(layer)
            layer.out_features, layer.in_features = prior['layers'][name]['shape']
            for key in ('packed', 'scales', 'zeros', 'factor', 'bias'):
                layer.register_buffer(key, tensors.get(f'{leaf}:{key}'))
            assert layer.packed is not None and layer.bias is not None
            parent, child = name.rsplit('.', 1)
            setattr(reader.model.get_submodule(parent), child, layer)
    assert set(prior['layers']) == set(reader.names)
    reader.runtime, reader.arm = prior['layers'], arm
    for name in reader.names:
        def count(_, _x, _y, key=name):
            reader.counts[key] += 1
        reader.model.get_submodule(name).register_forward_hook(count)
    return reader
