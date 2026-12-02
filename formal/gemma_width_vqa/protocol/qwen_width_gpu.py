"""Qualify and score matched GPTQ and AWQ bit widths on the frozen v6.4 inputs."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from qira_v6_formats import GROUP, affine_rebuild, gptq, replay
from qira_v62_interface_gate import stage_reader
from qira_v64_gpu import records
from qira_v64_native import PackedW4, acquire, check
from qira_v64_roles import OLD, ROOT as V64, SOURCES, V63, get_roster
from qira_v63_roles import read, save

ROOT = Path('formal/qwen_same_method')
SCRATCH = Path('/dev/shm/qwen_same_method_20261122')
METHODS = ('GPTQ', 'AWQ')
MATCH = ('sample_id', 'view', 'tokens', 'letter_map', 'printed_logits', 'semantic_logits',
         'top_semantic', 'quantized_layers_called')


@triton.jit(do_not_specialize=['M'])
def packed_matmul(A, Q, S, Z, B, C, M, N: tl.constexpr, K: tl.constexpr,
                  WORDS: tl.constexpr, GROUPS: tl.constexpr, BITS: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    per_word: tl.constexpr = 32 // BITS
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    elements = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + elements
        x = tl.load(A + rm[:, None] * K + k[None, :], (rm[:, None] < M) & (k[None, :] < K), 0)
        mask = (k[:, None] < K) & (rn[None, :] < N)
        word = tl.load(Q + rn[None, :] * WORDS + k[:, None] // per_word, mask, 0)
        q = (word >> ((k[:, None] % per_word) * BITS)) & ((1 << BITS) - 1)
        scale = tl.load(S + rn[None, :] * GROUPS + k[:, None] // 128, mask, 0)
        zero = tl.load(Z + rn[None, :] * GROUPS + k[:, None] // 128, mask, 0)
        w = ((q - zero).to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(x, w, acc)
    bias = tl.load(B + rn, rn < N, 0).to(tl.float32)
    tl.store(C + rm[:, None] * N + rn[None, :], acc + bias[None, :], (rm[:, None] < M) & (rn[None, :] < N))


def unpack(layer, padded=False):
    per_word = 32 // layer.bits
    width = layer.packed.shape[1] * per_word if padded else layer.in_features
    k = torch.arange(width, device=layer.packed.device)
    return ((layer.packed[:, k // per_word] >> ((k % per_word) * layer.bits)) &
            ((1 << layer.bits) - 1)).to(torch.int16)


class PackedWidth(PackedW4):
    def __init__(self, codes, scales, zeros, factor, bias, bits):
        nn.Module.__init__(self)
        self.bits = bits
        self.out_features, self.in_features = codes.shape
        per_word = 32 // bits
        padded = F.pad(codes.to(torch.int32), (0, -self.in_features % per_word))
        padded[:, self.in_features:] = zeros[:, -1:]
        shifts = torch.arange(per_word, device=codes.device, dtype=torch.int32) * bits
        packed = (padded.view(self.out_features, -1, per_word) << shifts).sum(2, dtype=torch.int32)
        self.register_buffer('packed', packed.contiguous())
        self.register_buffer('scales', scales.contiguous())
        self.register_buffer('zeros', zeros.contiguous())
        self.register_buffer('factor', factor)
        self.register_buffer('bias', bias.clone() if bias is not None else torch.zeros(
            self.out_features, device=codes.device, dtype=torch.bfloat16))
        assert torch.equal(unpack(self, padded=True), padded)

    def forward(self, x):
        assert x.dtype == torch.bfloat16 and x.is_cuda
        scaled = self.scaled(x)
        m, k = scaled.shape
        n = self.out_features
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        packed_matmul[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
            scaled, self.packed, self.scales, self.zeros, self.bias, out, m, n, k,
            self.packed.shape[1], self.scales.shape[1], self.bits, 32, 64, 32, num_warps=4)
        return out.reshape(*x.shape[:-1], n)


class DenseFromCodes(PackedW4):
    def __init__(self, packed):
        nn.Module.__init__(self)
        self.in_features = packed.in_features
        self.register_buffer('factor', packed.factor)
        self.register_buffer('bias', packed.bias)
        groups = torch.arange(self.in_features, device=packed.packed.device) // GROUP
        value = ((unpack(packed) - packed.zeros[:, groups]).float() * packed.scales[:, groups].float())
        self.register_buffer('weight', value.bfloat16().contiguous())

    def forward(self, x):
        y = F.linear(self.scaled(x), self.weight, self.bias)
        return y.reshape(*x.shape[:-1], y.shape[-1])


def affine8(weight):
    n, k = weight.shape
    block = F.pad(weight, (0, -k % GROUP)).reshape(n, -1, GROUP)
    lo = block.amin(2).clamp_max(0)
    hi = block.amax(2).clamp_min(0)
    delta = ((hi - lo) / 255).bfloat16()
    step = torch.where(delta.float() > 0, delta.float(), 1)
    zero = (-lo / step).round().clamp(0, 255).to(torch.int16)
    codes = (block / step[..., None]).round().add(zero[..., None]).clamp(0, 255).to(torch.int16).flatten(1)
    codes[:, k:] = zero[:, -1:]
    return codes, delta, zero


def search_awq8(weight, activations, token_mean):
    target = F.linear(activations, weight).float()
    costs, factors = [], []
    for index in range(20):
        factor = token_mean.pow(index / 20).clamp_min(1e-4)
        factor = (factor / (factor.min() * factor.max()).sqrt()).bfloat16()
        rebuilt = affine_rebuild(*affine8(weight.float() * factor.float()), weight.shape[1])
        predicted = F.linear((activations.float() / factor.float()).bfloat16(), rebuilt).float()
        costs.append(float((predicted - target).square().mean()))
        factors.append(factor)
    best = min(range(len(costs)), key=costs.__getitem__)
    return factors[best], best / 20, costs


def settings():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()


def calibration_rows():
    rows = []
    for source in ('vqa_v2', 'vizwiz', 'ai2d', 'chartqa'):
        entries = read(OLD / 'rosters' / f'{source}_common_calibration.json')['rows']
        assert len(entries) == 40
        rows.extend(entries)
    return rows


def freeze():
    old_lock = read(V64 / 'FORMAL_LOCK.json')
    panels, all_rows = {}, []
    for source in SOURCES:
        panel = old_lock['branches']['E2'][source]['panel']
        old = old_lock['predictions'][panel]['qwen8']
        ids = old['BF16']
        assert len(ids) == len(set(ids)) == 256 and ids == old['GPTQ4'] == old['AWQ4']
        index = {row['sample_id']: row for row in get_roster(panel)}
        target_rows = [index[item] for item in ids]
        assert len({row['image_group_id'] for row in target_rows}) == 256
        old_engineering = get_roster(f'{source}_common_engineering')
        assert len(old_engineering) == 32
        assert not set(ids).intersection(row['sample_id'] for row in old_engineering)
        panels[source] = {'panel': panel, 'target': target_rows, 'engineering': old_engineering}
        all_rows.extend(target_rows + old_engineering)
    calibration = calibration_rows()
    ids = [row['sample_id'] for row in calibration]
    revision = read(Path('formal/rank_v6/models/qwen8.json'))['revision']
    for method in METHODS:
        prior = read(V64 / 'native' / (method + '4') / 'PACKED_QUALIFICATION.json')
        assert prior['revision'] == revision and len(prior['layers']) == 252
        assert prior['calibration_ids'] == ids
    all_rows.extend(calibration)
    missing = sorted({row['image'] for row in all_rows if not Path(row['image']).is_file()})
    save(ROOT / 'INPUT_QA.json', {'rows': len(all_rows), 'missing_count': len(missing), 'missing': missing})
    assert not missing, missing[:10]
    lock = {'instance': '4560409840-3691e9d8', 'revision': revision, 'group': GROUP, 'activation_dtype': 'BF16',
            'calibration': calibration, 'sources': panels, 'target_rows': 1024, 'engineering_rows': 128,
            'score_batch': 1, 'bootstrap_reps': 10000, 'bootstrap_seed': 2026112208,
            'bootstrap_unit': 'whole image stratified by source with validity and all arm scores',
            'percentiles': [0.0125, 0.9875], 'tie_tolerance': 0.0,
            'endpoint': 'unweighted mean of four source means of image-wise W4 minus W8 strict inversion rates',
            'pair_rule': 'exclude the reference answer and shared unique top; remove BF16 ties; count quantized ties separately'}
    path = ROOT / 'LOCK.json'
    if path.is_file():
        assert read(path) == lock
    else:
        save(path, lock)
    print('FROZEN', lock['target_rows'], len(calibration), revision, flush=True)


def replace(reader, name, layer):
    parent, leaf = name.rsplit('.', 1)
    setattr(reader.model.get_submodule(parent), leaf, layer)


def count_layers(reader, coverage, arm):
    assert set(coverage) == set(reader.names)
    reader.runtime, reader.arm = coverage, arm
    for name in reader.names:
        def count(_, _x, _y, key=name):
            reader.counts[key] += 1
        reader.model.get_submodule(name).register_forward_hook(count)


@torch.inference_mode()
def build8(method):
    lock = read(ROOT / 'LOCK.json')
    settings()
    tick = perf_counter()
    arm = method + '8'
    reader, revision, _ = stage_reader('qwen8', 'BF16', False)
    assert revision == lock['revision']
    blocks = defaultdict(list)
    for name in reader.names:
        block, sublayer, leaf = name.rsplit('.', 2)
        blocks[block].append(f'{sublayer}.{leaf}')
    assert len(blocks) == 36 and len(reader.names) == 252
    early = list(blocks)[:1 + len(reader.model.config.vision_config.deepstack_visual_indexes)]
    folder = SCRATCH / arm
    folder.mkdir(parents=True, exist_ok=True)
    ids, captured = acquire(reader, early)
    assert ids == [row['sample_id'] for row in lock['calibration']]
    gen = torch.Generator(device='cuda').manual_seed(63405)
    coverage, shapes = {}, {}
    inputs = None
    for block, projections in blocks.items():
        if block in captured:
            inputs = captured.pop(block)
        stats = {'_names': projections}
        later, calls, samples = replay(reader.model.get_submodule(block), inputs, stats, method + '4')
        payload = {}
        for projection in projections:
            name = f'{block}.{projection}'
            old = reader.model.get_submodule(name)
            factor = None
            if method == 'AWQ':
                sums, n_tokens, measured = stats[calls[projection]]
                factor, ratio, costs = search_awq8(old.weight, torch.cat(measured), sums / n_tokens)
                codes, scales, zeros = affine8(old.weight.float() * factor.float())
                codes = codes[:, :old.in_features]
                params = {'scale_ratio': ratio, 'local_scale_search_costs': costs}
            else:
                hessian, n_tokens = stats[calls[projection]]
                try:
                    codes, scales, damp = gptq(old.weight, hessian.clone().mul_(2 / n_tokens), 8)
                    solver = 'cuda'
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    codes, scales, damp = gptq(old.weight, hessian.cpu().mul_(2 / n_tokens), 8)
                    solver = 'cpu'
                zeros = torch.full_like(scales, 128, dtype=torch.int16)
                params = {'damping': damp, 'solver': solver}
            layer = PackedWidth(codes, scales, zeros, factor, old.bias, 8)
            assert torch.isfinite(scales).all() and bool((scales >= 0).all())
            dims = (*old.weight.shape, old.bias is not None)
            if dims not in shapes:
                shapes[dims] = check(layer, codes, samples[calls[projection]], gen)
            replace(reader, name, layer)
            coverage[name] = {'shape': list(old.weight.shape), 'group': GROUP, 'bits': 8,
                              'scale_dtype': str(scales.dtype), 'scale_range': [float(scales.min()), float(scales.max())],
                              'zero_range': [int(zeros.min()), int(zeros.max())], 'integer_unpack_exact': True,
                              'bytes': sum(x.numel() * x.element_size() for x in layer.buffers()), **params}
            for field, tensor in layer.named_buffers():
                payload[f'{projection}:{field}'] = tensor.detach().cpu().contiguous()
        temp = folder / (block + '.part')
        save_file(payload, temp)
        temp.replace(folder / (block + '.safetensors'))
        inputs = later
        print('CALIBRATED', arm, len(coverage), round(perf_counter() - tick, 1), flush=True)
    assert set(coverage) == set(reader.names)
    save(ROOT / 'quantization' / f'{arm}.json', {
        'arm': arm, 'revision': revision, 'calibration_ids': ids, 'status': 'PASS',
        'layers': coverage, 'blocks': blocks, 'shapes': {str(k): v for k, v in shapes.items()},
        'fit_seconds': perf_counter() - tick, 'peak_gpu_bytes': torch.cuda.max_memory_allocated()})


@torch.inference_mode()
def load_arm(arm, path):
    lock = read(ROOT / 'LOCK.json')
    reader, revision, _ = stage_reader('qwen8', 'BF16', False)
    assert revision == lock['revision']
    if arm == 'BF16':
        return reader
    if arm.endswith('4'):
        base = V64 / 'native' / arm
        qualification = read(base / 'PACKED_QUALIFICATION.json')
        stored = read(base / 'PACKED_STORAGE.json')
        blocks = {block: spec['projections'] for block, spec in stored['blocks'].items()}
        folder = base / 'packed'
    else:
        qualification = read(ROOT / 'quantization' / f'{arm}.json')
        blocks, folder = qualification['blocks'], SCRATCH / arm
    assert revision == qualification['revision']
    for block, projections in blocks.items():
        blob = load_file(folder / (block + '.safetensors'), device='cuda')
        for projection in projections:
            name = f'{block}.{projection}'
            packed = PackedWidth.__new__(PackedWidth)
            nn.Module.__init__(packed)
            packed.bits = int(arm[-1])
            packed.out_features, packed.in_features = qualification['layers'][name]['shape']
            for key in ('packed', 'scales', 'zeros', 'factor', 'bias'):
                packed.register_buffer(key, blob.get(f'{projection}:{key}'))
            assert packed.scales.shape == packed.zeros.shape
            replace(reader, name, DenseFromCodes(packed) if path == 'dense' else packed)
    count_layers(reader, qualification['layers'], arm)
    return reader


def run_scores(arm, path, stage):
    import qira_v64_gpu
    qira_v64_gpu.ROOT = ROOT / path
    settings()
    lock = read(ROOT / 'LOCK.json')
    if stage == 'target':
        route = read(ROOT / 'ROUTE.json')
        assert path == route['path'] and arm in route['target_arms']
    tick = perf_counter()
    reader = load_arm(arm, path)
    results = {}
    for source, spec in lock['sources'].items():
        prior = None
        if stage == 'engineering':
            name, rows = f'{source}_common_engineering', spec[stage]
            if arm == 'BF16':
                prior = read(V63 / 'scores/qualification/qwen8/BF16' / f'{name}.json')['rows']
            elif arm.endswith('4'):
                prior = read(V64 / 'native' / arm / f'REPLAY_{source}.json')['rows']
        else:
            name, rows = spec['panel'], spec['target']
        actual = []
        for offset in range(0, len(rows), 32):
            actual.extend(records(reader, 'qwen8', arm, stage, name, rows[offset:offset+32], offset,
                                  validate=(stage == 'engineering')))
        assert len(actual) == len(rows)
        if prior is not None:
            assert 0 < len(prior) <= len(actual)
            index = {(a['sample_id'], a['view']): a for a in actual}
            exact = sum(all(p[k] == index[p['sample_id'], p['view']][k] for k in MATCH) for p in prior)
            results[source] = {'exact': exact, 'archival_rows': len(prior), 'rows': len(rows)}
        else:
            results[source] = {'rows': len(rows)}
    save(ROOT / path / 'receipts' / f'{stage}_{arm}.json', {'stage': stage, 'arm': arm, 'path': path,
         'sources': results, 'seconds': perf_counter() - tick, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
         'score_batch': 1, 'forwards': sum(v['rows'] + (stage == 'engineering') for v in results.values())})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('freeze', 'build', 'score'))
    parser.add_argument('options', nargs='*')
    args = parser.parse_args()
    if args.task == 'freeze':
        freeze()
    elif args.task == 'build':
        build8(*args.options)
    else:
        run_scores(*args.options)


if __name__ == '__main__':
    main()
