"""Recheck each native RTN shape with live VLM activations and decoded weights."""
import argparse
from collections import defaultdict

import torch
from torch.nn.functional import linear

from qira_v55_codec import GROUP, decode_marlin, reconstructed, reorder
from qira_v62_interface_gate import stage_reader
from qira_v63_gpu import roster
from qira_v63_roles import ROOT, save


@torch.inference_mode()
def bridge(model, arm):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine, revision, layers = stage_reader(model, arm, False)
    shapes = {}
    activations = defaultdict(list)
    for name in layers:
        layer = engine.model.get_submodule(name)
        shapes.setdefault((layer.out_features, layer.in_features, layer.bias is not None), name)

    def capture(name, batch):
        sample = batch[0].detach().flatten(0, -2)
        take = torch.linspace(0, len(sample)-1, min(33, len(sample)), device=sample.device).long()
        activations[name].append(sample.index_select(0, take))

    hooks = [engine.model.get_submodule(name).register_forward_pre_hook(lambda m, a, n=name: capture(n, a))
             for name in shapes.values()]
    rows = roster('textvqa_common_engineering')[:4]
    try:
        for row in rows:
            result = engine.score(row, 'R', engine.prepare(row, 'R'))
            assert result['quantized_layers_called'] == len(layers)
    finally:
        for handle in hooks:
            handle.remove()
    tested = {}
    for shape, name in shapes.items():
        n, k, _ = shape
        layer = engine.model.get_submodule(name)
        codes = decode_marlin(layer.qweight, layer.bits, layer.padded_k, layer.padded_n)
        scales = reorder(layer.scale, layer.padded_k > GROUP, inverse=True)
        weight = reconstructed(codes, scales, n, k)
        bias = None if layer.bias is None else reorder(layer.bias, False, inverse=True)[:n]
        errors = []
        assert len(activations[name]) == len(rows)
        for x in activations[name]:
            expected = linear(x, weight, bias).float()
            actual = layer(x).float()
            denom = expected.norm()
            errors.append(float((expected-actual).norm()/denom if denom else (expected-actual).abs().max()))
        zero = torch.zeros(2, k, device='cuda', dtype=torch.bfloat16)
        output = layer(zero)
        target = torch.zeros_like(output) if bias is None else bias.expand_as(output)
        assert max(errors) <= .02 and torch.equal(output, target), (model, arm, name, errors)
        tested[name] = {'shape': shape, 'four_real_activation_errors': errors, 'zero_bias_exact': True}
    save(ROOT/'rtn_bridge'/model/f'{arm}.json', {'status': 'PASS_LIVE_ACTIVATIONS', 'revision': revision,
          'model': model, 'arm': arm, 'layers_called_per_image': len(layers), 'representative_shapes': tested,
          'development_ids': [r['sample_id'] for r in rows]})
    print('RTN_LIVE_BRIDGE', model, arm, len(shapes), max(max(v['four_real_activation_errors']) for v in tested.values()), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=('qwen8', 'phi'))
    p.add_argument('arm', choices=('RTN4', 'RTN8'))
    a = p.parse_args()
    bridge(a.model, a.arm)
