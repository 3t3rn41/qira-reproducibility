"""Symmetric group-128 quantization and independent Marlin packed-tile decoding."""
import json
from functools import lru_cache

import torch
from torch.nn import functional as F


GROUP = 128


def quantize(weight, bits):
    n, k = weight.shape
    padded = F.pad(weight.float(), (0, -k % GROUP, 0, -n % 64))
    limit = 2 ** (bits - 1) - 1
    blocks = padded.reshape(padded.shape[0], -1, GROUP)
    scale = blocks.abs().amax(dim=2) / limit
    safe = torch.where(scale == 0, 1., scale)
    code = (blocks / safe[..., None]).round().clamp(-limit, limit).to(torch.int16)
    return code.reshape_as(padded).T.contiguous(), scale.T.to(torch.bfloat16).contiguous()


def pack_words(codes, bits):
    words = torch.zeros(codes.shape[:-1], device=codes.device, dtype=torch.int32)
    for i, column in enumerate(codes.unbind(dim=-1)):
        words.bitwise_or_(column.to(torch.int32) << (i * bits))
    return words


def unpack_words(words, bits):
    mask = (1 << bits) - 1
    return torch.stack([((words >> i) & mask).to(torch.int16) for i in range(0, 32, bits)], dim=-1)


def pack_gptq(signed_codes, bits):
    k, n = signed_codes.shape
    lanes = 32 // bits
    offset = 1 << (bits - 1)
    block = (signed_codes + offset).reshape(k // lanes, lanes, n).transpose(1, 2)
    return pack_words(block, bits)


@lru_cache(maxsize=None)
def tile_order(bits, device):
    # The stream iterates lane, warp, then the packed values belonging to that lane.
    rows = (0, 1, 8, 9)
    order = (0, 2, 4, 6, 1, 3, 5, 7) if bits == 4 else (0, 2, 1, 3, 4, 6, 5, 7)
    indices = []
    for lane in range(32):
        for warp in range(4):
            start_r, c = (lane % 4) * 2, warp * 16 + lane // 4
            slots = [(start_r + r) * 64 + c + dc for dc in (0, 8) for r in rows]
            indices.extend(slots[i] for i in order)
    assert len(set(indices)) == 1024
    return torch.tensor(indices, device=device)


def decode_marlin(packed, bits, k, n):
    inverse = tile_order(bits, packed.device).argsort()
    values = unpack_words(packed, bits).view(k // 16, n // 64, 1024).index_select(-1, inverse)
    return values.reshape(k // 16, n // 64, 16, 64).transpose(1, 2).reshape(k, n) - (1 << (bits-1))


@lru_cache(maxsize=None)
def scale_order(grouped, device):
    if grouped:
        order = [i + j * 8 for i in range(8) for j in range(8)]
    else:
        order = [2*i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    return torch.tensor(order, device=device)


def reorder(values, grouped, inverse=False):
    order = scale_order(grouped, values.device)
    if inverse:
        order = order.argsort()
    return values.reshape(-1, len(order)).index_select(-1, order).reshape_as(values).contiguous()


def reconstructed(codes, scales, n, k):
    dequant = codes.reshape(-1, GROUP, codes.shape[1]).float() * scales[:, None, :].float()
    return dequant.reshape_as(codes)[:k, :n].T.to(torch.bfloat16).contiguous()


def cpu_check():
    rng = torch.Generator().manual_seed(2026112055)
    receipts = {}
    for bits in (4, 8):
        limit = 2**(bits-1)-1
        weight = torch.randn(89, 145, generator=rng).to(torch.bfloat16)
        weight[0, :128] = 0
        weight[1, :128] = 0
        weight[1, :4] = torch.tensor([limit, -limit, 2.5, -3.5])
        codes, scales = quantize(weight, bits)
        assert codes[0, 0] == codes[128:, 90:].count_nonzero() == 0
        assert scales[0, 0] == 0
        assert codes[:4, 1].tolist() == [limit, -limit, 2, -4]
        assert not codes[weight.shape[1]:].count_nonzero()
        offset = 1 << (bits-1)
        ordinary = pack_gptq(codes, bits)
        ordinary_back = unpack_words(ordinary, bits).transpose(1, 2).reshape_as(codes) - offset
        assert torch.equal(codes, ordinary_back)
        k, n = codes.shape
        tiles = codes.reshape(k//16,16,n//64,64).transpose(1,2).reshape(k//16,n//64,1024)
        values = (tiles.index_select(-1, tile_order(bits,codes.device)) + offset).reshape(k//16,n//64,-1,32//bits)
        layout = pack_words(values,bits)
        assert torch.equal(codes, decode_marlin(layout,bits,k,n))
        assert torch.equal(scales, reorder(reorder(scales, True), True, inverse=True))
        bias = torch.randn(n,generator=rng).to(torch.bfloat16)
        assert torch.equal(bias, reorder(reorder(bias,False),False,inverse=True))
        assert reconstructed(codes,scales,*weight.shape).shape == weight.shape
        receipts[f'W{bits}'] = {'codes': k*n, 'tail_input_positions': (k-weight.shape[1])*n,
                               'output_padding': (n-weight.shape[0])*k, 'round_trip_exact': True}
    return {"status":"PASS", "group_size":GROUP, "storage_scale":"BF16", "paths":receipts}


if __name__ == '__main__':
    print(json.dumps(cpu_check(),ensure_ascii=False))
