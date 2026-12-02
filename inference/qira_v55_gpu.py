"""Use the v5.4 multimodal reader with explicitly verified Marlin linears."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from runpy import run_path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import qira_v52_gpu as old
import qira_v54_gpu as v54
from qira_v55_codec import GROUP, cpu_check, decode_marlin, pack_gptq, quantize, reconstructed, reorder
from qira_v52_stats import read, write


ROOT = Path('formal/rank_v55')
P54 = Path('formal/rank_v54')
QUEUES = ('vqa_v1','visual4')
LIVE = ('W4','W8','BF16')
ALL = ('F4','F8','R4','R8',*LIVE)
TOKEN_TILE = 64
STORAGE = {'k_full':True,'atomic':False,'reduce_fp32':True,'zero_point_tensor':False,
           'activation':'BF16','scale':'BF16','group':GROUP,'rounding':'nearest-even',
           'input_group_order':'contiguous','weight_type':{'4':'uint4b8','8':'uint8b128'},
           'gemm_minimum_token_tile':TOKEN_TILE}
old.ROOT = ROOT


@lru_cache(maxsize=None)
def load_marlin_ops(extension):
    """Resolve the operator namespace registered by the staged extension."""
    registered = set(torch._C._dispatch_get_all_op_names())
    torch.ops.load_library(extension)
    available = set(torch._C._dispatch_get_all_op_names())
    namespaces = {
        name.split('::', 1)[0]
        for name in available - registered
        if name.endswith('::gptq_marlin_gemm')
    }
    namespaces.add(Path(extension).stem)
    matches = {
        namespace for namespace in namespaces
        if {f'{namespace}::gptq_marlin_gemm', f'{namespace}::gptq_marlin_repack'} <= available
    }
    if len(matches) != 1:
        raise RuntimeError(f'Expected one Marlin operator namespace from {extension}')
    return getattr(torch.ops, matches.pop())


class Marlin:
    def __init__(self):
        build = read(ROOT/'MARLIN_BUILD.json')
        assert build['status'] == 'BUILT' and build['torch'] == torch.__version__
        self.ops = load_marlin_ops(build['extension'])
        shape = run_path('vllm-0.11.2/vllm/scalar_type.py')['scalar_types']
        self.types = {4:shape.uint4b8.id,8:shape.uint8b128.id}
        self.empty = torch.empty(0, dtype=torch.int32, device='cuda')
        self.workspace = torch.zeros(8*torch.cuda.get_device_properties(0).multi_processor_count,
                                     dtype=torch.int32,device='cuda')

    def pack(self, codes, scales, bits):
        k, n = codes.shape
        storage = self.ops.gptq_marlin_repack(pack_gptq(codes,bits), self.empty, k,n,bits)
        scale = reorder(scales, k>GROUP)
        return storage, scale

    def gemm(self,x,weight,bias,scale,bits,k,n):
        rows=x.shape[0]
        if rows % TOKEN_TILE:
            # The Marlin tail-row dispatch failed the bitwise repeat check.
            x=F.pad(x,(0,0,0,-rows % TOKEN_TILE))
        projected=self.ops.gptq_marlin_gemm(x,None,weight,bias,scale,None,None,None,None,
                       self.workspace,self.types[bits],x.shape[0],n,k,True,False,True,False)
        return projected[:rows]


class PackedLinear(nn.Module):
    def __init__(self, backend, qweight, scale, bias, bits, n, k):
        super().__init__()
        self.backend = backend
        self.bits = bits
        self.in_features, self.out_features = k, n
        self.padded_k, self.padded_n = scale.shape[0]*GROUP, scale.shape[1]
        self.register_buffer('qweight',qweight)
        self.register_buffer('scale',scale)
        self.register_buffer('bias',bias)
        self.calls = 0

    def forward(self, input):
        assert input.dtype == torch.bfloat16 and input.is_cuda and input.shape[-1] == self.in_features
        x = input.reshape(-1, self.in_features).contiguous()
        if self.in_features != self.padded_k:
            x = F.pad(x, (0, self.padded_k-self.in_features))
        y = self.backend.gemm(x,self.qweight,self.bias,self.scale,self.bits,self.padded_k,self.padded_n)
        self.calls += 1
        return y[:,:self.out_features].reshape(*input.shape[:-1],self.out_features)


def bias_pack(bias,n):
    if bias is None:
        return None
    return reorder(F.pad(bias.detach(),(0,n-len(bias))),False)


def micro(layer, dense, bias):
    g = torch.Generator(device='cuda').manual_seed(11347)
    errors = {}
    for m in (1,8,16,33,64,257):
        x = torch.randn(m,layer.in_features,device='cuda',dtype=torch.bfloat16,generator=g)
        ref, native = F.linear(x,dense,bias).float(), layer(x).float()
        denom = torch.linalg.vector_norm(ref)
        err = ((torch.linalg.vector_norm(native-ref) / denom).item() if denom else float(native.abs().max()))
        errors[str(m)] = err
    zeros = torch.zeros(2,layer.in_features,device='cuda',dtype=torch.bfloat16)
    z = layer(zeros)
    expected = torch.zeros_like(z) if bias is None else bias.expand_as(z)
    err_z = float((z-expected).abs().max())
    assert max(errors.values()) <= .02 and err_z == 0., (layer.bits, layer.in_features, layer.out_features, errors, err_z)
    return {'relative_frobenius_by_rows':errors,'zero_input_bias_max_error':err_z}


def implementation(backend, weight, bias, bits):
    assert weight.dtype == torch.bfloat16 and weight.is_cuda
    n,k = weight.shape
    codes,scales = quantize(weight,bits)
    K,N = codes.shape
    packed, packed_scale = backend.pack(codes,scales,bits)
    back = decode_marlin(packed,bits,K,N)
    recovered_scale = reorder(packed_scale,K>GROUP,inverse=True)
    assert torch.equal(codes,back) and torch.equal(scales,recovered_scale)
    packed_bias = bias_pack(bias,N)
    if packed_bias is not None:
        unpermuted = reorder(packed_bias,False,inverse=True)
        assert torch.equal(bias,unpermuted[:n]) and not unpermuted[n:].count_nonzero()
    layer = PackedLinear(backend,packed,packed_scale,packed_bias,bits,n,k)
    report = {'shape':[n,k],'padded_shape':[N,K],'codes_roundtrip':int(codes.numel()),
              'scales_roundtrip':int(scales.numel()),'bias_roundtrip':None if bias is None else len(bias),
              'bits':bits,'packed_weight_bytes':packed.numel()*packed.element_size(),
              'scale_bytes':packed_scale.numel()*packed_scale.element_size(),
              'int_min':int(codes.min()),'int_max':int(codes.max()),'zero_groups':int((scales==0).sum())}
    return layer, back, recovered_scale, report


def tail_test(backend,bits):
    torch.manual_seed(668)
    weight = torch.randn(89,145,device='cuda',dtype=torch.bfloat16)
    weight[0,:128] = 0
    weight[1,:4] = torch.tensor([-1.,1.,-.9,.9],device='cuda') * (2**(bits-1)-1)
    bias = torch.randn(89,device='cuda',dtype=torch.bfloat16)
    layer,back,scale,info = implementation(backend,weight,bias,bits)
    assert back.min()==-(2**(bits-1)-1) and back.max()==2**(bits-1)-1 and scale[0,0]==0
    assert not back[145:,:].count_nonzero() and not back[:,89:].count_nonzero()
    return info | micro(layer,reconstructed(back,scale,*weight.shape),bias)


@torch.inference_mode()
def make_reader(model,path,engineering):
    reader = old.Reader(model,'W'+path[1] if path.startswith('F') else 'BF16')
    expected = read(P54/'scores'/model/'visual4'/'full'/'W4'/'COMPLETE.json')
    assert reader.revision==expected['revision']==old.REVISIONS[model]
    assert reader.modules==expected['matched_modules'] and len(reader.modules)=={'qwen':196,'phi':128}[model]
    reader.native_layers = {}
    if path=='BF16' or path.startswith('F'):
        return reader
    bits = int(path[1:]); backend = Marlin()
    shapes, layers = {}, {}
    for name in reader.modules:
        linear = reader.model.get_submodule(name)
        packed, back, scales, report = implementation(backend,linear.weight,linear.bias,bits)
        layers[name] = report
        if path.startswith('R'):
            linear.weight.copy_(reconstructed(back,scales,*linear.weight.shape))
        else:
            dims = str(report['shape'])+(' biased' if linear.bias is not None else ' biasless')
            if engineering and dims not in shapes:
                shapes[dims] = micro(packed,reconstructed(back,scales,*linear.weight.shape),linear.bias)
            parent, sublayer = name.rsplit('.',1)
            setattr(reader.model.get_submodule(parent),sublayer,packed)
            reader.native_layers[name] = packed
            assert set(dict(packed.named_parameters())) == set() and not hasattr(packed,'weight')
    if engineering:
        write(ROOT/'kernel'/f'{model}_{path}_layouts.json',{'layers':layers,'shape_micros':shapes,
              'tail_zero_extrema_bias':tail_test(backend,bits) if path in LIVE else None,
              'storage':STORAGE,'status':'PASS','revision':reader.revision})
    return reader


def projection(reader,row,data):
    counters = {name:layer.calls for name,layer in reader.native_layers.items()}
    if reader.profile_next:
        reader.profile_next = False
        profile_path = ROOT/'kernel'/f'{reader.key}_{reader.v55_path}_trace.json'
        profile_path.parent.mkdir(parents=True,exist_ok=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            record = v54.project(reader,row,data)
        profile.export_chrome_trace(str(profile_path))
        events = Counter(ev.name for ev in profile.events() if 'marlin' in ev.name.lower())
        assert sum(n for k,n in events.items() if '::gptq_marlin_gemm' in k)==len(counters), events
        assert any('Marlin<' in name or 'marlin::Marlin' in name for name in events), events
        write(profile_path.with_name(profile_path.stem+'_summary.json'),dict(events))
    else:
        record = v54.project(reader,row,data)
    assert all(layer.calls==counters[name]+1 for name,layer in reader.native_layers.items())
    return record | {'marlin_layers_called':len(counters)}


def run(model,path,phase):
    if phase=='formal':
        locked=read(ROOT/'FORMAL_LOCK.json')
        assert path in LIVE and locked['status']=='PASS' and locked['native_storage']==STORAGE
    t0 = perf_counter()
    reader = make_reader(model,path,phase=='engineering')
    reader.v55_path = path
    reader.profile_next = phase=='engineering' and path in ('W4','W8') and not (
        ROOT/'kernel'/f'{model}_{path}_trace_summary.json').exists()
    print('MODEL_LOAD',model,path,round(perf_counter()-t0,2),flush=True)
    for q in QUEUES:
        if phase=='engineering':
            parts = ('lookup','engineering','repeat') if path in LIVE else ('engineering',)
        else:
            parts = ('formal',)
        for part in parts:
            source = P54 if phase=='engineering' else ROOT
            suffix = 'engineering' if part=='repeat' else 'bf16' if path=='BF16' and part=='formal' else part
            rows = read(source/f'{q}_{suffix}.json')['rows']
            if part=='repeat':
                rows = rows[:4]
            old.score_rows(reader,model,path,q,part,rows)
    if reader.native_layers:
        write(ROOT/'kernel'/f'{model}_{path}_{phase}_counts.json',
              {'model':model,'path':path,'phase':phase,'marlin_calls':{m:x.calls for m,x in reader.native_layers.items()}})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=('qwen','phi'))
    parser.add_argument('path',choices=ALL)
    parser.add_argument('phase',choices=('engineering','formal'))
    args = parser.parse_args()
    torch.set_num_threads(3)
    old.project = projection
    cpu_check()
    run(args.model,args.path,args.phase)
