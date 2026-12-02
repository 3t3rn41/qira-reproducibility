"""Calibrate native packed Phi recipes on Phi's historical calibration roster."""
from collections import defaultdict
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch

from qira_v6_formats import GROUP, affine4, awq_scale, calibration, gptq, replay
from qira_v62_interface_gate import stage_reader
from qira_v64_native import PackedW4, check
from qira_v63_roles import read, save
from qira_v65_roles import ROOT


def replace(reader,name,layer):
    parent,leaf=name.rsplit('.',1)
    setattr(reader.model.get_submodule(parent),leaf,layer)

    def count(_module, _inputs, _output):
        reader.counts[name]+=1

    layer.register_forward_hook(count)


def restore(reader,folder,packet):
    assert packet['revision']==reader.rev and set(packet['layers'])==set(reader.names)
    for name in reader.names:
        tensor=load_file(folder/f'{name}.safetensors',device='cuda:0')
        old=reader.model.get_submodule(name)
        packed=tensor['packed']
        col=torch.arange(old.in_features,device='cuda')
        codes=(packed[:,col//8] >> (4*(col%8))) & 15
        layer=PackedW4(codes,tensor['scales'],tensor['zeros'],tensor.get('factor'),old.bias)
        assert torch.equal(layer.packed,packed) and torch.equal(tensor['bias'],layer.bias)
        replace(reader,name,layer)
    reader.runtime=packet['layers']
    reader.arm=packet['arm']
    return reader,reader.rev,packet


@torch.inference_mode()
def build(arm):
    dest=ROOT/'native'/'phi'/arm
    folder=dest/'packed'
    receipt=dest/'PACKED_QUALIFICATION.json'
    reader,revision,_=stage_reader('phi','BF16',False)
    if receipt.exists():
        return restore(reader,folder,read(receipt))

    folder.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    blocks=defaultdict(list)
    for name in reader.names:
        parts=name.split('.')
        i=parts.index('layers')+2
        blocks['.'.join(parts[:i])].append('.'.join(parts[i:]))
    early=list(blocks)[:1]
    captured,ids=calibration(reader,early)
    inputs=captured[early[0]]
    cases,covered={},{}
    generator=torch.Generator(device='cuda').manual_seed(651105)
    for block,names in blocks.items():
        stats={'_names':names}
        later,calls,samples=replay(reader.model.get_submodule(block),inputs,stats,arm)
        for leaf in names:
            name=f'{block}.{leaf}'
            old=reader.model.get_submodule(name)
            dims=(*old.weight.shape,old.bias is not None)
            factor=None
            if arm=='AWQ4':
                sums,count,tokens=stats[calls[leaf]]
                factor,ratio,costs=awq_scale(old.weight,torch.cat(tokens),sums/count)
                codes,scales,zeros=affine4(old.weight.float()*factor.float())
                codes=codes[:,:old.in_features]
                metadata={'scale_ratio':ratio,'local_scale_search_costs':costs}
            else:
                h,count=stats[calls[leaf]]
                try:
                    codes,scales,damping=gptq(old.weight,h.clone().mul_(2/count),4)
                    solver='cuda'
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    codes,scales,damping=gptq(old.weight,h.cpu().mul_(2/count),4)
                    solver='cpu'
                zeros=torch.full_like(scales,8,dtype=torch.int16)
                metadata={'damping':damping,'solver':solver}
            assert bool(torch.isfinite(scales).all() and (scales>=0).all())
            assert int(zeros.min())>=0 and int(zeros.max())<=15
            if factor is not None:
                assert bool(torch.isfinite(factor).all() and (factor>0).all())
            layer=PackedW4(codes,scales,zeros,factor,old.bias)
            assert not list(layer.parameters()) and not any(x.shape==old.weight.shape for x in layer.buffers())
            if dims not in cases:
                cases[dims]=check(layer,codes,samples[calls[leaf]],generator)
                assert cases[dims]['kernels'],name
            covered[name]={'shape':list(old.weight.shape),'group':GROUP,'integer_unpack_exact':True,
                           'finite_nonnegative_scales':True,'zero_scale_groups':int((scales==0).sum()),
                           'zero_point_min':int(zeros.min()),
                           'zero_point_max':int(zeros.max()),**metadata}
            replace(reader,name,layer)
            tmp=folder/f'{name}.partial'
            save_file({k:v.detach().cpu().contiguous() for k,v in layer.named_buffers()},str(tmp))
            tmp.replace(folder/f'{name}.safetensors')
            del layer,old,codes,scales,zeros
        inputs=later
        print(arm,block,len(covered),flush=True)
    assert set(covered)==set(reader.names)
    packet={'status':'PACKED_ALL_PHI_TARGET_LAYERS','revision':revision,'arm':arm,'calibration_ids':ids,
            'layers':covered,'shapes':{str(k):v for k,v in cases.items()},
            'fit_seconds':perf_counter()-start,'peak_cuda_bytes':torch.cuda.max_memory_allocated()}
    save(receipt,packet)
    reader.runtime=covered
    reader.arm=arm
    return reader,revision,packet
