"""Build Gemma's native four-bit calibration paths on the fixed RTN target scope."""
from collections import defaultdict
from time import perf_counter
from pathlib import Path
import shutil

from safetensors.torch import load_file,save_file
import torch
import qira_v64_gpu as gpu
from qira_v62_interface_gate import stage_reader
from qira_v63_roles import OLD,freeze,read
from qira_v64_native import PackedW4,check
from qira_v6_formats import GROUP,move,replay,awq_scale,affine4,gptq
from qira_v67_roles import ROOT,V65


def install(reader,name,layer):
    parent,leaf=name.rsplit('.',1)
    setattr(reader.model.get_submodule(parent),leaf,layer)
    layer.register_forward_hook(lambda _m,_x,_y:reader.calls.update((name,)))


def verify_scoring(reader):
    scorer=reader.score
    def score(row,mode,repeats=1,prepared=None):
        old=reader.calls.copy()
        out=scorer(row,mode,repeats=repeats,prepared=prepared)
        assert all(reader.calls[n]-old[n]==repeats for n in reader.names)
        return out
    reader.score=score


def calibration(reader,blocks,sources=('vqa_v2','vizwiz','ai2d','chartqa'),per_source=40):
    storage={b:[] for b in blocks}
    # Gemma alternates attention modes. Capture each block's actual context.
    def record(name,args,kwargs):
        storage[name].append((move(args,'cpu'),move(kwargs,'cpu')))
    hooks=[reader.model.get_submodule(b).register_forward_pre_hook(
        lambda _,args,kw,name=b:record(name,args,kw),with_kwargs=True) for b in blocks]
    ids=[]
    try:
        for source in sources:
            tag=f'{source}_common_calibration'
            rows=read(OLD/'rosters'/f'{tag}.json')['rows']
            assert len(rows)==40
            for row in rows[:per_source]:
                inputs,_=reader.prepare(row)
                reader.model(**inputs,use_cache=False,logits_to_keep=1)
                ids.append(row['sample_id'])
            print('CALIBRATION',source,len(ids),flush=True)
    finally:
        for h in hooks: h.remove()
    n=len(sources)*per_source
    assert len(set(ids))==n and all(len(x)==n for x in storage.values())
    return storage,ids


def resume(reader,revision,arm,store,receipt):
    assert receipt['revision']==revision and receipt['arm']==arm and set(receipt['layers'])==set(reader.names)
    for name in reader.names:
        param=load_file(store/f'{name}.safetensors',device='cuda:0')
        layer0=reader.model.get_submodule(name)
        x=torch.arange(layer0.in_features,device='cuda')
        codes=(param['packed'][:,x//8] >> (4*(x%8))) & 15
        layer=PackedW4(codes,param['scales'],param['zeros'],param.get('factor'),layer0.bias)
        assert torch.equal(layer.packed,param['packed']) and torch.equal(layer.bias,param['bias'])
        install(reader,name,layer)
    verify_scoring(reader)
    return reader,revision,receipt


@torch.inference_mode()
def build(arm):
    reader,rev,_=stage_reader('gemma4b','BF16',False)
    fixed=read(V65/'FORMAL_LOCK.json')['qualified_configs']['gemma4b']
    assert all(fixed[a]['target_names']==reader.names and fixed[a]['revision']==rev for a in ('BF16','RTN4','RTN8'))
    gpu.fixed_alternate(reader)
    output=ROOT/'native'/'gemma4b'/arm
    folder=output/'packed'
    path=output/'PACKED_QUALIFICATION.json'
    if path.is_file():
        return resume(reader,rev,arm,folder,read(path))
    folder.mkdir(parents=True,exist_ok=True)
    size=sum(reader.model.get_submodule(n).weight.numel() for n in reader.names)
    assert shutil.disk_usage(folder).free>size*.65+256*2**20
    blocks=defaultdict(list)
    for name in reader.names:
        head,tail=name.split('.layers.')
        depth,leaf=tail.split('.',1)
        blocks[f'{head}.layers.{depth}'].append(leaf)
    start=perf_counter()
    captures,ids=calibration(reader,blocks)
    measured,coverage={},{}
    rand=torch.Generator(device='cuda').manual_seed(671010)
    for block,names in blocks.items():
        arguments=captures.pop(block)
        fields={'_names':names}
        spare,calls,samples=replay(reader.model.get_submodule(block),arguments,fields,arm)
        del spare,arguments
        for leaf in names:
            name=f'{block}.{leaf}'
            model_layer=reader.model.get_submodule(name)
            shape=(*model_layer.weight.shape,model_layer.bias is not None)
            gain=None
            if arm=='GPTQ4':
                H,n=fields[calls[leaf]]
                try:
                    codes,scale,damping=gptq(model_layer.weight,H.clone().mul_(2/n),4)
                    solver='cuda'
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    codes,scale,damping=gptq(model_layer.weight,H.cpu().mul_(2/n),4)
                    solver='cpu'
                zero=torch.full_like(scale,8,dtype=torch.int16)
                trace={'solver':solver,'damping':damping}
            else:
                sums,n,token=fields[calls[leaf]]
                gain,ratio,cost=awq_scale(model_layer.weight,torch.cat(token),sums/n)
                codes,scale,zero=affine4(model_layer.weight.float()*gain.float())
                codes=codes[:,:model_layer.in_features]
                assert bool(torch.isfinite(gain).all() and (gain>0).all())
                trace={'scale_ratio':ratio,'scale_search_cost':cost}
            assert bool(torch.isfinite(scale).all() and (scale>=0).all())
            assert 0<=int(zero.min())<=int(zero.max())<=15
            layer=PackedW4(codes,scale,zero,gain,model_layer.bias)
            assert not list(layer.parameters()) and not any(t.shape==model_layer.weight.shape for t in layer.buffers())
            if shape not in measured:
                measured[shape]=check(layer,codes,samples[calls[leaf]],rand)
            record={'shape':list(model_layer.weight.shape),'group':GROUP,'activation':'BF16',
                    'integer_unpack_exact':True,'finite_nonnegative_scales':True,
                    'zero_min':int(zero.min()),'zero_max':int(zero.max()),**trace}
            coverage[name]=record
            install(reader,name,layer)
            partial=folder/f'{name}.partial'
            save_file({key:t.detach().cpu().contiguous() for key,t in layer.named_buffers()},str(partial))
            partial.replace(folder/f'{name}.safetensors')
            del layer,model_layer,codes,scale,zero
        print('PACKED',arm,block,len(coverage),flush=True)
    assert set(reader.names)==set(coverage)
    receipt={'status':'PACKED_ALL_GEMMA_TARGET_LAYERS','revision':rev,'arm':arm,'calibration_ids':ids,
             'group':GROUP,'activation':'BF16','layers':coverage,
             'shapes':{str(k):v for k,v in measured.items()},'calibration_seconds':perf_counter()-start,
             'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
    freeze(path,receipt)
    verify_scoring(reader)
    return reader,rev,receipt


@torch.inference_mode()
def smoke():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    reader,rev,_=stage_reader('gemma4b','BF16',False)
    gpu.fixed_alternate(reader)
    blocks={}
    for name in reader.names:
        head,tail=name.split('.layers.')
        depth,leaf=tail.split('.',1)
        if depth in ('0','5') and leaf=='self_attn.q_proj':
            blocks[f'{head}.layers.{depth}']=leaf
    assert len(blocks)==2
    capture,ids=calibration(reader,blocks,('vqa_v2',),2)
    reports={}
    generator=torch.Generator(device='cuda').manual_seed(671200)
    for name,leaf in blocks.items():
        evidence={}
        old=reader.model.get_submodule(f'{name}.{leaf}')
        for arm in ('GPTQ4','AWQ4'):
            fields={'_names':[leaf]}
            _,calls,samples=replay(reader.model.get_submodule(name),capture[name],fields,arm)
            gain=None
            if arm=='AWQ4':
                sums,n,tokens=fields[calls[leaf]]
                gain,_,_=awq_scale(old.weight,torch.cat(tokens),sums/n)
                code,scale,zero=affine4(old.weight.float()*gain.float())
                code=code[:,:old.in_features]
            else:
                H,n=fields[calls[leaf]]
                code,scale,_=gptq(old.weight,H.clone().mul_(2/n),4)
                zero=torch.full_like(scale,8,dtype=torch.int16)
            candidate=PackedW4(code,scale,zero,gain,old.bias)
            evidence[arm]=check(candidate,code,samples[calls[leaf]],generator)
        reports[name]=evidence
    freeze(ROOT/'GEMMA_NATIVE_PREFLIGHT.json',{'status':'PASS','revision':rev,'calibration_images':ids,
             'checked_decoder_blocks':reports})
    print('PREFLIGHT_PASS',list(reports),flush=True)


if __name__=='__main__':
    smoke()
