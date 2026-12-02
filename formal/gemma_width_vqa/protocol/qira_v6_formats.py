"""Calibration and runtime for the fixed v6 eight extension configurations."""
from collections import defaultdict
import os
from pathlib import Path
from runpy import run_path

import torch
from torch import nn
from torch.nn import functional as F

from qira_v55_codec import decode_marlin, pack_words, reorder, unpack_words
from qira_v55_gpu import Marlin, bias_pack, micro
from qira_v6_assets import read, save


ROOT = Path('formal/rank_v6')
GROUP = 128
AWQ_ROW_TILE = 64


def nbytes(array):
    return array.numel()*array.element_size()


def pack(codes, bits):
    # Thirty-two codes end exactly on a word boundary for both bit widths.
    padded = F.pad(codes, (0, -codes.shape[1] % 32)).to(torch.int32)
    tiles = padded.view(codes.shape[0], -1, 32)
    words = []
    for w in range(bits):
        word = torch.zeros_like(tiles[...,0])
        for c in range((w*32)//bits, ((w+1)*32+bits-1)//bits):
            shift = c*bits-w*32
            piece = tiles[...,c]
            word.bitwise_or_(piece << shift if shift >= 0 else piece >> -shift)
        words.append(word)
    return torch.stack(words,dim=-1).contiguous()


def unpack(words, bits):
    columns = []
    for c in range(32):
        word, shift = divmod(c*bits,32)
        v = (words[...,word] >> shift) & ((1 << min(bits,32-shift))-1)
        if shift+bits>32:
            v = v | (words[...,word+1] << (32-shift))
        columns.append((v & ((1<<bits)-1)).to(torch.uint8))
    return torch.stack(columns,dim=-1).view(words.shape[0],-1)


def gptq(weight, hessian, bits):
    n, k = weight.shape
    dev=weight.device
    upper = (1 << (bits-1))-1
    center = 1 << (bits-1)
    h = hessian
    w = weight.float()
    diagonal = h.diagonal()
    dead = diagonal == 0
    diagonal[dead] = 1
    w[:,dead] = 0
    damp = .01*diagonal.mean()
    diagonal.add_(damp)
    chol = torch.linalg.cholesky(h)
    inverse = torch.cholesky_inverse(chol)
    del chol
    inverse = torch.linalg.cholesky(inverse,upper=True).to(dev)
    codes = torch.empty((n,k),dtype=torch.uint8,device=dev)
    scales = torch.empty((n,(k+GROUP-1)//GROUP),device=dev)
    for start in range(0,k,GROUP):
        end = min(start+GROUP,k)
        block = w[:,start:end].clone()
        delta = block.abs().amax(dim=1)/upper
        scales[:,start//GROUP] = delta
        safe = torch.where(delta>0,delta,1)
        errors = torch.zeros_like(block)
        factor = inverse[start:end,start:end]
        for i in range(end-start):
            data = block[:,i]
            q = (data/safe).round().clamp(-upper,upper)
            e = (data-q*delta)/factor[i,i]
            codes[:,start+i] = (q+center).to(torch.uint8)
            errors[:,i] = e
            block[:,i:].addcmul_(e[:,None],factor[None,i,i:],value=-1)
        if end<k:
            w[:,end:].addmm_(errors,inverse[start:end,end:],alpha=-1)
    return codes, scales, float(damp)


def gptq_dense(weight, hessian, bits):
    n,k=weight.shape
    codes,scales,damp=gptq(weight,hessian,bits)
    # Zero for the padded region is represented by the signed offset.
    aligned=F.pad(codes,(0,-k%32),value=1 << (bits-1))
    words=pack(aligned,bits)
    back=unpack(words,bits)
    assert torch.equal(back,aligned)
    assert (back[:,k:]==(1 << (bits-1))).all()
    signed=back[:,:k].to(torch.int16)-(1 << (bits-1))
    matrix=(signed.float()*scales.repeat_interleave(GROUP,1)[:,:k]).to(weight.dtype)
    return matrix, {'bits':bits,'group':GROUP,'qweight_bytes':nbytes(words),'scale_bytes':nbytes(scales),
        'zero_point':1<<(bits-1),'tail_columns':aligned.shape[1]-k,'codes_roundtrip':n*k,
        'zero_groups':int((scales==0).sum()),'damp_value':damp,'dense_weight_bytes':nbytes(matrix),
        'hessian_solver':hessian.device.type}


def affine4(w):
    k=w.shape[1]
    block=F.pad(w,(0,-k%GROUP)).reshape(w.shape[0],-1,GROUP)
    lo=block.amin(dim=2).clamp_max(0)
    hi=block.amax(dim=2).clamp_min(0)
    delta=((hi-lo)/15).to(torch.bfloat16)
    step=torch.where(delta.float()>0,delta.float(),1)
    zero=(-lo/step).round().clamp(0,15).to(torch.int16)
    codes=(block/step[...,None]).round().add(zero[...,None]).clamp(0,15).to(torch.int16)
    codes=codes.flatten(1)
    if k!=codes.shape[1]:
        codes[:,k:]=zero[:,-1,None]
    return codes,delta,zero


def affine_rebuild(codes,delta,zero,k):
    signed=codes.view(codes.shape[0],-1,GROUP)-zero[...,None]
    return (signed.float()*delta[...,None].float()).flatten(1)[:,:k].to(torch.bfloat16)


def awq_scale(weight, activations, token_mean):
    # Freeze the scale search on each projection and use all calibration token
    # magnitudes. Three evenly spaced positions per image measure local error.
    reference=F.linear(activations,weight).float()
    options=[]
    scales=[]
    for i in range(20):
        s=token_mean.pow(i/20).clamp_min(1e-4)
        s=(s/(s.min()*s.max()).sqrt()).to(torch.bfloat16)
        factors=affine4(weight.float()*s.float())
        rebuilt=affine_rebuild(*factors,weight.shape[1])
        estimate=F.linear((activations.float()/s.float()).to(torch.bfloat16),rebuilt).float()
        options.append(float((estimate-reference).square().mean()))
        scales.append(s)
    best=min(range(len(options)),key=options.__getitem__)
    return scales[best],best/20,options


def zp_layout(zero):
    perm=torch.tensor((0,2,4,6,1,3,5,7),device=zero.device)
    ordered=reorder(zero,True)
    offset=ordered.reshape(-1,8).index_select(-1,perm).reshape(*zero.shape[:-1],-1,8)
    words=pack_words(offset,4)
    inverse=unpack_words(words,4).index_select(-1,perm.argsort()).reshape_as(zero)
    assert torch.equal(zero,reorder(inverse,True,inverse=True))
    return words


class AWQLinear(nn.Module):
    def __init__(self,backend,codes,delta,zero,s,bias,k):
        super().__init__()
        self.backend=backend
        self.in_features=k
        self.out_features=codes.shape[0]
        self.bits=4
        self.k=codes.shape[1]
        self.n=(self.out_features+63)//64*64
        unsigned=F.pad(codes,(0,0,0,self.n-self.out_features)).T.contiguous()
        offset=F.pad(zero,(0,0,0,self.n-self.out_features)).T.contiguous()
        scales=F.pad(delta,(0,0,0,self.n-self.out_features)).T.contiguous()
        storage,packed_scale=backend.pack(unsigned-8,scales,4)
        assert torch.equal(decode_marlin(storage,4,self.k,self.n)+8,unsigned)
        assert torch.equal(reorder(packed_scale,self.k>GROUP,inverse=True),scales)
        self.register_buffer('qweight',storage)
        self.register_buffer('scales',packed_scale)
        self.register_buffer('zp',zp_layout(offset))
        self.register_buffer('s',s)
        self.register_buffer('bias',bias_pack(bias,self.n))
        self.scalar=run_path('vllm-0.11.2/vllm/scalar_type.py')['scalar_types'].uint4.id

    def forward(self,input):
        assert input.dtype==torch.bfloat16 and input.is_cuda
        x=(input.reshape(-1,self.in_features).float()/self.s.float()).to(torch.bfloat16)
        b=self.backend
        parts=[]
        # Explicit zeros on this GPU exceeded the error limit in the multi-tile
        # Marlin dispatch. Every call uses the validated 64-row dispatch.
        for rows in x.split(AWQ_ROW_TILE):
            padded=F.pad(rows,(0,self.k-self.in_features,0,AWQ_ROW_TILE-len(rows)))
            y=b.ops.gptq_marlin_gemm(padded,None,self.qweight,self.bias,self.scales,None,self.zp,None,None,
                    b.workspace,self.scalar,AWQ_ROW_TILE,self.n,self.k,True,False,True,False)
            parts.append(y[:len(rows),:self.out_features])
        return torch.cat(parts,dim=0).reshape(*input.shape[:-1],self.out_features)


class AWQReconstructedLinear(nn.Module):
    def __init__(self,codes,delta,zero,scale,bias,k):
        super().__init__()
        weight_words=pack(codes.to(torch.uint8),4)
        zero_words=pack(zero.to(torch.uint8),4)
        stored_codes=unpack(weight_words,4)[:,:codes.shape[1]].to(torch.int16)
        stored_zeros=unpack(zero_words,4)[:,:zero.shape[1]].to(torch.int16)
        assert torch.equal(stored_codes,codes) and torch.equal(stored_zeros,zero)
        assert (stored_codes[:,k:]==stored_zeros[:,-1,None]).all()
        matrix=affine_rebuild(stored_codes,delta,stored_zeros,k)
        self.out_features,self.in_features=matrix.shape
        self.register_buffer('weight',matrix)
        self.register_buffer('s',scale)
        self.register_buffer('bias',bias)
        self.storage={'qweight_bytes':nbytes(weight_words),'zero_point_bytes':nbytes(zero_words),
                      'scale_bytes':nbytes(delta),'dense_weight_bytes':nbytes(matrix),
                      'tail_columns':codes.shape[1]-k}

    def forward(self,input):
        assert input.dtype==torch.bfloat16 and input.is_cuda
        scaled=(input.float()/self.s.float()).to(torch.bfloat16)
        return F.linear(scaled,self.weight,self.bias)


class NF4Linear(nn.Module):
    def __init__(self,layer):
        super().__init__()
        import bitsandbytes as bnb
        self.bnb=bnb
        self.in_features=layer.in_features
        self.out_features=layer.out_features
        self.bits=4
        codes,state=bnb.functional.quantize_nf4(layer.weight.contiguous(),blocksize=64,compress_statistics=False)
        assert state.blocksize==64 and state.state2 is None and state.dtype==torch.bfloat16
        self.register_buffer('qweight',codes)
        self.register_buffer('bias',layer.bias)
        self.state=state

    def forward(self,input):
        assert input.dtype==torch.bfloat16 and input.is_cuda
        return self.bnb.matmul_4bit(input.contiguous(),self.qweight.t(),bias=self.bias,quant_state=self.state)


class Captured(Exception):
    pass


def move(args, device):
    if isinstance(args,torch.Tensor):
        return args.detach().to(device)
    if isinstance(args,tuple):
        return tuple(move(x,device) for x in args)
    if isinstance(args,list):
        return [move(x,device) for x in args]
    if isinstance(args,dict):
        return {k:move(x,device) for k,x in args.items()}
    assert args is None or isinstance(args,(int,float,str,bool)),type(args)
    return args


def calibration(reader, early):
    pending={name:[] for name in early}
    ids=[]
    last=early[-1]
    def capture(name,args,kwargs):
        pending[name].append((move(args,'cpu'),move(kwargs,'cpu')))
        if name==last:
            raise Captured()
    tracks=[
        reader.model.get_submodule(name).register_forward_pre_hook(
            lambda m,a,k,layer=name:capture(layer,a,k),with_kwargs=True) for name in early]
    try:
        for src,count in (('visual4',43),('vqa_v2',43),('vizwiz',42)):
            rows=read(ROOT/'rosters'/f'{src}_calibration.json')['rows']
            assert len(rows)==count
            for row in rows:
                inputs,_=reader.on_device(reader.prepare(row,'R'))
                try:
                    reader.forward(inputs)
                except Captured:
                    ids.append(row['sample_id'])
                else:
                    raise RuntimeError('The required early language blocks were not reached')
    finally:
        for t in tracks:
            t.remove()
    assert len(set(ids))==128 and all(len(x)==128 for x in pending.values())
    return pending,ids


def replay(block,inputs,stats,mode):
    calls={}
    handles=[]
    samples={}
    holders={}

    def capture(name, args):
        x=args[0]
        assert x.dtype==torch.bfloat16
        flat=x.reshape(-1,x.shape[-1])
        found=next((key for key,v in holders.items() if v.data_ptr()==x.data_ptr() and v.shape==x.shape),name)
        if name not in calls:
            calls[name]=found
        assert calls[name]==found
        if found in holders:
            return
        holders[found]=x
        if found not in stats:
            if mode=='AWQ4':
                stats[found]=[torch.zeros(x.shape[-1],device=x.device),0,[]]
            else:
                stats[found]=[torch.zeros((x.shape[-1],x.shape[-1]),device=x.device),0]
        accum=stats[found]
        if mode=='AWQ4':
            accum[0].add_(flat.float().abs().sum(0))
            accum[2].append(flat[[0,len(flat)//2,len(flat)-1]].clone())
        else:
            f=flat.float()
            accum[0].addmm_(f.t(),f)
        accum[1]+=len(flat)
        if found not in samples:
            samples[found]=flat[:2].clone()

    for name,layer in block.named_modules():
        if name in stats.get('_names',()):
            handles.append(layer.register_forward_pre_hook(lambda m,a,key=name: capture(key,a)))
    next_inputs=[]
    try:
        for cpu_args,cpu_kwargs in inputs:
            holders.clear()
            args,kwargs=move(cpu_args,'cuda'),move(cpu_kwargs,'cuda')
            y=block(*args,**kwargs)
            y=y[0] if isinstance(y,tuple) else y
            assert isinstance(y,torch.Tensor) and y.dtype==torch.bfloat16
            if cpu_args:
                next_args=(y.cpu(),*cpu_args[1:])
                next_inputs.append((next_args,cpu_kwargs))
            else:
                next_inputs.append((cpu_args,cpu_kwargs|{'hidden_states':y.cpu()}))
    finally:
        for h in handles:
            h.remove()
    assert set(calls)==set(stats['_names'])
    return next_inputs,calls,samples


def kernel_trace(layer, x):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            layer(x)
            torch.cuda.synchronize()
    observed=sorted({e.name for e in prof.events() if 'CUDA' in str(e.device_type)})
    assert observed
    return observed


def awq_micro(layer,reconstructed,bias):
    errors={}
    gen=torch.Generator(device='cuda').manual_seed(11487)
    for rows in (1,8,16,33,64,257):
        x=torch.randn(rows,layer.in_features,device='cuda',dtype=torch.bfloat16,generator=gen)
        input_scaled=(x.float()/layer.s.float()).to(torch.bfloat16)
        reference=F.linear(input_scaled,reconstructed,bias).float()
        actual=layer(x).float()
        err=torch.linalg.vector_norm(actual-reference)
        denom=torch.linalg.vector_norm(reference)
        errors[str(rows)]=float(err/denom if denom else err)
    zeros=layer(torch.zeros(2,layer.in_features,device='cuda',dtype=torch.bfloat16))
    want=torch.zeros_like(zeros) if bias is None else bias.expand_as(zeros)
    maximum=float((zeros-want).abs().max())
    assert max(errors.values())<=.02 and maximum==0.,(errors,maximum)
    return {'relative_frobenius_by_rows':errors,'zero_input_bias_max_error':maximum}


@torch.inference_mode()
def formats(reader,arm,engineering):
    torch.backends.cuda.matmul.allow_tf32=False
    solver_lock={}
    if arm.startswith('GPTQ'):
        torch.set_num_threads(min(12,len(os.sched_getaffinity(0))))
        for name in (arm,'GPTQ3' if arm=='GPTQ4' else 'GPTQ4'):
            prior=ROOT/'qualification'/f'{reader.key}_{name}.json'
            if prior.is_file() and (report:=read(prior))['status']=='PASS':
                solver_lock={layer:entry['hessian_solver'] for layer,entry in report['layers'].items()}
                break
    inventory={}
    shapes={}
    ids=[]
    early=[]
    design=ROOT/'AWQ_EXECUTION.json'
    dense_awq=arm=='AWQ4' and design.is_file() and read(design)['path']=='AWQ4_same_code_BF16_dense'
    backend=Marlin() if arm=='AWQ4' and not dense_awq else None

    def convert(name, stats=None, sample=None):
        old=reader.model.get_submodule(name)
        n,k=old.weight.shape
        key=(n,k,old.bias is not None)
        chosen=None
        if arm.startswith('GPTQ'):
            h,count=stats
            bits=int(arm[-1])
            placement=solver_lock.get(name)
            use_cpu=placement=='cpu'
            if not use_cpu:
                try:
                    weight,receipt=gptq_dense(old.weight,h.clone().mul_(2/count),bits)
                except torch.cuda.OutOfMemoryError:
                    if placement=='cuda':
                        raise
                    use_cpu=True
            if use_cpu:
                torch.cuda.empty_cache()
                weight,receipt=gptq_dense(old.weight,h.cpu().clone().mul_(2/count),bits)
            old.weight.copy_(weight)
            layer=old
            chosen=weight
        elif arm=='AWQ4':
            sums,count,tokens=stats
            s,alpha,errors=awq_scale(old.weight,torch.cat(tokens),sums/count)
            codes,delta,zero=affine4(old.weight.float()*s.float())
            if dense_awq:
                layer=AWQReconstructedLinear(codes,delta,zero,s,old.bias,k)
                storage=layer.storage
            else:
                layer=AWQLinear(backend,codes,delta,zero,s,old.bias,k)
                storage={'qweight_bytes':nbytes(layer.qweight),'scale_bytes':nbytes(layer.scales),
                         'zero_point_bytes':nbytes(layer.zp),'maximum_native_rows_per_call':AWQ_ROW_TILE,
                         'tail_columns':layer.k-k,'padded_outputs':layer.n-n}
            receipt={'bits':4,'group':GROUP,'scale_search_ratio':alpha,'scale_search_mse':errors,
                     **storage,'activation_scaling_bytes':nbytes(s),
                     'zero_point_min':int(zero.min()),'zero_point_max':int(zero.max()),
                     'codes_roundtrip':codes.numel()}
            chosen=affine_rebuild(codes,delta,zero,k)
            if dense_awq:
                assert torch.equal(chosen,layer.weight)
        else:
            layer=NF4Linear(old)
            state=layer.state
            chosen=layer.bnb.functional.dequantize_nf4(layer.qweight,state)
            receipt={'bits':4,'group':64,'scale_bytes':nbytes(state.absmax),'qweight_bytes':nbytes(layer.qweight),
                     'compress_statistics':False,'codebook':state.code.tolist(),'scale_block_count':state.absmax.numel()}
        if engineering and key not in shapes:
            x=torch.randn(33,k,device='cuda',dtype=torch.bfloat16)
            if arm=='AWQ4':
                comparison=awq_micro(layer,chosen,old.bias)
            else:
                comparison=micro(layer,chosen,old.bias) if arm=='NF4' else {
                    'relative_frobenius_rows33':float((layer(x)-F.linear(x,chosen,old.bias)).abs().max())}
            shapes[str(key)]={**comparison,'cuda_kernel_names':kernel_trace(layer,x if sample is None else sample)}
        parent,leaf=name.rsplit('.',1)
        if layer is not old:
            setattr(reader.model.get_submodule(parent),leaf,layer)
        inventory[name]={'shape':[n,k],**receipt}

    if arm=='NF4':
        for n in reader.names:
            convert(n)
        path='bitsandbytes_NF4_BF16_block64'
    else:
        blocks=defaultdict(list)
        for name in reader.names:
            parts=name.split('.')
            split=parts.index('layers')+2
            blocks['.'.join(parts[:split])].append('.'.join(parts[split:]))
        # Qwen adds image features between its first decoder blocks. Capture
        # the forward inputs through the first block after those injections.
        early_count=1
        if reader.key=='qwen8':
            early_count+=len(reader.model.config.vision_config.deepstack_visual_indexes)
        early=list(blocks)[:early_count]
        original,ids=calibration(reader,early)
        inputs=None
        for name, projections in blocks.items():
            if name in original:
                inputs=original.pop(name)
            block=reader.model.get_submodule(name)
            stats={'_names':projections}
            later,calls,samples=replay(block,inputs,stats,arm)
            for projection in projections:
                key=calls[projection]
                convert(f'{name}.{projection}',stats[key],samples[key])
            del stats,samples
            inputs=later
            print('CALIBRATION',reader.key,arm,name,len(inputs),flush=True)
        if arm!='AWQ4' or dense_awq:
            path=f'{arm}_same_code_BF16_dense'
        else:
            path='Marlin_AWQ4_A16_explicit_zp_tile64'
    if engineering:
        save(ROOT/'kernel'/f'{reader.key}_{arm}_micro.json', {'status':'PASS','path':path,
            'calibration_ids':ids,'early_blocks_from_full_multimodal_forward':early,
            'shapes':shapes,'bit_width_self_test':self_test('cuda'),
            'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated()})
    return inventory,path


def self_test(device='cpu'):
    receipts={}
    for bits in (3,4):
        x=torch.arange(145,device=device).repeat(2,1).remainder(1<<bits).to(torch.uint8)
        words=pack(x,bits)
        restored=unpack(words,bits)
        assert torch.equal(restored[:,:145],x) and not restored[:,145:].count_nonzero()
        host=x.cpu().tolist()
        for row,converted in zip(host,words.cpu().tolist()):
            for i,w in enumerate(converted):
                expected=sum((v << (c*bits)) for c,v in enumerate(row[32*i:32*(i+1)]))
                assert [(expected >> (w*32)) & 0xffffffff for w in range(bits)] == [v&0xffffffff for v in w]
        sample=torch.randn(2,145,generator=torch.Generator().manual_seed(50)).to(device,torch.bfloat16)
        sample[0,:128]=0
        a,h=gptq_dense(sample,torch.eye(145,device=device),bits)
        assert not a[0,:128].count_nonzero() and h['zero_groups']>=1
        receipts[str(bits)]=h
    return receipts
