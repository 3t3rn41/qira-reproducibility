"""Check an explicit-zero packed W4 candidate before loading model weights."""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def packed_matmul(A, Q, S, Z, B, C, M:tl.constexpr, N:tl.constexpr, K:tl.constexpr,
                  WORDS:tl.constexpr, GROUPS:tl.constexpr, BM:tl.constexpr,
                  BN:tl.constexpr, BK:tl.constexpr):
    rm=tl.program_id(0)*BM+tl.arange(0,BM)
    rn=tl.program_id(1)*BN+tl.arange(0,BN)
    elements=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for block in range(tl.cdiv(K,BK)):
        k=block*BK+elements
        x=tl.load(A+rm[:,None]*K+k[None,:],(rm[:,None]<M)&(k[None,:]<K),0)
        mask=(k[:,None]<K)&(rn[None,:]<N)
        word=tl.load(Q+rn[None,:]*WORDS+k[:,None]//8,mask,0)
        q=(word >> ((k[:,None]%8)*4))&15
        scale=tl.load(S+rn[None,:]*GROUPS+k[:,None]//128,mask,0)
        zp=tl.load(Z+rn[None,:]*GROUPS+k[:,None]//128,mask,0)
        w=((q-zp).to(tl.float32)*scale.to(tl.float32)).to(tl.bfloat16)
        acc=tl.dot(x,w,acc)
    bias=tl.load(B+rn,rn<N,0).to(tl.float32)
    tl.store(C+rm[:,None]*N+rn[None,:],acc+bias[None,:],(rm[:,None]<M)&(rn[None,:]<N))


def pack_unsigned(code):
    residue=(-code.shape[1])%8
    groups=torch.nn.functional.pad(code.to(torch.int32),(0,residue)).reshape(code.shape[0],-1,8)
    shifts=torch.arange(8,device=code.device,dtype=torch.int32)*4
    return (groups << shifts).sum(2,dtype=torch.int32).contiguous()


def forward(x,code,scale,zero,bias):
    m,k=x.shape
    n=code.shape[0]
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    packed_matmul[(triton.cdiv(m,32),triton.cdiv(n,64))](x,code,scale,zero,bias,out,m,n,k,
                                         code.shape[1],scale.shape[1],32,64,32,num_warps=4)
    return out


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    gen=torch.Generator(device='cuda').manual_seed(2026112162)
    results=[]
    for n,k in ((256,145),(1024,1024),(4096,3584),(3584,11008)):
        for mode in ('symmetric','explicit_zero'):
            groups=triton.cdiv(k,128)
            scale=(torch.rand((n,groups),device='cuda',generator=gen)*.025+.001).bfloat16()
            codes=torch.randint(16,(n,k),device='cuda',generator=gen,dtype=torch.int32)
            zero=(torch.randint(0,16,(n,groups),device='cuda',generator=gen,dtype=torch.int32)
                  if mode=='explicit_zero' else torch.full((n,groups),8,device='cuda',dtype=torch.int32))
            weight=pack_unsigned(codes)
            tiled=torch.arange(k,device='cuda')//128
            shift=torch.arange(k,device='cuda',dtype=torch.int32)%8*4
            available=(weight[:,torch.arange(k,device='cuda')//8]>>shift)&15
            assert torch.equal(available,codes)
            bias=torch.randn(n,device='cuda',generator=gen,dtype=torch.bfloat16)*.05
            dense=((codes-zero[:,tiled]).float()*scale[:,tiled].float()).bfloat16()
            errors={}
            for m in (1,16,33,64,257):
                x=torch.randn((m,k),device='cuda',generator=gen,dtype=torch.bfloat16)
                got=forward(x,weight,scale,zero,bias)
                desired=torch.nn.functional.linear(x,dense,bias)
                err=(got.float()-desired.float()).norm()/desired.float().norm()
                errors[str(m)]=float(err)
                assert torch.equal(got,forward(x,weight,scale,zero,bias))
            assert max(errors.values())<=.02,(n,k,mode,errors)
            d=forward(torch.zeros((3,k),device='cuda',dtype=torch.bfloat16),weight,scale,zero,bias)
            assert torch.equal(d,bias.expand_as(d))
            results.append({'shape':[n,k],'scale':'BF16','mode':mode,'errors':errors,'zero_and_repeats':'PASS',
                            'packed_bytes':weight.numel()*weight.element_size()})
            print('NATIVE_FIXTURE_PASS',n,k,mode,max(errors.values()),flush=True)
    device=torch.cuda.get_device_name()
    receipt={'status':'PASS_SYNTHETIC_PACKED_KERNEL','device':device,'torch':torch.__version__,
             'triton':triton.__version__,'checks':results,'real_model_scores':0}
    Path('formal/rank_v62/NATIVE_SYNTHETIC.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
