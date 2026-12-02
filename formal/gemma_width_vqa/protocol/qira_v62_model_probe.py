"""Verify real weights and option-token interfaces on previously exposed engineering images."""
import argparse
from collections import Counter
import inspect
import re
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from qira_smoke import to_tokens
from qira_v55_codec import reconstructed
from qira_v55_gpu import Marlin, implementation, micro
from qira_v6_assets import read,save
from qira_v6_formats import affine4, affine_rebuild, kernel_trace
from qira_v62_packed_probe import forward as explicit_matmul, pack_unsigned


ROOT=Path('formal/rank_v62')
OLD=Path('formal/rank_v6')
SOURCES=('visual4','vqa_v2','vizwiz')
ALLOWED=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
LAYERS=re.compile(r'(?:text_model|language_model)(?:\.model)?\.layers\.\d+\.')


class NewReader:
    def __init__(self,key,model):
        self.key=key
        self.model=model
        self.processor=AutoProcessor.from_pretrained(ROOT/'models'/key,local_files_only=True)
        self.names=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and LAYERS.search(n)
                    and n.rsplit('.',1)[-1] in ALLOWED]
        assert len(self.names)>100 and {n.rsplit('.',1)[-1] for n in self.names}==set(ALLOWED),self.names[:6]
        self.calls=Counter()
        self.template_mark=None

    @staticmethod
    def on_device(batch):
        return {n:v.to('cuda',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                for n,v in batch.items() if isinstance(v,torch.Tensor)}

    def prepare(self,row,move_to_device=True):
        with Image.open(row['image']) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB')
        body='\n'.join((row['question'],*[f'{a}. {row["options"][index]}' for a,index in row['views']['R']],
                        'Answer with a single uppercase option letter.'))
        prompt=self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},
                       {'type':'text','text':body}]}],tokenize=False,add_generation_prompt=True)
        # Register the same single-token marker for every image and arm.
        prefix=self.processor.tokenizer(prompt,add_special_tokens=False).input_ids
        alternatives=('', ' ') if self.template_mark is None else (self.template_mark,)
        for marker in alternatives:
            candidate=[self.processor.tokenizer(prompt+marker+x,add_special_tokens=False).input_ids for x in 'ABCD']
            if all(len(a)==len(prefix)+1 and a[:-1]==prefix for a in candidate) and len({a[-1] for a in candidate})==4:
                self.template_mark=marker
                break
        else:
            raise RuntimeError(f'No common one-token output interface for {self.key}')
        out=[x[-1] for x in candidate]
        assert out==to_tokens(self.processor.tokenizer,prompt)[0] or self.template_mark==' '
        inp=self.processor(text=prompt,images=[image],return_tensors='pt',add_special_tokens=False)
        assert 'pixel_values' in inp and inp['pixel_values'].numel()>0
        assert inp['input_ids'][0,-8:].tolist()==prefix[-8:]
        batch=self.on_device(inp) if move_to_device else inp
        return batch,out

    def score(self,row,mode,repeats=1,prepared=None):
        if prepared is None:
            batch,tokens=self.prepare(row)
        else:
            host,tokens=prepared
            batch=self.on_device(host)
        kwargs={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(self.model.forward).parameters else {}
        before=self.calls.copy()
        timings=[]
        first=None
        for _ in range(repeats):
            torch.cuda.synchronize()
            t=perf_counter()
            z=self.model(**batch,use_cache=False,**kwargs).logits[0,-1,tokens].float().cpu()
            timings.append(perf_counter()-t)
            assert torch.isfinite(z).all()
            if first is None:
                first=z
            else:
                assert torch.equal(first,z)
        if mode.startswith('RTN'):
            assert all(self.calls[n]-before[n]==repeats for n in self.names)
        printed=first.tolist()
        mapping=dict(row['views']['R'])
        assert set(mapping)==set('ABCD') and set(mapping.values())==set(range(4))
        logits=[0.]*4
        for letter,z in zip('ABCD',printed):
            logits[mapping[letter]]=z
        result={'sample_id':row['sample_id'],'tokens':tokens,'printed_logits':printed,'letter_map':mapping,'semantic_logits':logits,
                'gpu_score_wall_seconds':timings,'pixel_tensor_shape':list(batch['pixel_values'].shape)}
        if 'reference' in row:
            result['unique_correct']=logits.count(max(logits))==1 and logits.index(max(logits))==row['reference']
        return result

    def convert(self,bits):
        backend=Marlin()
        shapes={}
        for name in self.names:
            old=self.model.get_submodule(name)
            layer,q,s,evidence=implementation(backend,old.weight,old.bias,bits)
            n,k=old.weight.shape
            shape=(n,k,old.bias is not None)
            if shape not in shapes:
                test=micro(layer,reconstructed(q,s,n,k),old.bias)
                runtime=kernel_trace(layer,torch.randn(33,k,device='cuda',dtype=torch.bfloat16))
                shapes[shape]={**test,'native_cuda_kernels':runtime,'pack_round_trip':evidence}
            assert not list(layer.parameters())
            parent,leaf=name.rsplit('.',1)
            setattr(self.model.get_submodule(parent),leaf,layer)
            layer.register_forward_hook(lambda m,x,z,n=name:self.calls.update((n,)))
        return {str(k):v for k,v in shapes.items()}

    def affine_shape_bridge(self):
        evidence={}
        random=torch.Generator(device='cuda').manual_seed(2026112162)
        for name in self.names:
            layer=self.model.get_submodule(name)
            n,k=layer.weight.shape
            shape=f'{n}x{k}'
            if shape in evidence:
                continue
            q,s,z=affine4(layer.weight.float())
            b=layer.bias if layer.bias is not None else torch.zeros(n,device='cuda',dtype=torch.bfloat16)
            actual_codes=q[:,:k].to(torch.int32).contiguous()
            packed=pack_unsigned(actual_codes)
            wanted=affine_rebuild(q,s,z,k)
            k_idx=torch.arange(k,device='cuda')
            assert torch.equal((packed[:,k_idx//8] >> (k_idx%8*4))&15,actual_codes)
            errors={}
            for m in (1,16,33,257):
                x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16,generator=random)
                output=explicit_matmul(x,packed,s.contiguous(),z.contiguous(),b)
                expected=torch.nn.functional.linear(x,wanted,b)
                errors[str(m)]=float((output.float()-expected.float()).norm()/expected.float().norm())
            zero=torch.zeros((2,k),device='cuda',dtype=torch.bfloat16)
            assert torch.equal(explicit_matmul(zero,packed,s.contiguous(),z.contiguous(),b),b.expand((2,-1)))
            assert max(errors.values())<=.02,(name,errors)
            evidence[shape]={'relative_error':errors,'real_weight_layer':name,'activation_fixture':'synthetic',
                             'zero_input_bias_exact':True,'integer_roundtrip':True}
        return evidence


def lookup_sets(source):
    rows=read(OLD/'rosters'/f'{source}_lookup.json')['rows']
    keys=read(OLD/'private'/f'{source}_lookup_keys.json')
    assert len(rows)==16
    return [r|{'reference':keys[r['sample_id']]['gold']} for r in rows]


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('key',choices=('gemma4b','idefics2'))
    parser.add_argument('arm',choices=('BF16','RTN4','RTN8'))
    parser.add_argument('--space-template',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    stage=read(ROOT/'V62_MODEL_STAGE_QA.json')[args.key]
    assert stage['status']=='PINNED_FILES_AND_TENSOR_INDEX_PASS'
    model=AutoModelForImageTextToText.from_pretrained(ROOT/'models'/args.key,dtype=torch.bfloat16,
             device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    reader=NewReader(args.key,model)
    if args.space_template:
        reader.template_mark=' '
    packed={}
    bridge={}
    if args.arm=='BF16':
        bridge=reader.affine_shape_bridge()
    else:
        packed=reader.convert(int(args.arm[-1]))
    scores={}
    for source in SOURCES:
        scores[source]=[reader.score(row,args.arm,repeats=2 if i<4 else 1)
                        for i,row in enumerate(lookup_sets(source))]
        print('MODEL_INTERFACE',args.key,args.arm,source,sum(r['unique_correct'] for r in scores[source]),len(scores[source]),flush=True)
    counts={s:sum(r['unique_correct'] for r in rows) for s,rows in scores.items()}
    result={'status':'PASS_EXPOSED_ENGINEERING_PROBE' if min(counts.values())>=15 else 'HOLD_INTERFACE_ON_EXPOSED_ENGINEERING',
            'evidence_stage':'historical lookup images; fresh v6.2 role assignment pending','model':args.key,'arm':args.arm,
            'revision':stage['official_revision'],'model_targets':reader.names,'template_add_space':reader.template_mark==' ',
            'correct_by_source':counts,'scores':scores,'actual_layer_calls':dict(reader.calls),
            'packed_layer_shape_tests':packed,'affine_real_weight_shape_bridge':bridge,
            'max_allocated_gpu_bytes':torch.cuda.max_memory_allocated()}
    suffix='_SPACE' if args.space_template else ''
    save(ROOT/f'{args.key}_{args.arm}_ENGINEERING_PROBE{suffix}.json',result)


if __name__=='__main__':
    main()
