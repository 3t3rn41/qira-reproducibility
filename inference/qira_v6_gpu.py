"""Score frozen v6 image roles at the same final option-token position."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import re
import shutil
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from qira_smoke import load as old_model, to_tokens
from qira_v55_gpu import Marlin, implementation, micro, tail_test
from qira_v6_assets import read, save


ROOT=Path('formal/rank_v6')
SOURCES=('visual4','vqa_v2','vizwiz')
MODELS=('qwen','phi','smol','qwen8','intern8')
CORE=('BF16','RTN4','RTN8')
EXT=('GPTQ4','GPTQ3','AWQ4','NF4')
LAYOUTS=('D_last','D_inner','K_last','K_inner')
VISION_CACHE_LIMIT={'visual4':2*2**30,'vqa_v2':1.5*2**30,'vizwiz':3.5*2**30}
LAYERS={'qwen':r'language_model\.layers\.\d+\.','qwen8':r'language_model\.layers\.\d+\.',
        'phi':r'model\.layers\.\d+\.','smol':r'text_model\.layers\.\d+\.',
        'intern8':r'language_model\.model\.layers\.\d+\.'}


def shape_list(a):
    return {name: list(x.shape) for name,x in a.items() if isinstance(x,torch.Tensor)}


def byte_count(x):
    return sum(v.numel()*v.element_size() for v in (*x.parameters(),*x.buffers()))


def intern_pixels(image,size=448,max_tiles=12):
    w,h=image.size
    ratios=sorted({(a,b) for cap in range(1,max_tiles+1) for a in range(1,cap+1)
                   for b in range(1,cap+1) if a*b<=cap},key=lambda a:(a[0]*a[1],a[0],a[1]))
    chosen=(1,1)
    gap=float('inf')
    for a,b in ratios:
        diff=abs(w/h-a/b)
        if diff<gap or (diff==gap and w*h>.5*size*size*a*b):
            chosen=(a,b); gap=diff
    a,b=chosen
    resized=image.resize((size*a,size*b))
    tiles=[resized.crop((x*size,y*size,(x+1)*size,(y+1)*size)) for y in range(b) for x in range(a)]
    if len(tiles)>1:
        tiles.append(image.resize((size,size),Image.Resampling.BICUBIC))
    normalized=torch.from_numpy(np.stack([np.asarray(x,dtype=np.float32) for x in tiles])).permute(0,3,1,2)/255
    means=torch.tensor((.485,.456,.406))[None,:,None,None]
    devs=torch.tensor((.229,.224,.225))[None,:,None,None]
    return (normalized-means)/devs


class Reader:
    def __init__(self,key):
        self.key=key
        if key in ('qwen','phi'):
            self.model,self.processor,old_names=old_model(key,'BF16')
            self.rev=read(Path('stage')/f'{key}.json')['revision']
        else:
            revision=read(ROOT/'models'/f'{key}.json')
            self.rev=revision['revision']; path=revision['path']
            if key=='intern8':
                self.processor=AutoTokenizer.from_pretrained(path,trust_remote_code=True,local_files_only=True)
                config=AutoConfig.from_pretrained(path,trust_remote_code=True,local_files_only=True)
                self.model=AutoModel.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,
                    device_map={'':'cuda'},config=config,local_files_only=True,use_flash_attn=False).eval()
                self.model.img_context_token_id=self.processor.convert_tokens_to_ids('<IMG_CONTEXT>')
                assert self.model.img_context_token_id!=self.processor.unk_token_id
            else:
                opts={'min_pixels':3136,'max_pixels':262144} if key=='qwen8' else {}
                self.processor=AutoProcessor.from_pretrained(path,local_files_only=True,**opts)
                self.model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,
                     dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='eager').eval()
        name_filter=re.compile(LAYERS[key])
        self.names=[name for name,x in self.model.named_modules() if isinstance(x,nn.Linear) and
                    name_filter.search(name) and '.lora_' not in name]
        if key in ('qwen','phi'):
            assert self.names==old_names and len(self.names)=={'qwen':196,'phi':128}[key]
        assert len(self.names)>20
        self.widths={name:list(self.model.get_submodule(name).weight.shape) for name in self.names}
        assert all(self.model.get_submodule(name).weight.dtype==torch.bfloat16 for name in self.names)
        self.runtime={}
        self.arm='BF16'
        self.qual_path='BF16_dense'
        self.last_intern_image=(None,None)
        self.reuse_vision=False
        self.vision_key=None
        self.last_vision=(None,None)
        self.vision_hits=0
        self.vision_disk_hits=0
        self.vision_persist=False
        self.vision_verified_sources=set()
        self.vision_disabled_sources=set()
        if key=='intern8':
            extract=self.model.extract_feature
            self.vision_store=Path('/dev/shm/qira_v6_intern_vision')/self.rev
            self.cached_vision_bytes=Counter()
            if self.vision_store.is_dir():
                for f in self.vision_store.glob('*.safetensors'):
                    source=f.stem.split('_fit_')[0].split('_power_')[0]
                    self.cached_vision_bytes[source]+=f.stat().st_size
            def vision(pixel_values):
                if self.vision_key is None:
                    return extract(pixel_values)
                if self.last_vision[0]!=self.vision_key:
                    self.last_vision=(self.vision_key,self.intern_vision(pixel_values,extract))
                else:
                    self.vision_hits+=1
                return self.last_vision[1]
            self.model.extract_feature=vision

    def intern_vision(self,pixels,extract):
        name=Path(self.vision_key).stem
        token=re.fullmatch(r'(visual4|vqa_v2|vizwiz)_(fit|power)_\d{5}',name)
        if not self.vision_persist or token is None:
            return extract(pixels)
        from safetensors import safe_open
        from safetensors.torch import save_file
        dest=self.vision_store/(name+'.safetensors')
        src=token.group(1)
        if src in self.vision_disabled_sources:
            return extract(pixels)
        expected={'image':self.vision_key,'tiles':str(len(pixels)),'revision':self.rev}
        if dest.is_file():
            with safe_open(dest,framework='pt') as f:
                assert f.metadata()==expected and f.keys()==['vision']
                value=f.get_tensor('vision')
            assert value.dtype==torch.bfloat16 and value.shape[0]==len(pixels)
            value=value.to(pixels.device)
            if src not in self.vision_verified_sources:
                live=extract(pixels)
                if not torch.equal(value,live):
                    self.vision_disabled_sources.add(src)
                    print('VISION_CACHE_SOURCE_REGULAR_FORWARD',self.arm,src,flush=True)
                else:
                    self.vision_verified_sources.add(src)
                    print('VISION_CACHE_SOURCE_BITWISE_PASS',self.arm,src,flush=True)
                return live
            self.vision_disk_hits+=1
            return value
        value=extract(pixels)
        n=value.numel()*value.element_size()+4096
        assert value.dtype==torch.bfloat16
        free=shutil.disk_usage('/dev/shm').free
        if n<=min(VISION_CACHE_LIMIT[src]-self.cached_vision_bytes[src],free-2*2**30):
            self.vision_store.mkdir(parents=True,exist_ok=True)
            partial=dest.with_suffix('.partial')
            save_file({'vision':value.cpu().contiguous()},partial,metadata=expected)
            partial.replace(dest)
            self.cached_vision_bytes[src]+=dest.stat().st_size
        return value

    def text(self,row,letter_map):
        options='\n'.join(f"{a}. {row['options'][j]}" for a,j in letter_map)
        question=row['question']+'\n'+options+'\nAnswer with a single uppercase option letter.'
        if self.key=='phi':
            return f'<|user|><|image_1|>\n{question}<|end|><|assistant|>'
        if self.key=='intern8':
            return question
        message=[{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]}]
        return self.processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True)

    def prepare(self,row,view):
        text=self.text(row,row['views'][view])
        if self.key=='intern8':
            image_size=self.model.config.force_image_size or self.model.config.vision_config.image_size
            if self.last_intern_image[0]!=row['image']:
                with Image.open(row['image']) as raw:
                    image=ImageOps.exif_transpose(raw).convert('RGB')
                self.last_intern_image=(row['image'],intern_pixels(image,size=image_size))
            tiles=self.last_intern_image[1]
            conv=self.model.conv_template.copy()
            conv.system_message=self.model.system_message
            conv.append_message(conv.roles[0],'<image>\n'+text)
            conv.append_message(conv.roles[1],None)
            text=conv.get_prompt().replace('<image>','<img>'+'<IMG_CONTEXT>'*(self.model.num_image_token*len(tiles))+'</img>',1)
            ids,suffix=to_tokens(self.processor,text)
            host=dict(self.processor(text,return_tensors='pt'))
            host['pixel_values']=tiles
            host['image_flags']=torch.ones((len(tiles),1),dtype=torch.long)
            assert (host['input_ids']==self.model.img_context_token_id).sum().item()==self.model.num_image_token*len(tiles)
        else:
            with Image.open(row['image']) as raw:
                image=ImageOps.exif_transpose(raw).convert('RGB')
            ids,suffix=to_tokens(self.processor.tokenizer,text)
            if self.key in ('qwen','qwen8'):
                self.processor.tokenizer.padding_side='left'
                host=self.processor(text=[text],images=[image],padding=True,return_tensors='pt')
            elif self.key=='smol':
                host=self.processor(text=[text],images=[[image]],return_tensors='pt')
            else:
                host=self.processor(text=text,images=[image],return_tensors='pt')
        assert host['input_ids'].shape[0]==1 and host['input_ids'][0,-len(suffix):].tolist()==suffix
        return host, ids

    def on_device(self,prepared):
        host,ids=prepared
        float_fields={'pixel_values','input_image_embeds'}
        inputs={k:v.to('cuda',dtype=torch.bfloat16 if k in float_fields else v.dtype)
                for k,v in host.items() if v is not None}
        return inputs,ids

    def forward(self,inputs):
        if self.key=='phi':
            extra={'num_logits_to_keep':1}
        elif self.key=='intern8':
            extra={}
        else:
            extra={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(self.model.forward).parameters else {}
        return self.model(**inputs,use_cache=False,**extra)

    @torch.inference_mode()
    def score(self,row,view,prepared):
        inputs,ids=self.on_device(prepared)
        before={name:self.counts[name] for name in self.runtime}
        started=perf_counter()
        self.vision_key=row['image'] if self.reuse_vision else None
        try:
            logits=self.forward(inputs).logits[:,-1,:].float()
        finally:
            self.vision_key=None
        z=logits[0,ids].cpu().tolist()
        duration=perf_counter()-started
        assert np.isfinite(z).all()
        assert all(self.counts[k]==before[k]+1 for k in before)
        mapping=dict(row['views'][view])
        top=[mapping['ABCD'[i]] for i,v in enumerate(z) if v==max(z)]
        assert set(mapping)==set('ABCD') and set(mapping.values())==set(range(4))
        semantic=[z[next(i for i,a in enumerate('ABCD') if mapping[a]==j)] for j in range(4)]
        return {'sample_id':row['sample_id'],'view':view,'printed_logits':z,'semantic_logits':semantic,
                'letter_map':mapping,'tokens':ids,'top_semantic':top,'forward_seconds':duration,
                'quantized_layers_called':len(before)}

    @torch.inference_mode()
    def convert(self,arm,engineering):
        self.arm=arm
        self.counts=Counter()
        if arm=='BF16':
            return
        if arm not in CORE:
            from qira_v6_formats import formats
            self.runtime,self.qual_path=formats(self,arm,engineering)
        else:
            bits=int(arm[-1]); backend=Marlin()
            self.qual_path=f'Marlin_RTN{bits}_A16'
            receipt=ROOT/'kernel'/f'{self.key}_{arm}_micro.json'
            checked=read(receipt) if receipt.is_file() else {}
            profile=engineering and not (
                checked.get('status')=='PASS' and checked.get('revision')==self.rev
                and checked.get('path')==self.qual_path and checked.get('target_layers')==len(self.names))
            shapes={}
            for name in self.names:
                base=self.model.get_submodule(name)
                packed,back,scales,evidence=implementation(backend,base.weight,base.bias,bits)
                key=(base.in_features,base.out_features,base.bias is not None)
                if profile and key not in shapes:
                    from qira_v55_codec import reconstructed
                    from qira_v6_formats import kernel_trace
                    fixture=torch.zeros((33,base.in_features),device='cuda',dtype=torch.bfloat16)
                    shapes[key]=micro(packed,reconstructed(back,scales,*base.weight.shape),base.bias)|{
                        'cuda_kernel_names':kernel_trace(packed,fixture)}
                parent,leaf=name.rsplit('.',1)
                setattr(self.model.get_submodule(parent),leaf,packed)
                self.runtime[name]=evidence
            if profile:
                save(receipt,
                     {'shape_tests':{str(k):v for k,v in shapes.items()},'tail_and_zero':tail_test(backend,bits),
                      'status':'PASS','revision':self.rev,'path':self.qual_path,'target_layers':len(self.names),
                      'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated()})
        for name in self.runtime:
            def count(_m,_x,_y,key=name):
                self.counts[key]+=1
            self.model.get_submodule(name).register_forward_hook(count)
        assert set(self.runtime)==set(self.names)


def score_partition(reader,src,role,selected=None,extra_layouts=()):
    rows=read(ROOT/'rosters'/f'{src}_{role}.json')['rows']
    subset=set(selected) if selected is not None else None
    rows=[row for row in rows if subset is None or row['sample_id'] in subset]
    layouts=set(extra_layouts)
    views=[(r,q) for r in rows for q in (('R',*LAYOUTS) if r['sample_id'] in layouts else ('R',))]
    folder=ROOT/'scores'/reader.key/src/role/reader.arm
    budget=0
    with ThreadPoolExecutor(max_workers=1) as worker:
        for i in range(0,len(views),32):
            block=views[i:i+32]; dest=folder/f'{i:06d}.json'
            if dest.exists():
                d=read(dest)
                assert d['revision']==reader.rev and d['path']==reader.qual_path
                assert [(x['sample_id'],x['view']) for x in d['rows']]==[(r['sample_id'],q) for r,q in block]
                budget+=len(block)
                continue
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            vision_before=(reader.vision_hits,reader.vision_disk_hits)
            task=worker.submit(reader.prepare,*block[0])
            records=[]
            for j,(row,view) in enumerate(block):
                prepared=task.result()
                if j+1<len(block):
                    task=worker.submit(reader.prepare,*block[j+1])
                records.append(reader.score(row,view,prepared))
            save(dest,{'revision':reader.rev,'path':reader.qual_path,'rows':records,'wall_seconds':perf_counter()-start,
                       'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),
                       'intern_vision_reuse_calls':reader.vision_hits-vision_before[0],
                       'intern_vision_cache_hits':reader.vision_disk_hits-vision_before[1]})
            budget+=len(block)
            print(reader.key,reader.arm,src,role,budget,len(views),flush=True)
    save(folder/'COMPLETE.json',{'revision':reader.rev,'path':reader.qual_path,'endpoints':budget})
    return rows


def raw(folder):
    return [(p,x) for p in sorted(folder.glob('[0-9]*.json')) for x in read(p)['rows']]


def qualify(reader):
    cells={}
    for src in SOURCES:
        key=read(ROOT/'private'/f'{src}_lookup_keys.json')
        score_partition(reader,src,'lookup')
        eng=score_partition(reader,src,'engineering')
        base=ROOT/'scores'/reader.key/src
        lookup=raw(base/'lookup'/reader.arm)
        observed={d['sample_id']:d for _,d in raw(base/'engineering'/reader.arm)}
        correct=sum(d['top_semantic']==[key[d['sample_id']]['gold']] for _,d in lookup)
        assert len(lookup)==16 and len(observed)==32
        reruns=[]
        for row in eng[:4]:
            inputs=reader.prepare(row,'R')
            new=reader.score(row,'R',inputs)
            old=observed[row['sample_id']]
            match=all(old[k]==new[k] for k in ('tokens','printed_logits','semantic_logits','letter_map'))
            reruns.append({'row':row['sample_id'],'exact':match,'score':new})
        reuse=None
        if reader.key=='intern8':
            reader.reuse_vision=True
            before=reader.vision_hits
            row=eng[0]
            ready=reader.prepare(row,'R')
            first=reader.score(row,'R',ready)
            reuse_result=reader.score(row,'R',ready)
            want=observed[row['sample_id']]
            fields=('tokens','printed_logits','semantic_logits','letter_map')
            reuse=reader.vision_hits==before+1 and all(first[k]==reuse_result[k]==want[k] for k in fields)
            reader.reuse_vision=False
        blocks=[read(p) for role in ('lookup','engineering') for p in (base/role/reader.arm).glob('[0-9]*.json')]
        summary=list(observed.values())+[d for _,d in lookup]
        cells[src]={'unique_correct':correct,'bitwise_repeats':sum(x['exact'] for x in reruns),'replay':reruns,
                    'median_forward_seconds':median(x['forward_seconds'] for x in summary),
                    'mean_wall_seconds_per_prompt':sum(x['wall_seconds'] for x in blocks)/len(summary),
                    'peak_allocated_gpu_bytes':max(x['peak_allocated_gpu_bytes'] for x in blocks),
                    'same_image_vision_reuse_bitwise':reuse}
    passed=all(x['unique_correct']>=15 and x['bitwise_repeats']==4 for x in cells.values())
    out={'status':'PASS' if passed else 'HOLD_INTERFACE','revision':reader.rev,'path':reader.qual_path,
         'engine':cells,'layers':reader.runtime,'target_shapes':reader.widths}
    save(ROOT/'qualification'/f'{reader.key}_{reader.arm}.json',out)
    print('QUALIFICATION',reader.key,reader.arm,out['status'],[(s,x['unique_correct'],x['bitwise_repeats']) for s,x in cells.items()],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=MODELS); p.add_argument('arm',choices=CORE+EXT)
    p.add_argument('phase',choices=('load_probe','kernel_probe','engineering','pilot','engineering_pilot','formal'))
    a=p.parse_args()
    if a.arm in EXT:
        assert a.key in ('qwen8','intern8')
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    r=Reader(a.key)
    evidence={'status':'LOADED','revision':r.rev,'target_shapes':r.widths,'runtime':torch.__version__,
              'gpu':torch.cuda.get_device_name(),'bytes':byte_count(r.model),'peak_allocated':torch.cuda.max_memory_allocated()}
    save(ROOT/'load_probes'/f'{a.key}.json',evidence)
    if a.phase=='load_probe':
        return
    if a.phase=='kernel_probe':
        assert a.arm in ('RTN4','RTN8')
        r.convert(a.arm,True)
        print('RTN_KERNEL_PASS',a.key,a.arm,len(r.names),torch.cuda.max_memory_allocated(),flush=True)
        return
    assert read(ROOT/'INPUT_LOCK.json')['status']=='FROZEN'
    evidence_path=ROOT/'qualification'/f'{a.key}_{a.arm}.json'
    engineering=a.phase in ('engineering','engineering_pilot')
    r.convert(a.arm,engineering)
    if engineering:
        qualify(r)
    if a.phase in ('pilot','engineering_pilot','formal'):
        if a.phase=='engineering_pilot' and read(evidence_path)['status']!='PASS':
            return
        qualification=read(evidence_path)
        assert qualification['status']=='PASS' and qualification['path']==r.qual_path
        r.reuse_vision=r.key=='intern8' and all(x.get('same_image_vision_reuse_bitwise') is True
                                                for x in qualification['engine'].values())
        r.vision_persist=r.reuse_vision and a.phase in ('pilot','engineering_pilot')
        if a.phase in ('pilot','engineering_pilot'):
            for src in SOURCES:
                score_partition(r,src,'fit')
                use=read(ROOT/'rosters'/f'{src}_subsets.json').get('power_layouts',[]) if (
                    a.key in ('qwen8','intern8') and a.arm in CORE) else []
                score_partition(r,src,'power',extra_layouts=use)
        else:
            lock=read(ROOT/'FORMAL_DESIGN.json')
            assert lock['status']=='FORMAL_RELEASED' and lock['approved_claims']
            n=lock['common_n']
            for src in lock['scope'][a.key][a.arm]:
                selectors=read(ROOT/'rosters'/f'{src}_subsets.json')
                if a.arm in CORE:
                    selected=[r['sample_id'] for r in read(ROOT/'rosters'/f'{src}_formal.json')['rows'][:n]]
                else:
                    selected=selectors[str(n)]
                layouts=selectors.get('formal_layouts',[]) if (
                    a.key in ('qwen8','intern8') and a.arm in CORE and 'H3' in lock['approved_claims']) else []
                score_partition(r,src,'formal',selected,layouts)


if __name__=='__main__':
    main()
