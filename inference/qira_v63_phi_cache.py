"""Reuse bit-identical Phi image embeddings across frozen precision arms."""
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch

from qira_v63_roles import OLD, ROOT, read, save


class ImageEmbeddingCache:
    def __init__(self, engine):
        self.engine = engine
        self.path = Path('/dev/shm/qira_v63_phi_embeddings') / engine.rev
        self.path.mkdir(parents=True, exist_ok=True)
        self.sample = None
        self.enabled = True
        self.hits = self.writes = self.skipped = 0
        [self.image] = [m for name, m in engine.model.named_modules() if name.endswith('.image_embed')]
        self.original_image = self.image.forward
        self.original_score = engine.score
        self.image.forward = self.cached_image
        engine.score = self.scored

    def scored(self, row, view, prepared):
        assert view == 'R'
        self.sample = row['sample_id']
        try:
            return self.original_score(row, view, prepared)
        finally:
            self.sample = None

    def cached_image(self, *, input_ids, input_embeds, image_sizes=None, **kwargs):
        if not self.enabled or self.sample is None:
            return self.original_image(input_ids=input_ids, input_embeds=input_embeds, image_sizes=image_sizes, **kwargs)
        target = self.path/f'{self.sample}.safetensors'
        assert input_embeds.ndim >= 4 and input_embeds.numel()
        mask = kwargs.get('image_attention_mask')
        guard = {'ids': input_ids.detach().cpu().contiguous(), 'size': image_sizes.detach().cpu().contiguous(),
                 'pixel_shape': torch.tensor(input_embeds.shape),
                 'mask': mask.detach().cpu().contiguous() if mask is not None else torch.empty(0, dtype=torch.bool)}
        if target.is_file():
            data = load_file(target, device='cpu')
            if all(key in data and torch.equal(data[key], value) for key, value in guard.items()) and data['output'].dtype == torch.bfloat16:
                self.hits += 1
                return data['output'].to(device=input_embeds.device)
            self.skipped += 1
            return self.original_image(input_ids=input_ids, input_embeds=input_embeds, image_sizes=image_sizes, **kwargs)
        value = self.original_image(input_ids=input_ids, input_embeds=input_embeds, image_sizes=image_sizes, **kwargs)
        if value.dtype == torch.bfloat16 and free_bytes(self.path) > value.numel()*2 + 2*2**30:
            temp = target.with_suffix('.tmp')
            save_file({**guard, 'output': value.detach().cpu().contiguous()}, temp)
            temp.replace(target)
            self.writes += 1
        return value

    def verify(self, arm):
        rows = read(OLD/'rosters/textvqa_common_engineering.json')['rows']
        evidence = []
        for row in rows:
            ready = self.engine.prepare(row, 'R')
            self.enabled = False
            direct = self.engine.score(row, 'R', ready)
            self.enabled = True
            if not (self.path/f'{row["sample_id"]}.safetensors').is_file():
                self.engine.score(row, 'R', ready)
            hits = self.hits
            cached = self.engine.score(row, 'R', ready)
            fields = ('semantic_logits', 'printed_logits', 'letter_map', 'tokens', 'quantized_layers_called')
            same = all(direct[field] == cached[field] for field in fields) and self.hits == hits+1
            evidence.append({'id': row['sample_id'], 'exact': same, 'direct_seconds': direct['forward_seconds'],
                             'cached_seconds': cached['forward_seconds']})
            if not same:
                self.enabled = False
                break
        receipt = {'status': 'PASS_EXACT_32' if self.enabled else 'HOLD_CACHE_USE_ORIGINAL', 'arm': arm,
                   'checkpoints': evidence, 'same_frozen_input_ids_image_sizes_and_bf16': True,
                   'hits_in_test': self.hits, 'writes_in_test': self.writes}
        save(ROOT/'cache_qa'/f'{arm}.json', receipt)
        print('PHI_EMBEDDING_CACHE', arm, receipt['status'], len(evidence), flush=True)

    def finish(self, arm):
        save(ROOT/'cache_qa'/f'{arm}_USAGE.json', {'cached_forwards_including_qa': self.hits, 'written': self.writes,
             'mismatched_cache_inputs_fell_back_to_live_image_encoder': self.skipped,
             'image_encoder_cache_enabled': self.enabled})


def free_bytes(path):
    return shutil.disk_usage(path).free
