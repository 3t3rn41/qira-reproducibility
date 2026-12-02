"""Freeze the Gemma VQA v2 cohort using public provenance and historical score coordinates."""
from collections import defaultdict
from pathlib import Path
import re

from PIL import Image
from safetensors import safe_open
from qira_v6_assets import read, save

ROOT = Path('formal/gemma_width_vqa')
FORMAL = ROOT.parent
V62 = FORMAL / 'rank_v62'
V67 = FORMAL / 'rank_v67'
V69 = FORMAL / 'rank_v69'
QWEN = FORMAL / 'qwen_same_method'
PANEL = 'recipe_vqa_v2_target'
REVISION = '093f9f388b31de276ce2de164bdc2081324b9767'
ARMS = ('BF16', 'GPTQ4', 'GPTQ8', 'AWQ4', 'AWQ8')
CALIBRATION_SOURCES = ('vqa_v2', 'vizwiz', 'ai2d', 'chartqa')


def freeze(path, payload):
    if path.exists():
        assert read(path) == payload, path
    else:
        save(path, payload)


def identities(metadata):
    if not isinstance(metadata, dict):
        return set()
    names = set(metadata.get('component_upstream_ids', ())) | set(metadata.get('upstream_ids', ()))
    if metadata.get('source') == 'vqa_v2' and 'image_id' in metadata:
        names.add(f'coco:{int(metadata["image_id"])}')
    asset = metadata.get('asset', ())
    for location in (metadata.get('image', ''), *(asset if isinstance(asset, list) else [asset])):
        for image_id in re.findall(r'COCO_(?:train|val|test)(?:2014|2015)_0*(\d+)\.jpg', str(location), re.I):
            names.add(f'coco:{int(image_id)}')
    return names


def packet(version, name):
    return read(version / 'rosters' / f'{name}.json')['rows']


def score_history():
    archives = sorted(p for p in FORMAL.glob('rank*') if p.is_dir()) + [QWEN]
    scored = defaultdict(set)
    for archive in archives:
        for file in (archive / 'scores').rglob('*.json'):
            value = read(file)
            rows = value.get('rows', []) if isinstance(value, dict) else value
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and isinstance(row.get('sample_id'), str):
                        scored[row['sample_id']].update(identities(row))
    for archive in archives:
        for category in ('media', 'provenance'):
            for file in (archive / category).glob('*.json'):
                value = read(file)
                if isinstance(value, dict):
                    for sample in scored.keys() & value.keys():
                        scored[sample].update(identities(value[sample]))
    return scored, [p.name for p in archives]


def model_gate(calibration):
    model = V62 / 'models/gemma4b'
    staged = read(V62 / 'V62_MODEL_STAGE_QA.json')['gemma4b']
    assert staged['official_revision'] == REVISION and staged['status'] == 'PINNED_FILES_AND_TENSOR_INDEX_PASS'
    index = read(model / 'model.safetensors.index.json')['weight_map']
    names = read(FORMAL / 'rank_v65/FORMAL_LOCK.json')['qualified_configs']['gemma4b']['BF16']['target_names']
    assert len(names) == len(set(names)) == 238
    registered_prefix = 'model.language_model.layers.'
    checkpoint_prefix = 'language_model.model.layers.'
    assert all(name.startswith(registered_prefix) for name in names)
    assert all(f'{checkpoint_prefix}{name.removeprefix(registered_prefix)}.weight' in index for name in names)
    assert all((model / filename).stat().st_size > 0 for filename in set(index.values()))
    recovered = {}
    for arm in ('GPTQ4', 'AWQ4'):
        folder = V67 / 'native/gemma4b' / arm
        original = read(folder / 'PACKED_QUALIFICATION.json')
        assert original['revision'] == REVISION and original['arm'] == arm and original['calibration_ids'] == calibration
        assert original['activation'] == 'BF16' and original['group'] == 128
        assert original['status'] == 'PACKED_ALL_GEMMA_TARGET_LAYERS' and set(original['layers']) == set(names)
        nbytes = 0
        for name in names:
            row = original['layers'][name]
            out_size, in_size = row['shape']
            path = folder / 'packed' / f'{name}.safetensors'
            nbytes += path.stat().st_size
            groups = (in_size + 127) // 128
            fields = {'packed': [out_size, (in_size + 7) // 8], 'scales': [out_size, groups],
                      'zeros': [out_size, groups], 'bias': [out_size]}
            if arm == 'AWQ4':
                fields['factor'] = [in_size]
            with safe_open(str(path), framework='pt', device='cpu') as reader:
                assert set(reader.keys()) == set(fields), name
                assert all(reader.get_slice(k).get_shape() == s for k, s in fields.items()), name
            assert row['integer_unpack_exact'] and row['finite_nonnegative_scales']
        recovered[arm] = {'packed_files': len(names), 'total_bytes': nbytes, 'source': str(folder)}
    return names, recovered


def main():
    roles = read(V69 / 'V69_ROLE_LOCK.json')['recipes']['vqa_v2']
    target = packet(V69, PANEL)
    ids = [row['sample_id'] for row in target]
    assert roles['formal']['panel'] == PANEL and ids == roles['formal']['ids'] and len(set(ids)) == 256
    assert len({row['image_group_id'] for row in target}) == 256
    media = read(V69 / 'media' / f'{PANEL}.json')
    upstream = {}
    for sample in ids:
        group = identities(media[sample])
        assert group and media[sample]['split'] == 'val'
        for name in group:
            assert name not in upstream
            upstream[name] = sample
    excluded, exclusion_counts = {}, {}
    calibration = []
    for source in CALIBRATION_SOURCES:
        tag = f'{source}_common_calibration'
        batch = packet(V62, tag)
        assert len(batch) == 40
        calibration.extend(batch)
        excluded[tag] = read(V62 / 'provenance' / f'{tag}.json')
    natural, pilot = roles['engineering']['panel'], roles['pilot']['panel']
    for name in (*roles['controls'], natural, pilot):
        excluded[name] = read(V69 / 'media' / f'{name}.json')
    qwen_ids = [r['sample_id'] for r in read(QWEN / 'LOCK.json')['sources']['vqa_v2']['target']]
    qwen_media = read(V62 / 'provenance/vqa_v2_common_formal_reserve.json')
    excluded['qwen_width_vqa_v2'] = {i: qwen_media[i] for i in qwen_ids}
    for role, rows in excluded.items():
        shared_ids = set(ids) & rows.keys()
        shared_aliases = set(upstream).intersection(name for row in rows.values() for name in identities(row))
        exclusion_counts[role] = {'samples': len(rows), 'sample_id_overlap': len(shared_ids),
                                   'upstream_alias_overlap': len(shared_aliases)}
    scored, scanned = score_history()
    history_ids = set(ids) & scored.keys()
    history_aliases = {a for aliases in scored.values() for a in aliases if a in upstream}
    unresolved_vqa = sorted(i for i, aliases in scored.items() if not aliases and i.startswith('vqa_v2'))
    assert not list((V69 / 'scores/recipe_formal').rglob(f'{PANEL}*.json'))
    old = read(V69 / 'V69_E2_RESULT.json')
    old_key_reads = old.get('target_keys_read', old.get('power', {}).get('target_keys_read'))
    audits = {'archive_names': scanned, 'historical_scored_ids': len(scored),
              'historical_ids_with_aliases': sum(bool(x) for x in scored.values()),
              'unresolved_vqa_v2_score_ids': unresolved_vqa, 'historical_target_id_overlap': sorted(history_ids),
              'historical_upstream_alias_overlap': sorted(history_aliases), 'excluded_role_checks': exclusion_counts,
              'original_e2_target_keys_read': old_key_reads, 'target_components': len(ids)}
    save(ROOT / 'ROLE_AUDIT.json', audits)
    assert not history_ids and not history_aliases, audits
    assert all(v['sample_id_overlap'] == v['upstream_alias_overlap'] == 0 for v in exclusion_counts.values()), audits
    assert not unresolved_vqa, unresolved_vqa[:20]
    assert old_key_reads == old['target_scores'] == 0
    names, recover = model_gate([row['sample_id'] for row in calibration])
    controls = {p: packet(V69, p) for p in roles['controls']}
    engineering = packet(V69, natural)
    assert list(map(len, controls.values())) == [16, 16] and len(engineering) == 32
    for row in [*calibration, *engineering, *target, *(r for b in controls.values() for r in b)]:
        with Image.open(row['image']) as image:
            image.verify()
    freeze(ROOT / 'LOCK.json', {'arm_order': list(ARMS), 'revision': REVISION, 'panel': PANEL,
          'source': 'vqa_v2', 'image_count': 256, 'targets': target, 'target_provenance': media,
          'controls': controls, 'engineering': {natural: engineering}, 'calibration': calibration,
          'calibration_sources': list(CALIBRATION_SOURCES), 'target_layers': names, 'recover_w4': recover,
          'group': 128, 'activation_dtype': 'BF16', 'batch': 1, 'bootstrap_seed': 2026112243,
          'bootstrap_reps': 10000, 'percentiles': [.0125, .9875], 'control_min_correct': 15,
          'scoring_path': 'same_code_BF16_dense', 'tie_tolerance': 0.0,
          'key_custody': 'release after scoring phase sealed for all five arms'})
    print('FROZEN', len(ids), len(calibration), len(names), 'historical IDs', len(scored), flush=True)


if __name__ == '__main__':
    main()
