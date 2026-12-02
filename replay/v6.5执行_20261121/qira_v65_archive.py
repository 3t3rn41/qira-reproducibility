"""Load only v6.4's released formal panels and verify score coverage."""
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np

HERE=Path(__file__).resolve().parent
PREV=next(HERE.parent.glob('v6.4执行_*'))
sys.path.insert(0,str(PREV))
from qira_v64_votes import inner_doc

CORE=('BF16','RTN4','RTN8')
MODELS=('qwen8','phi')
HUMAN=('vqa_v2','vizwiz','textvqa')


def write(name,payload):
    target=HERE/name
    stage=target.with_suffix('.tmp')
    stage.write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    stage.replace(target)


class ReleasedPanel:
    def __init__(self):
        self.index=defaultdict(dict)
        archive=next(PREV.glob('V64_EVIDENCE_*.tar.gz'))
        payload={}
        with tarfile.open(archive,'r|gz') as stream:
            for member in stream:
                path=PurePosixPath(member.name)
                if not member.isfile() or path.suffix!='.json':
                    continue
                if path.name in ('FORMAL_LOCK.json','RELEASED_KEYS.json','KEY_RELEASE.json',
                                 'PRIMARY_RESULT.json','MECHANISM_RESULT.json','INDEPENDENT_AUDIT.json'):
                    payload[path.name]=inner_doc(stream,member)
                parts=path.parts
                if len(parts)!=5 or parts[:2]!=('scores','formal') or parts[2] not in MODELS:
                    continue
                _,_,model,arm,_=parts
                if arm not in CORE:
                    continue
                panel=path.stem.rsplit('_',1)[0]
                slot=self.index[panel,model,arm]
                for row in inner_doc(stream,member)['rows']:
                    ident=row['sample_id']
                    score=np.asarray(row['semantic_logits'])
                    assert row['view']=='R' and ident not in slot and score.shape==(4,) and np.isfinite(score).all()
                    np.testing.assert_array_equal(score[[row['letter_map'][a] for a in 'ABCD']],row['printed_logits'])
                    assert len(set(row['tokens']))==4
                    slot[ident]=score
        self.lock=payload['FORMAL_LOCK.json']
        self.keys=payload['RELEASED_KEYS.json']
        self.primary=payload['PRIMARY_RESULT.json']
        self.mechanism=payload['MECHANISM_RESULT.json']
        assert payload['KEY_RELEASE.json']['status']=='ALL_REGISTERED_PREDICTIONS_VALIDATED'
        assert payload['INDEPENDENT_AUDIT.json']['status']=='PASS'

    def cohort(self,source,branch,models=MODELS):
        spec=self.lock['branches'][branch][source]
        panel,n=spec['panel'],spec['n']
        ids=self.lock['predictions'][panel][models[0]]['BF16'][:n]
        assert len(ids)==len(set(ids))==n
        for m in models:
            for arm in CORE:
                assert ids==self.lock['predictions'][panel][m][arm][:n]
                assert set(ids)<=self.index[panel,m,arm].keys()
        z=np.array([[[self.index[panel,m,arm][ident] for arm in CORE] for m in models] for ident in ids])
        return ids,z,{ident:self.keys[panel][ident] for ident in ids}
