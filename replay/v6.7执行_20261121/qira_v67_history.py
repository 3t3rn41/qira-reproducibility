"""Read back historical evidence and independently rerun human-vote accounting."""
from pathlib import Path
import json
import sys
import tarfile
import numpy as np

HERE=Path(__file__).resolve().parent
V66=next(HERE.parent.glob('v6.6执行_*'))
sys.path.insert(0,str(V66))
import qira_v66_voting as replay


def write(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    names=['V66_E1_RESULT.json','V66_E3_RESULT.json','V66_E4_RESULT.json','V66_LOOKUP_AUDIT.json',
           'V66_INDEPENDENT_AUDIT.json','V66_REMOTE_EVIDENCE.tar.gz']
    with tarfile.open(V66/'V66_EVIDENCE.tar.gz','r:gz') as z:
        for n in names:
            with z.extractfile(n) as f:
                assert f.read()==(V66/n).read_bytes(),n
    prior=json.loads((V66/'V66_E4_RESULT.json').read_bytes())
    dev=json.loads((V66/'V66_E1_RESULT.json').read_bytes())['single_source_pilot']['vizwiz']
    assert dev['details']['images']==128 and dev['details']['stable_effective']['n']==101
    results={}
    replay.put=lambda n,o:results.update({n:o})
    replay.run()
    vote=results['V66_E4_RESULT.json']
    np.testing.assert_allclose(vote['macro']['point'],prior['macro']['point'],atol=1e-15)
    np.testing.assert_allclose(vote['macro']['historical_one_sided_98_75_lower'],
                               prior['macro']['historical_one_sided_98_75_lower'],atol=1e-15)
    assert vote['historical_S']=='PASS' and vote['historical_P']=='FAIL'
    write('V67_HISTORICAL_VOTES.json',vote)
    write('V67_HISTORY_READBACK.json',{'status':'PASS','v66_archive_members_byte_verified':names,
          'v65_formal_recalculation':results['V66_V65_READBACK.json'],
          'v66_gemma_vizwiz_pilot':{'n':128,'effective':101,'effect':dev['effect']},
          'v66_qwen_initial_failure':json.loads((V66/'V66_QUALIFICATION.json').read_bytes())
                                      ['qualified_cells']['qualification/qwen8/RTN4/vizwiz.json']['failure_stage']})
    print('HISTORY_REPLAY_PASS',vote['macro']['point'])


if __name__=='__main__':
    main()
