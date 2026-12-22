"""Offline comparison of field summaries. Does not open any device."""
from pathlib import Path
import json
import hashlib
base = Path(__file__).resolve().parents[1] / 'field'
def load(path, digest=None):
    data=(base/path).read_bytes()
    if digest and hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Not the expected Windows snapshot: '+path)
    return json.loads(data.decode('utf-8-sig'))
c=load('so101-calibration-v1.json','d52646ad3e47adc56e0e74fbe4055315354fe57d0e636ac117e2acf1861245e9')
s=load(c['source_sweep'],'9d9dbd1498066f62ceeb0e4c13bc326e933a76b19747cf071e87c4f2e087af05')
assert c['sample_frames']==s['sample_frames']==2849
assert len(c['joints'])==len(s['axes'])==6
for i,(a,b) in enumerate(zip(c['joints'],s['axes']),1):
    assert i==a['id']==b['id'] and a['name']==b['joint']
    assert a['raw_min']<=a['soft_min']<a['soft_max']<=a['raw_max']
    print(i,a['name'],a['soft_min'],a['soft_max'],'zero',b.get('zero_ticks'),
          'range differences', [k for k in ['raw_min','raw_max','soft_min','soft_max'] if a[k]!=b[k]])
print('Motor ranges only. Model mapping and motion NOT approved.')
