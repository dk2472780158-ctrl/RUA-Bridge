"""Record operator-confirmed landmarks without overwriting automatic labels."""
from pathlib import Path
import json
from vision import FIELD


def review():
    f=FIELD/'teach-red/1797964568406316000'
    rows=[json.loads(s) for s in (f/'passive.jsonl').read_text().splitlines()]
    if not all(r['torque_enable']==[0]*6 and r['model']==777 for r in rows):
        raise ValueError('Unexpected passive recording')
    wp=json.loads((f/'candidates.json').read_text())['waypoints']
    ordered=sorted(wp.values(),key=lambda x:x['end_ms'])
    if len(ordered)!=4:
        raise ValueError('Expected four pauses')
    for w in ordered:
        if not any(r['end_ms']==w['end_ms'] and r['raw_ticks']==w['raw_ticks'] for r in rows):
            raise ValueError('Missing evidence')
    full,crop=[json.loads((f/name).read_text()) for name in ('tray-verify.json','tray-crop-verify.json')]
    result=dict(operator_labels={'at_red':ordered[2],'above_tray':ordered[3]},
                unconfirmed=ordered[:2],frames=len(rows),
                delta_ticks=[b-a for a,b in zip(ordered[2]['raw_ticks'],ordered[3]['raw_ticks'])],
                full_frame_outputs=full['answers'],tray_crop_outputs=crop['answers'],
                independent_projection=[crop[k]['inside_projection'] for k in ('before','after')],
                confirmed_release=False,motion_allowed=False,autonomous_success=False)
    (f/'reviewed.json').write_text(json.dumps(result,indent=2))
    print(result['delta_ticks'])


if __name__=='__main__':
    review()
