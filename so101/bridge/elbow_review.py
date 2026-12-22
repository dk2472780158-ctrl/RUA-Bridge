"""Compare observed elbow excursion and recorded limits without touching hardware."""
import json
import sys
from pathlib import Path
from elbow_backup import verify


def review(folder):
    cfg=verify(folder)
    hist=json.loads((folder/'so101-calibration-v1.json').read_text())['joints'][2]
    after=json.loads((folder/'after.json').read_text())
    logs=[p for p in folder.glob('passive-*.jsonl') if p.stem.removeprefix('passive-').isdigit()]
    if len(logs)!=1:
        raise ValueError('Need one recording per backup')
    rows=[json.loads(line) for line in logs[0].read_text().splitlines()]
    if len(rows)<2 or any(r['torque_enable']!=[0]*6 or r['model']!=777 for r in rows+[after]):
        raise ValueError('Incomplete or unexpected device state')
    q=[r['raw_ticks'][2] for r in rows]
    t=[r['start_ms'] for r in rows]
    if any(b<=a for a,b in zip(t,t[1:])):
        raise ValueError('Unordered timestamps')
    limits=cfg['axes'][2]
    lo,hi=hist['soft_min'],hist['soft_max']
    low=q.index(min(q))
    periods=[]
    start=None
    for i,x in enumerate(q):
        if lo<=x<=hi:
            if start is None or t[i]-t[i-1]>300: start=i
            periods.append((t[i]-t[start],start,i))
        else:
            start=None
    longest=max(periods,default=(0,0,0))
    return dict(count=len(q),duration_s=(t[-1]-t[0])/1000,peak_gap_ms=max(b-a for a,b in zip(t,t[1:])),
                observed=[min(q),max(q)],old_scan=[hist['raw_min'],hist['raw_max']],
                configured=[limits['minimum'],limits['maximum']],software=[lo,hi],
                first=q[0],minimum_at_s=(t[low]-t[0])/1000,last=q[-1],post_read=after['raw_ticks'][2],
                longest_inside_soft_s=longest[0]/1000,
                independent_angle_available=False,motion_allowed=False,write_performed=False)


if __name__=='__main__':
    p=Path(sys.argv[1])
    out=review(p)
    print(out)
    (p/'elbow-review.json').write_text(json.dumps(out,indent=2))
