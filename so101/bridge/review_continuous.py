"""Align camera receipt times and read-only joint samples. Not hardware sync."""
from pathlib import Path
import json
import sys
import numpy as np


def review(folder):
    def load(name):
        return [json.loads(line) for line in (folder/name).read_text().splitlines()]
    rows=load('passive.jsonl')
    frames=load('frames.jsonl')
    if not rows or any(r['model']!=777 or r['torque_enable']!=[0]*6 or
                       r['motion_command_sent'] is not False for r in rows):
        raise ValueError('Invalid passive state')
    t=np.array([r['mac_s'] for r in rows])
    q=np.array([r['raw_ticks'] for r in rows])
    if len(rows)<2 or q.shape!=(len(rows),6) or np.any(np.diff(t)<=0):
        raise ValueError('Invalid sequence')
    cameras={k:[r for r in frames if r['role']==k] for k in ('fixed','wrist')}
    def sample(i):
        pair={}
        for role,records in cameras.items():
            if not records: continue
            near=min(records,key=lambda r:abs(t[i]-r['mac_received_s']))
            dt=near['mac_received_s']-t[i]
            if abs(dt)<=.35:
                pair[role]=dict(file=near['file'],receipt_offset_ms=round(dt*1000,1))
        return dict(t=round(t[i]-t[0],3),ticks=q[i].tolist(),views=pair)
    stable=[]
    start=0
    for end in range(1,len(t)+1):
        if end==len(t) or t[end]-t[end-1]>.25 or np.max(np.ptp(q[start:end+1],axis=0))>5:
            if t[end-1]-t[start]>=.85:
                stable.append(dict(duration_s=round(t[end-1]-t[start],3),**sample((start+end-1)//2)))
            start=end
    changes=[]
    for i in range(1,len(t)):
        delta=int(q[i,5]-q[i-1,5])
        if abs(delta)<4: continue
        if not changes or t[i]-t[changes[-1][1]]>.35 or delta*changes[-1][2]<0:
            changes.append([i-1,i,delta])
        else:
            changes[-1][1]=i
            changes[-1][2]+=delta
    events=[dict(before=sample(i),after=sample(j),delta=int(q[j,5]-q[i,5])) for i,j,_ in changes
            if abs(q[j,5]-q[i,5])>=10]
    report=dict(count=len(t),duration_s=round(t[-1]-t[0],3),peak_gap_s=round(max(np.diff(t)),3),
                cameras={k:len(v) for k,v in cameras.items()},start=sample(0),end=sample(-1),
                jaw_range=[int(q[:,5].min()),int(q[:,5].max())],jaw_events=events,
                pauses=stable,hardware_sync=False,grasp_verified=False,motion_allowed=False)
    (folder/'timeline.json').write_text(json.dumps(report,indent=2))
    if __package__:
        from .teach_view import render
    else:
        from teach_view import render
    render(folder, [sample(i) for i in range(len(t))], events)
    return report


if __name__=='__main__':
    r=review(Path(sys.argv[1]))
    print(r['count'],r['duration_s'],r['cameras'],r['jaw_range'])
    for s in r['pauses']: print(s['t'],s['duration_s'],s['ticks'])
    for e in r['jaw_events']: print(e['before']['t'],e['delta'])
