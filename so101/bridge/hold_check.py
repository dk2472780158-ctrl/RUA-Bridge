"""Find continuous low-drift intervals in passive recordings, without driving hardware."""
import json
from pathlib import Path
import sys


def bounds(cfg,sw):
    ids=list(range(1,7))
    if [a['id'] for a in cfg]!=ids or [a['id'] for a in sw]!=ids:
        raise ValueError('Unexpected axis order')
    limits=[(max(a['minimum'],b['soft_min']),min(a['maximum'],b['soft_max']))
            for a,b in zip(cfg,sw)]
    if not all(0<=lo<hi<=4095 for lo,hi in limits):
        raise ValueError('Invalid ranges')
    return limits


class Hold:
    def __init__(self,limits,axes=range(6),span=3):
        self.limits=limits
        self.axes=tuple(axes)
        self.span=span
        self.buffer=[]
        self.longest=None
        self.prev=None

    def add(self,row):
        t=row['start_ms']
        q=row['raw_ticks']
        if (row['model']!=777 or row['torque_enable']!=[0]*6 or len(q)!=6
                or not all(type(x)==int and 0<=x<4096 for x in q)
                or (self.prev is not None and t<=self.prev)):
            raise ValueError('Invalid observation')
        if self.prev is not None and t-self.prev>300:
            self.buffer.clear()
        self.prev=t
        if any(not self.limits[i][0]<=q[i]<=self.limits[i][1] for i in self.axes):
            self.buffer.clear()
            return None
        if self.span is not None:
            for j in range(len(self.buffer)-1,-1,-1):
                if any(abs(self.buffer[j][1][i]-q[i])>self.span for i in self.axes):
                    del self.buffer[:j+1]
                    break
        self.buffer.append((t,q))
        duration=t-self.buffer[0][0]
        if not self.longest or duration>self.longest['duration_ms']:
            self.longest=dict(start_ms=self.buffer[0][0],end_ms=t,duration_ms=duration,
                              samples=len(self.buffer),end_ticks=q)
        return duration


def analyze(rows,limits):
    groups={'inside':Hold(limits,span=None),'elbow':Hold(limits,[2]),'all_axes':Hold(limits)}
    for r in rows:
        for h in groups.values():
            h.add(r)
    report={}
    for key,h in groups.items():
        if h.longest:
            h.longest['start_s']=(h.longest['start_ms']-rows[0]['start_ms'])/1000
            h.longest['end_s']=(h.longest['end_ms']-rows[0]['start_ms'])/1000
        report[key]=h.longest
    report['stable_candidate']=bool(groups['all_axes'].longest and groups['all_axes'].longest['duration_ms']>=900)
    report['motion_allowed']=False
    return report


if __name__=='__main__':
    from elbow_backup import verify
    folder=Path(sys.argv[1])
    cfg=verify(folder)
    sw=json.loads((folder/'so101-calibration-v1.json').read_text())['joints']
    limits=bounds(cfg['axes'],sw)
    for file in folder.glob('passive-*.jsonl'):
        if not file.stem.removeprefix('passive-').isdigit(): continue
        rows=[json.loads(x) for x in file.read_text().splitlines()]
        report=analyze(rows,limits)
        print(report)
        file.with_suffix('.holds.json').write_text(json.dumps(report,indent=2))
