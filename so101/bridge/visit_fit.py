"""Offline diagnostics only. Reference measurements must be external to encoders."""
import json
import numpy as np


def fit_axis(rows, key):
    points=[]
    for r in rows:
        if r.get(key) is None:
            continue
        if (not str(r.get('source') or '').strip() or r['role'] not in ('fit','check')
                or r['source'].strip().lower() in ('target','command','ticks','encoder')):
            raise ValueError('需要独立参考来源与拟合或复验标记')
        x,y=r['ticks'],r[key]
        if not np.isfinite([x,y]).all() or (key=='width_mm' and y<0):
            raise ValueError('无效参考数据')
        points.append((x,y,r['role']))
    train=sorted((x,y) for x,y,k in points if k=='fit')
    test=[(x,y) for x,y,k in points if k=='check']
    if len(train)<2 or not test:
        return dict(status='missing',fit=len(train),check=len(test))
    x,y=np.array(train).T
    if min(np.diff(x))<12 or not (np.all(np.diff(y)>0) or np.all(np.diff(y)<0)):
        return dict(status='inconsistent_references')
    if any(not x[0]<v<x[-1] or min(abs(x-v))<12 for v,_ in test):
        return dict(status='need_distinct_interior_check')
    if key=='angle_deg':
        slope,intercept=np.polyfit(x,y,1)
        pred=lambda t:slope*t+intercept
        diag=dict(deg_per_tick=float(slope),zero_tick_estimate=float(-intercept/slope),
                  zero_extrapolated=not bool(min(y)<=0<=max(y)))
    else:
        pred=lambda t:np.interp(t,x,y)
        diag=dict(width_curve=train)
    return dict(status='review_only',max_check_error=float(max(abs(pred(t)-v) for t,v in test)),
                **diag)


def evaluate(folder,poses):
    path=folder/'references.json'
    if not path.exists():
        template=[dict(index=p['index'],axis=i,role=None,source=None,
                       **{'angle_deg' if i<6 else 'width_mm':None})
                  for p in poses for i in range(1,7)]
        path.write_text(json.dumps(template,indent=2))
    lookup={p['index']:p for p in poses}
    by_axis=[[] for _ in range(6)]
    seen=set()
    for r in json.loads(path.read_text()):
        i,j=r['index'],r['axis']
        if i not in lookup or j not in range(1,7) or (i,j) in seen:
            raise ValueError('无效或重复的参考编号')
        seen.add((i,j))
        by_axis[j-1].append(dict(r,ticks=lookup[i]['median_ticks'][j-1]))
    return [fit_axis(rows,'angle_deg' if i<5 else 'width_mm') for i,rows in enumerate(by_axis)]
