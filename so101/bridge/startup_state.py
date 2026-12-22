"""Classify recorded states and simulated traces only. Never enable a motor."""
from math import isfinite


def classify(ticks, axes, cfg=None):
    ids=list(range(1,7))
    if len(ticks)!=6 or [a['id'] for a in axes]!=ids or (
            cfg is not None and [a['id'] for a in cfg]!=ids):
        raise ValueError('Expected six ordered axes')
    sweep,work,config=[],[],[]
    for i,(x,a) in enumerate(zip(ticks,axes)):
        if (type(x) is not int or not 0<=x<=4095 or
                not 0<=a['raw_min']<=a['soft_min']<a['soft_max']<=a['raw_max']<=4095):
            raise ValueError('Invalid measurement or range')
        if not a['raw_min']<=x<=a['raw_max']:
            sweep.append(i+1)
        if not a['soft_min']<=x<=a['soft_max']:
            work.append(i+1)
        if cfg is not None:
            c=cfg[i]
            if not 0<=c['minimum']<c['maximum']<=4095:
                raise ValueError('Invalid configured range')
            if not c['minimum']<=x<=c['maximum']:
                config.append(i+1)
    state=('outside_sweep' if sweep else 'outside_config' if config else
           'parked_band' if work else 'work_band')
    return dict(band=state,outside_sweep=sweep,outside_work=work,
                outside_config=config if cfg is not None else None,motion_allowed=False)


def assess_trace(start,trace,axes,cfg):
    """Outside work range, distance to it may only decrease. Require final entry."""
    report=classify(start,axes,cfg)
    def result(reason,step=None,axis=None):
        return dict(report,trace_result=reason,step=step,axis=axis)
    if report['outside_sweep'] or report['outside_config']:
        return result('invalid_start')
    last=None
    for k,row in enumerate(trace):
        if len(row)!=6 or any(not isfinite(v) for v in row):
            raise ValueError('Malformed trace')
        gaps=[]
        for i,(v,a,c) in enumerate(zip(row,axes,cfg)):
            if not max(a['raw_min'],c['minimum'])<=v<=min(a['raw_max'],c['maximum']):
                return result('range_exit',k,i+1)
            gap=max(0,a['soft_min']-v,v-a['soft_max'])
            if last is not None and gap>last[i]+1e-6:
                return result('outward_drift',k,i+1)
            gaps.append(gap)
        if k==0 and any(abs(v-x)>1e-6 for v,x in zip(row,start)):
            return result('start_mismatch')
        last=gaps
    if last is None or any(last):
        return result('no_entry')
    return result('entered_work_band')


def goal_check(record):
    q=record['raw_ticks']
    target=record['stored_goals']
    after=record['after']
    if (len(q)!=6 or len(target)!=6 or len(after['raw_ticks'])!=6 or
            record['model']!=777 or after['model']!=777 or
            not all(type(x) is int and 0<=x<=4095 for x in q+target+after['raw_ticks'])):
        raise ValueError('Invalid goal readback')
    blockers=[]
    if record['enable_before']!=[0]*6 or record['enable_after']!=[0]*6:
        blockers.append('not_passive')
    if after['raw_ticks']!=q:
        blockers.append('pose_changed')
    delta=[t-x for t,x in zip(target,q)]
    if any(delta):
        blockers.append('stored_goal_mismatch')
    return dict(delta=delta,blockers=blockers,motion_allowed=False)
