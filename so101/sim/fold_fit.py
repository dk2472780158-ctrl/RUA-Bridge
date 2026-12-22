"""Offline falsification of candidate mappings, never a motor calibration."""
from fold_geometry import ROOT, np, mj, json, current, check
from startup_audit import pairs, scan


def load_data(folder):
    rows=[json.loads(s) for s in next(folder.glob('passive-*[0-9].jsonl')).read_text().splitlines()]
    if not rows or any(r['torque_enable']!=[0]*6 or r['model']!=777 for r in rows):
        raise ValueError('Unexpected recording')
    return np.array([r['raw_ticks'][:5] for r in rows])


def project(raw,limits,model,cap=None):
    lo,hi=limits.T
    if not np.all((lo<hi)&(raw>=0)&(raw<=4095)):
        raise ValueError('Invalid sweep')
    q=np.radians((raw-(lo+hi)/2)*360/4095)
    if cap is not None:
        # Explicit hypothesis only. Never silently clip observations.
        q[...,1:3]=((raw[...,1:3]-lo[1:3])/(hi-lo)[1:3]*
                    ([model.jnt_range[1,1],cap]-model.jnt_range[1:3,0])+model.jnt_range[1:3,0])
    return q


def assess(b,qs):
    m,d=b.m,b.reset()
    groups=pairs(m)
    robot={i for i,_ in groups['desk']}|set(np.flatnonzero(m.geom_bodyid==m.body('base_link').id))
    obstacle={j:name for name,ids in groups.items() for _,j in ids}
    counts=dict(self_collision=0,desk=0,blocks_or_tray=0,outside_model=0)
    lo,hi=m.jnt_range[:5].T
    for q in qs:
        d.qpos[:5]=q
        mj.mj_forward(m,d)
        flags=set()
        if np.any((q<lo)|(q>hi)):
            flags.add('outside_model')
        for c in d.contact:
            if c.dist>=0:
                continue
            i,j=c.geom
            if j in robot:
                i,j=j,i
            if i not in robot:
                continue
            if j in robot:
                flags.add('self_collision')
            elif j in obstacle and m.body(m.geom_bodyid[i]).name!='base_link':
                flags.add('desk' if obstacle[j]=='desk' else 'blocks_or_tray')
        for flag in flags:
            counts[flag]+=1
    return counts


def run():
    root=ROOT/'field/calibration-backups'
    train,test=[root/s for s in ('1797961858833','1797962044582')]
    session=ROOT/'field/mac-sessions/b7e30486-0b3e-4de2-a7b1-6dde7e2a8a32'
    data=[load_data(train),load_data(test)]
    axes=json.loads((train/'so101-calibration-v1.json').read_text())['joints'][:5]
    if axes!=json.loads((test/'so101-calibration-v1.json').read_text())['joints'][:5]:
        raise ValueError('Sweep changed')
    limits=np.array([[a['raw_min'],a['raw_max']] for a in axes])
    raw=np.array(json.loads((session/'observation.json').read_text())['raw_ticks'][:5])
    b=current()
    m=b.m
    if [a['name'] for a in axes]!=[m.joint(i).name for i in range(5)]:
        raise ValueError('Joint order')
    # Largest elbow endpoint on a 0.25 degree grid with no model self contacts on train.
    for deg in np.arange(96.75,79.99,-.25):
        cap=np.radians(deg)
        q=project(data[0],limits,m,cap)
        # Early rejection on a subset. Always verify the entire train set before accepting.
        if assess(b,q[np.argsort(data[0][:,2])[-8:]])['self_collision']:
            continue
        result=assess(b,q)
        if not result['self_collision'] and not result['outside_model']:
            break
    else:
        raise ValueError('No feasible endpoint')
    out=dict(motion_allowed=False,calibration_verified=False,
             assumptions='Previous sweep to model shoulder endpoints and model elbow minimum. Fit elbow maximum on first run only. Jaw fixed at 0.35 rad. Historical layout unverified.',
             endpoint_deg=float(deg),cases={})
    for label,value in [('baseline',None),('candidate',cap),('exploratory_upper_90',np.radians(90.))]:
        q=project(raw,limits,m,value)
        row=dict(train=assess(b,project(data[0],limits,m,value)),
                 test=assess(b,project(data[1],limits,m,value)),
                 paired=scan(b,pairs(m),q),parts=check(b,q))
        out['cases'][label]=row
        print(label, None if value is None else np.degrees(value),row['train'],row['test'],row['paired']['active_self_contacts'],row['paired']['sampled_overlap'],row['parts'])
    (session/'fold-fit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
