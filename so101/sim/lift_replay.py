"""Offline dynamics from recorded poses. No hardware transport or command export."""
from fold_fit import ROOT, json, current, mj, np, project
from startup_audit import pairs
import sys
sys.path.insert(0,str(ROOT/'bridge'))
from startup_state import assess_trace


def trial(b,start,goal,ideal_bias=False,observed=None):
    m,d=b.m,b.reset()
    d.qpos[:6]=start
    d.ctrl[:]=start
    mj.mj_forward(m,d)
    groups=pairs(m)
    arm={i for i,_ in groups['desk']}
    base=set(np.flatnonzero(m.geom_bodyid==m.body('base_link').id))
    names={j:k for k,v in groups.items() for _,j in v}
    hits={}
    outside=set()
    lo,hi=m.jnt_range[:6].T
    err=[]
    # Track several points along the line between pitch axes, not a modeled support.
    fractions=np.array([.1,.25,.5,.75,.9])[:,None]
    body=d.body('lower_arm_link')
    anchors=d.xanchor[2]+fractions*(d.xanchor[3]-d.xanchor[2])
    local=(anchors-body.xpos)@body.xmat.reshape(3,3)
    heights=[]
    for i in range(round(4/b.dt)+1):
        t=i*b.dt
        u=min(t/3.5,1.)
        d.ctrl[:]=start+(goal-start)*(u**3*(10-15*u+6*u*u))
        mj.mj_forward(m,d)
        if not np.isfinite(d.qpos).all():
            raise ValueError('Divergent dynamics')
        outside.update((np.flatnonzero((d.qpos[:6]<lo)|(d.qpos[:6]>hi))+1).tolist())
        if observed is not None:
            observed.append(d.qpos[:6].copy())
        heights.append((local@body.xmat.reshape(3,3).T+body.xpos)[:,2])
        for c in d.contact:
            a,z=c.geom
            if z in arm:
                a,z=z,a
            if a not in arm or c.dist>=0:
                continue
            label='self' if z in arm|base else names[z]
            hits.setdefault(label,round(t,4))
        err.append(float(np.max(abs(d.ctrl[:5]-d.qpos[:5]))))
        if ideal_bias:
            d.qfrc_applied[:5]=d.qfrc_bias[:5]
        if i<round(4/b.dt):
            mj.mj_step(m,d)
    delta=(np.asarray(heights)-heights[0])*1000
    return dict(ideal_bias=ideal_bias,first_contact_s=hits,model_limit_ids=sorted(outside),
                forearm_axis_fractions=fractions[:,0].tolist(),
                min_height_change_mm=delta.min(0).round(3).tolist(),
                height_change_at_1s_mm=delta[round(1/b.dt)].round(3).tolist(),
                peak_arm_error_deg=round(float(np.degrees(max(err))),3),
                end_arm_error_deg=round(float(np.degrees(err[-1])),3))


def tail_pose(folder):
    path,=folder.glob('passive-*[0-9].jsonl')
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    t=rows[-1]['start_ms']
    tail=[r for r in rows if t-r['start_ms']<=2500]
    dt=np.diff([r['start_ms'] for r in tail])
    if (len(tail)<10 or t-tail[0]['start_ms']<2000 or np.any((dt<=0)|(dt>300))
            or any(r['model']!=777 or r['torque_enable']!=[0]*6 for r in tail)):
        raise ValueError('No continuous passive tail')
    q=np.array([r['raw_ticks'] for r in tail])
    if q.shape!=(len(tail),6) or np.any(np.ptp(q,axis=0)>3):
        raise ValueError('End pose not stable')
    return tail[-1]


def main(folder=None):
    f=ROOT/'field'
    backup=f/'calibration-backups/1797962044582'
    obs=json.loads((f/'jaw-after-2239/readback.json').read_text())['after']
    if obs['torque_enable']!=[0]*6 or obs['model']!=777:
        raise ValueError('Unexpected snapshot')
    if folder:
        obs=tail_pose(folder)
    hold=json.loads((backup/'hold-replay.json').read_text())['median_ticks']
    axes=json.loads((backup/'so101-calibration-v1.json').read_text())['joints']
    cfg=json.loads(((folder or backup)/'config.json').read_text())['axes']
    limits=np.array([[a['raw_min'],a['raw_max']] for a in axes[:5]])
    history=json.loads((f/'m1-observations/m1-3-standup-test.json').read_text(encoding='utf-8-sig'))
    ready,=[s for s in history['stages'] if s['stage']=='ready_pose']
    if [a['id'] for a in ready['joints']]!=list(range(1,7)):
        raise ValueError('Unexpected pose order')
    target=np.array([a['actual'] for a in ready['joints'][:5]])
    b=current()
    jaw=(obs['raw_ticks'][5]-axes[5]['closed_ticks'])*2*np.pi/4096
    rows=[]
    poses=[('recorded_tail',obs['raw_ticks'])] if folder else [('fold',obs['raw_ticks']),('supported_historical',hold)]
    for name,x in poses:
        for mode,cap in [('baseline',None),('fit',np.radians(90.75)),('exploratory',np.pi/2)]:
            begin=project(np.array(x[:5]),limits,b.m,cap)
            end=project(target,limits,b.m,cap)
            slope=project(np.array(x[:5])+1,limits,b.m,cap)-begin
            for opening in [jaw-.1,jaw,jaw+.1]:
                for ideal in (False,True):
                    observed=[]
                    row=trial(b,np.r_[begin,opening],np.r_[end,opening],ideal,observed)
                    if folder:
                        delta=np.array(observed)-np.r_[begin,opening]
                        sim_ticks=delta/np.r_[slope,2*np.pi/4096]+np.array(x)
                        row['transition']=assess_trace(x,sim_ticks,axes,cfg)
                        row['min_shoulder_ticks']=float(sim_ticks[:,1].min())
                    rows.append(dict(start=name,mapping=mode,jaw_rad=float(opening),**row))
            print(name,mode,rows[-4]['min_height_change_mm'],rows[-3]['min_height_change_mm'],flush=True)
    out=dict(simulation_only=True,motion_allowed=False,raw_snapshot=obs,
             assumptions='Unverified layout. Jaw relative to recorded closed ticks at 1:1 plus or minus 0.1 rad. Historical supported pose uses current jaw hypothesis. No support object modeled. No hardware controller equivalence.',
             cases=rows)
    ((folder or f)/'lift-replay.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
