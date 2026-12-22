"""Offline small lift and return, with a passive baseline. No hardware I/O."""
from red_start import ROOT, Path, extract, project, json, mj, np, sys


def height(d):
    g = d.body('gripper_link')
    return 1000*(g.xpos + g.xmat.reshape(3,3) @ [.016,.00085,-.094])[2]


def trial(b, start, enabled, cutoff=None):
    m, d = b.m, b.reset()
    gain, bias = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
    try:
        inactive = [i for i in range(6) if i not in enabled]
        m.actuator_gainprm[inactive] = 0
        m.actuator_biasprm[inactive] = 0
        d.qpos[:6] = start
        d.ctrl[:] = start
        mj.mj_forward(m,d)
        z0 = height(d)
        heights, drift, hits = [], [], set()
        if cutoff is not None and not 0 < cutoff <= 2:
            raise ValueError('Invalid cutoff')
        stop = round(cutoff/m.opt.timestep) if cutoff is not None else None
        total = round(2/m.opt.timestep) if stop is None else stop + round(2/m.opt.timestep)
        for k in range(total):
            if k == stop:
                m.actuator_gainprm[:] = 0
                m.actuator_biasprm[:] = 0
                pre_hits = sorted(hits)
                hits.clear()
            t = k*m.opt.timestep
            u = np.clip(min(t,1.8-t)/.8,0,1)
            d.ctrl[2] = start[2]-np.deg2rad(3)*u*u*(3-2*u)
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
            if not np.all(np.isfinite(d.qpos)):
                raise ValueError('invalid dynamics')
            heights.append(height(d)-z0)
            drift.append(np.degrees(d.qpos[:6]-start))
            for c in d.contact:
                names = sorted(m.body(m.geom_bodyid[i]).name for i in c.geom)
                if c.dist < 0 and any(n not in {'world','white_tray','red_block','green_block','blue_block','base_link'} for n in names):
                    hits.add('/'.join(names))
        if stop is not None:
            return dict(before_contacts=pre_hits, after_contacts=sorted(hits),
                        off_height_mm=round(float(heights[stop-1]),3),
                        max_drop_mm=round(float(heights[stop-1]-min(heights[stop-1:])),3),
                        end_mm=round(float(heights[-1]),3))
        return dict(z_mm=np.round([min(heights),max(heights),heights[-1]],2).tolist(),
                    max_abs_deg=np.max(np.abs(drift),axis=0).round(2).tolist(),
                    end_deg=np.round(drift[-1],2).tolist(), contacts=sorted(hits))
    finally:
        m.actuator_gainprm[:] = gain
        m.actuator_biasprm[:] = bias


def study(file):
    obs = json.loads(file.read_text())
    if (obs['raw_ticks'] != obs['after']['raw_ticks'] or obs['enable_before']!=[0]*6
            or obs['enable_after']!=[0]*6 or obs['goal_check']['delta'][1:4]!=[0]*3):
        raise ValueError('Expected stable, aligned pitch joints')
    axes = json.loads((ROOT/'field/so101-calibration-v1.json').read_text())['joints']
    limits = np.array([[a['raw_min'],a['raw_max']] for a in axes[:5]])
    cases = []
    for factor in (None,1.1,1.5):
        for name,b in extract()[2]:
            for cap in (80,82,84,86,88,90):
                q = project(np.array(obs['raw_ticks'][:5]),limits,b.m,np.radians(cap))
                for jaw in (.53,.72):
                    if factor:
                        b.m.opt.noslip_iterations=10
                        d=b.reset()
                        d.qpos[:6]=np.r_[q,jaw]
                        mj.mj_forward(b.m,d)
                        b.m.dof_frictionloss[:6]=np.maximum(.05,factor*abs(d.qfrc_bias[:6]))
                    row = dict(layout=name,cap=cap,jaw=jaw,factor=factor)
                    for mode,active in [('passive',()),('elbow',(2,)),('pitch',(1,2,3))]:
                        row[mode] = trial(b,np.r_[q,jaw],active)
                    for label,cut in [('normal_off',2.),('interrupted',.9)]:
                        row[label]=trial(b,np.r_[q,jaw],(1,2,3),cutoff=cut)
                    cases.append(row)
    for factor in (None,1.1,1.5):
        subset=[r for r in cases if r['factor']==factor]
        print('friction',factor)
        for key in ('normal_off','interrupted'):
            drops=[r[key]['max_drop_mm'] for r in subset]
            print(key,min(drops),max(drops),sum(bool(r[key]['after_contacts']) for r in subset))
        for mode in ('passive','elbow','pitch'):
            z = np.array([r[mode]['z_mm'] for r in subset])
            print(mode,z.min(0),z.max(0),np.max([r[mode]['max_abs_deg'] for r in subset],axis=0),
                  sum(bool(r[mode]['contacts']) for r in subset))
    file.with_suffix('.response.json').write_text(json.dumps(dict(simulation_only=True,
        motion_allowed=False, cases=cases, source=file.name,
        assumptions='factor=None uses original friction, else noslip_iterations=10 and max(0.05, factor * absolute static gravity load) Nm per axis as sensitivity only. unvalidated static friction, transmission, joint mapping, jaw, layout and payload; z_mm=min/peak/end TCP change, 2s, from rest; cutoff trials include two additional seconds unpowered'),indent=2))


if __name__=='__main__':
    study(Path(sys.argv[1]))
