"""Sampled FK only. Objects frozen, no command generation or motor access."""
import json
from encoder_replay import ROOT, angles, mj, np
from field_bench import current
from hold_replay import replay


def pairs(m):
    groups = {}
    moving = []
    for i in range(m.ngeom):
        body = m.body(m.geom_bodyid[i]).name
        if m.geom(i).name == 'desk':
            groups['desk'] = [i]
        elif body in ('red_block','green_block','blue_block','white_tray'):
            groups.setdefault(body, []).append(i)
        elif body not in ('world','base_link'):
            moving.append(i)
    if len(groups) != 5 or not moving:
        raise ValueError('Unexpected scene geometry')
    return {name: [(i,j) for i in moving for j in ids] for name,ids in groups.items()}


def scan(b, groups, start, steps=100):
    m, d = b.m, b.reset()
    target = d.qpos[:6].copy()
    if steps < 1 or start.shape != (5,) or not np.isfinite(start).all():
        raise ValueError('Invalid path')
    # Jaw held at simulated reset; no measured aperture calibration.
    internal = set()
    robot = {i for ids in groups.values() for i,_ in ids} | set(np.flatnonzero(m.geom_bodyid == m.body("base_link").id))
    initial = {}
    worst = {}
    final = {}
    lo,hi = m.jnt_range[:5].T
    for k in range(steps+1):
        s = k/steps
        d.qpos[:5] = start + s*(target[:5]-start)
        mj.mj_forward(m,d)
        for contact in d.contact:
            i,j = contact.geom
            if i in robot and j in robot and contact.dist < 0:
                internal.add((m.body(m.geom_bodyid[i]).name,m.body(m.geom_bodyid[j]).name))
        for name, ids in groups.items():
            dist,i,j = min((mj.mj_geomDistance(m,d,i,j,1.,None),i,j) for i,j in ids)
            if not np.isfinite(dist):
                raise ValueError('Invalid geometry distance')
            if k == 0:
                initial[name] = round(dist*1000,3)
            if k == steps:
                final[name] = round(dist*1000,3)
            if name not in worst or dist*1000 < worst[name]['mm']:
                mesh = m.geom_dataid[i]
                worst[name] = dict(mm=dist*1000, fraction=s,
                                   part=m.mesh(mesh).name if mesh>=0 else m.body(m.geom_bodyid[i]).name)
    for item in worst.values():
        item['mm'] = round(item['mm'],3)
    violated = (np.flatnonzero((start<lo)|(start>hi))+1).tolist()
    return dict(start_deg=np.degrees(start).tolist(),start_outside_model_ids=violated,
                active_self_contacts=sorted(internal),initial_mm=initial, minimum=worst, final_mm=final,
                sampled_overlap=[k for k,v in worst.items() if v['mm']<0])


def main():
    b = current()
    groups = pairs(b.m)
    rows = []
    for session in ('1797961858833','1797962044582'):
        folder = ROOT/'field/calibration-backups'/session
        cfg = json.loads((folder/'config.json').read_text())['axes']
        sw = json.loads((folder/'so101-calibration-v1.json').read_text())['joints']
        after = json.loads((folder/'after.json').read_text())
        if after['torque_enable'] != [0]*6 or any(
                c['id']!=k+1 or a['id']!=k+1 or a['name']!=b.m.joint(k).name
                for k,(c,a) in enumerate(zip(cfg,sw,strict=True))):
            raise ValueError('Unexpected snapshot')
        poses = {'after':after['raw_ticks']}
        if session == '1797962044582':
            poses['hold_median'] = replay(folder)['median_ticks']
        for pose,raw in poses.items():
            for source,limits in [('configured',[[a['minimum'],a['maximum']] for a in cfg[:5]]),
                                  ('sweep',[[a['raw_min'],a['raw_max']] for a in sw[:5]])]:
                r = scan(b,groups,np.radians(angles(raw[:5],limits)))
                rows.append(dict(session=session, pose=pose,source=source,raw=raw,**r))
                print(session,pose,source,r['initial_mm'],r['minimum']['red_block'],r['minimum']['desk'],r['sampled_overlap'])
    path, = folder.glob('passive-*[0-9].jsonl')
    window = json.loads(path.with_suffix('.holds.json').read_text())['all_axes']
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    stable = [r for r in samples if window['start_ms']<=r['start_ms']<=window['end_ms']]
    if len(stable)!=window['samples'] or not stable:
        raise ValueError('Invalid stable window')
    trials = []
    for row in stable:
        for key,limits in [('configured',[[a['minimum'],a['maximum']] for a in cfg[:5]]),
                           ('sweep',[[a['raw_min'],a['raw_max']] for a in sw[:5]])]:
            r = scan(b,groups,np.radians(angles(row['raw_ticks'][:5],limits)))
            trials.append(dict(start_ms=row['start_ms'],source=key,**r))
    print(len(trials),sum(not (r['active_self_contacts'] or r['sampled_overlap'] or r['start_outside_model_ids']) for r in trials),
          {k:min(r['minimum'][k]['mm'] for r in trials) for k in groups})
    result = dict(stable_trials=trials,scene=b.digest,layout_mm=b.xy,simulation_only=True,motion_allowed=False,
                  samples_per_case=101,reset_rad=b.reset().qpos[:6].tolist(),
                  assumptions='Unverified positive encoder mapping, red on +X, static objects, jaw at reset throughout. Linear joint interpolation. Model-enabled self contacts only. No dynamics or continuous clearance certification.',
                  cases=rows)
    (ROOT/'field/startup-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
