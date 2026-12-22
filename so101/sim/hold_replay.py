"""Forward-kinematics comparison only. Sample timestamps are not camera frames."""
from encoder_replay import ROOT, SOURCES, angles, fixed_clearance, mj, np, json


def replay(folder):
    cfg=json.loads((folder/'config.json').read_text())['axes']
    sw=json.loads((folder/'so101-calibration-v1.json').read_text())['joints']
    path,=[p for p in folder.glob('passive-*.jsonl') if p.stem[8:].isdigit()]
    hold=json.loads(path.with_suffix('.holds.json').read_text())
    if not hold['stable_candidate']:
        raise ValueError('No stable candidate')
    window=hold['all_axes']
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    selected=[r for r in rows if window['start_ms']<=r['start_ms']<=window['end_ms']]
    if len(selected)!=window['samples'] or any(r['torque_enable']!=[0]*6 for r in selected):
        raise ValueError('Inconsistent recording')
    samples=np.asarray([r['raw_ticks'] for r in selected])
    if np.max(np.ptp(samples,axis=0))>3:
        raise ValueError('Unstable interval')
    m=mj.MjModel.from_xml_path(str(ROOT/'我的实验/场景-05.xml'))
    d=mj.MjData(m)
    if any(c['id']!=k+1 or a['id']!=k+1 or a['name']!=m.joint(k).name for k,(a,c) in enumerate(zip(sw,cfg,strict=True))):
        raise ValueError('Unexpected ID order')
    bounds=np.degrees(m.jnt_range[:5])
    after=json.loads((folder/'after.json').read_text())['raw_ticks']
    cases=[]
    for label,values in [('hold',samples),('after',[after])]:
        for key in SOURCES:
            if key=='configured':
                limits=[[a['minimum'],a['maximum']] for a in cfg[:5]]
            else:
                prefix='raw' if key=='windows_sweep' else 'soft'
                limits=[[a[prefix+'_min'],a[prefix+'_max']] for a in sw[:5]]
            clearance=[]
            outside=set()
            for q in values:
                deg=angles(q[:5],limits)
                d.qpos[:5]=np.deg2rad(deg)
                mj.mj_forward(m,d)
                clearance.append(fixed_clearance(m,d))
                outside.update((np.flatnonzero((deg<bounds[:,0])|(deg>bounds[:,1]))+1).tolist())
            cases.append(dict(segment=label,range_source=key,model_limit_violations=sorted(outside),
                              fixed_finger_z_mm=[round(min(clearance),2),round(max(clearance),2)]))
    return dict(samples=len(samples),duration_ms=window['duration_ms'],
                raw_min=samples.min(0).tolist(),raw_max=samples.max(0).tolist(),
                median_ticks=np.median(samples,axis=0).tolist(),post_read=after,cases=cases,
                joint_mapping_verified=False,motion_allowed=False)


if __name__=='__main__':
    folder=ROOT/'field/calibration-backups/1797962044582'
    result=replay(folder)
    print(result)
    (folder/'hold-replay.json').write_text(json.dumps(result,indent=2)+'\n')
