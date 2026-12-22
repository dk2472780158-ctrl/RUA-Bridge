"""Compare stationary paired observations with yaw hypotheses. Offline only."""
from pathlib import Path
import json
import sys
import numpy as np
import mujoco as mj
from startup_audit import ROOT, angles, current, pairs, scan
from field_layout import SESSION
from front import Front

def summarize(folder):
    def read(path):
        return json.loads(path.read_text())
    n=read(folder/'session.json')['pairs']
    dirs=[folder/'burst'/str(i) for i in range(n)]
    observations=[read(d/'observation.json') for d in dirs]
    reports=[read(d/'readiness.json') for d in dirs]
    if n<5 or any(r['torque_enable']!=[0]*6 or r['motion_command_sent'] is not False or
            r['model']!=777 or r['raw_ticks']!=observations[0]['raw_ticks'] or
            r['end_ms']!=v['sample_ms'] or v['wrist']['status']!='ok' or
            any(v['objects'][k]['status']!='ok' for k in ('red','blue','green','tray'))
            for r,v in zip(observations,reports)):
        raise ValueError('Need matched stationary observations')
    stamps=np.array([[r['start_ms'],r['windows_ms']['fixed'],r['windows_ms']['wrist']] for r in observations])
    if np.any(np.diff(stamps,axis=0)<=0):
        raise ValueError('Out of order')
    pixels={k:np.median([r['objects'][k]['pixel'] for r in reports],axis=0)
            for k in ('red','blue','green','tray')}
    old=read(folder.parent/SESSION/'readiness.json')
    wrist=[r['wrist']['dx_px'] for r in reports]
    return dict(pairs=n,raw=observations[0]['raw_ticks'],mac_start_ms=int(stamps[0,0]),
                duration_ms=int(np.ptp(stamps[:,0])),camera_gap_ms=np.percentile(abs(stamps[:,1]-stamps[:,2]),[0,50,100]).tolist(),
                wrist_dx_px=np.percentile(wrist,[0,50,100]).tolist(),
                fixed_delta_px={k:(v-old['objects'][k]['pixel']).tolist() for k,v in pixels.items()})

def run(folder):
    summary=summarize(folder)
    print(summary)
    backup=ROOT/'field/calibration-backups/1797962044582'
    arm=[]
    for fname,k,l,h in [('config','axes','minimum','maximum'),('so101-calibration-v1','joints','raw_min','raw_max')]:
        axes=json.loads((backup/(fname+'.json')).read_text())[k][:5]
        if [a['id'] for a in axes]!=[1,2,3,4,5]:
            raise ValueError('Joint order')
        arm.append((fname,np.radians(angles(summary['raw'][:5],[[a[l],a[h]] for a in axes]))))
    b=current()
    origin=b.reset().xanchor[0,:2].copy()*1000
    results=[]
    for yaw,dr in [(y,0) for y in (0,-5,-2,-1,1,2,5)]+[(0,x) for x in (-10,-5,5,10)]:
        theta=np.radians(yaw)
        rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        layout={k:(origin+rot@(np.array(v)-origin)).tolist() for k,v in b.xy.items()}
        for point in layout.values():
            point[0]+=dr
        scene=Front(layout_mm=layout,tray_width_mm=90)
        groups=pairs(scene.m)
        for source,q in arm:
            r=scan(scene,groups,q)
            m,d=scene.m,scene.reset()
            d.qpos[:5]=q
            mj.mj_forward(m,d)
            _,i,j=min((mj.mj_geomDistance(m,d,i,j,1.,None),i,j) for i,j in groups['red_block'])
            segment=np.zeros(6)
            mj.mj_geomDistance(m,d,i,j,1.,segment)
            contacts=[]
            if yaw==0 and dr==0:
                robot={i for ids in groups.values() for i,_ in ids}
                reset=d.qpos[:6].copy()
                target=scene.reset().qpos[:6].copy()
                for k in range(101):
                    d.qpos[:6]=reset+(target-reset)*k/100
                    mj.mj_forward(m,d)
                    for c in d.contact:
                        if set(c.geom)<=robot and c.dist<0:
                            contacts.append(dict(step=k,depth_mm=float(-1000*c.dist),
                                            bodies=[m.body(m.geom_bodyid[g]).name for g in c.geom]))
                print('internal',max((c['depth_mm'] for c in contacts),default=0),
                      sorted({c['step'] for c in contacts}))
            results.append(dict(nominal_contacts=contacts if yaw==dr==0 else None,source=source,center_rotation_deg=yaw,shift_x_mm=dr,
                                closest_segment_mm=(segment*1000).tolist(),**r))
            print(yaw,dr,source,r['initial_mm']['red_block'],r['minimum']['red_block'],r['sampled_overlap'])
    result=dict(summary=summary,trials=results,simulation_only=True,motion_allowed=False,
                assumptions='Software timestamps only. Reuse previous registers and layout. Shift centers on X or rotate centers around yaw axis, keep faces axis aligned. No camera extrinsics. Jaw at 0.35 rad. No clipping.')
    (folder/'paired-start.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    run(Path(sys.argv[1]))
