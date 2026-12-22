"""Independent empty-tray trials. No hardware or trajectory export."""
from three_site import site,ROOT,mj,np,json,Image,front_camera
from pick import run
from tray_check import inspect,COLORS


def trial(target):
    b,_,_=site()
    m,d=b.m,b.reset()
    other=[k for k in COLORS if k!=target]
    start={k:d.geom(k).xpos.copy() for k in other}
    if any(inspect(m,d,k) for k in COLORS):
        raise ValueError('Expected empty tray')
    result,frames=run(b,target)
    drift={k:0. for k in other}
    for _,_,q,*_ in frames:
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        for k in other:
            delta=d.body(k+'_block').xpos[:2]-start[k][:2]
            drift[k]=max(drift[k],float(np.linalg.norm(delta)*1000))
    result.update(max_other_xy_mm=drift,simulation_only=True,motion_allowed=False)
    result['single_pass']=bool(result['success'] and max(drift.values())<1.)
    mj.mj_forward(m,d)
    cam=front_camera()
    cam.azimuth=140
    cam.lookat[:]=[.26,0,.025]
    cam.distance=.68
    with mj.Renderer(m,320,480) as renderer:
        renderer.update_scene(d,camera=cam)
        Image.fromarray(renderer.render()).save(ROOT/f'field/single-{target}.png')
    return result


if __name__=='__main__':
    rows=[trial(k) for k in ('red','blue','green')]
    (ROOT/'field/single-trials.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(r['target'],r['single_pass'],r['stable_s'],r['max_other_xy_mm'])
