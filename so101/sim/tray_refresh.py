"""Paired offline comparison using the same red grasp and a changed tray."""
from moved_scene import ROOT, SESSION, OLD, fit, project, np, json, Front, run
from gap_check import closest

NEW='1797958502956411000'


def batch(folder):
    data=json.loads((ROOT/'field/vision'/folder/'observations.json').read_text())
    if len(data)<5 or not all(r['all_visible'] for r in data):
        raise ValueError('Missing observations')
    centers={k:np.array([r['objects'][k]['pixel'] for r in data]) for k in data[0]['objects']}
    corners=np.array([r['objects']['tray']['corners'] for r in data])
    return centers,corners


def compare():
    old,_=batch(SESSION)
    now,corners=batch(NEW)
    shifts={k:(np.median(now[k],0)-np.median(old[k],0)).tolist() for k in old}
    layout=json.loads((ROOT/'M4-02-layout.json').read_text())['assumed_scene_mm']
    inv=np.linalg.inv(fit(OLD)['top_to_pixel'])
    estimates=np.array([project(inv,c).mean(0)*[-40,40]+[170,0] for c in corners])
    summary=dict(previous=SESSION,current=NEW,center_shift_px=shifts,
                 tray_xy_span_px=np.ptp(now['tray'],axis=0).tolist(),
                 estimated_tray_xy_mm=np.median(estimates,0).tolist(),
                 base_calibrated=False,motion_allowed=False,
                 assumptions='Same old red anchor and rim height as M4-02. Axis-aligned tray.')
    trials=[]
    for width in [90,110]:
        scene=dict(layout,white_tray=summary['estimated_tray_xy_mm'])
        b=Front(layout_mm=scene,tray_width_mm=width)
        for policy,drop in [('previous',Front(layout_mm=layout).drop),('updated',b.drop.copy())]:
            b.drop=drop.copy()
            r,frames=run(b,'red')
            trials.append(dict(width_mm=width,policy=policy,drop_m=drop.tolist(),gap_mm=b.gap_mm,
                               closest=closest(b,frames),**r))
            print(width,policy,b.gap_mm,r['success'],r['stable_s'],r['finger_wall_phases'])
    print(summary)
    return dict(**summary,trials=trials)


if __name__=='__main__':
    (ROOT/'M4-04-refresh.json').write_text(json.dumps(compare(),indent=2,ensure_ascii=False)+'\n')
