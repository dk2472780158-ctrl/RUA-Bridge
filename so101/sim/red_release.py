"""Offline counterfactuals for the second manually assisted red demonstration."""
import json
import numpy as np
from taught_red import ROOT, Front, site, project, point, refine, replay

folder = ROOT/'field/teach-red/1797965495681873000'


def extract():
    def rows(name):
        return list(map(json.loads, (folder/name).read_text().splitlines()))
    data = rows('passive.jsonl')
    t = np.array([r['mac_s'] for r in data])
    ticks = np.array([r['raw_ticks'] for r in data])
    if (ticks.shape != (887, 6) or not np.all((np.diff(t)>0)&(np.diff(t)<.25))
            or any(r['model']!=777 or r['torque_enable']!=[0]*6 or
                   r['motion_command_sent'] is not False for r in data)):
        raise ValueError('Unexpected passive recording')
    frames = {r['file']: r['mac_received_s']-t[0] for r in rows('frames.jsonl')}
    t -= t[0]
    stages = dict(close=43.584, lift=44.60, carry=frames['fixed-00154.jpg'],
                  over_box=frames['wrist-00193.jpg'], separated=frames['wrist-00194.jpg'],
                  retreat=55.30)
    indices = [int(np.argmin(abs(t-s))) for s in stages.values()]
    if min(np.diff(indices)) <= 0:
        raise ValueError('Frame order')
    start, _, _, end, sep, back = indices
    axes = json.loads((ROOT/'field/so101-calibration-v1.json').read_text())['joints']
    limits = np.array([[v['raw_min'],v['raw_max']] for v in axes[:5]])
    b, _, layout = site()
    q = project(ticks[:,:5], limits, b.m, np.pi/2)
    d = b.reset()
    marks = {k:dict(receipt_s=round(float(s),3),sample=i,ticks=ticks[i].tolist(),
                    estimated_mm=point(b.m,d,q[i]).round(1).tolist())
             for (k,s),i in zip(stages.items(), indices)}
    jaw = ticks[end-3:sep+4,5]
    report = dict(stages=marks, jaw_near_separation=[int(jaw.min()),int(jaw.max())],
                  observed_open_command=False, hand_present=True, hardware_sync=False,
                  simulation_only=True, motion_allowed=False, autonomous_success=False,
                  assumptions='90 degree elbow endpoint, approximate TCP, modeled jaw and ready pose, resampled timing, two hypothetical layouts',
                  rua_crop=json.loads((folder/'tray-crop-verify.json').read_text())['answers'])
    path = q[[int(np.argmin(abs(t-s))) for s in np.linspace(t[start],t[end],42)]]
    shift = point(b.m,d,path[0])[:2]-layout['red_block']
    aligned = {k:(np.array(v)+shift).tolist() for k,v in layout.items()}
    return report, path, [('photo',b),('anchored',Front(layout_mm=aligned,tray_width_mm=90))]


def main():
    report, path, layouts = extract()
    report['cases'] = []
    print(report['jaw_near_separation'],flush=True)
    for label, b in layouts:
        plan = refine(b,path)
        for name, route, release in [('raw_route',path,.72), ('hold',plan,.345), ('open',plan,.72)]:
            offsets = [(0,0)]
            if name=='open':
                offsets += [(i,j) for i in (-3,0,3) for j in (-3,0,3) if i or j]
            for offset in offsets:
                try:
                    result,_ = replay(b,route,retreat=True,release=release,offset=offset)
                except ValueError as e:
                    if str(e)!='Model command out of range':
                        raise
                    result = dict(success=False,error=str(e))
                report['cases'].append(dict(layout=label,mode=name,offset_mm=offset,**result))
                if offset==(0,0) or not result['success']:
                    print(label,name,offset,result,flush=True)
    (folder/'release-study.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
