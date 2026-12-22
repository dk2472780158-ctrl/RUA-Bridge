"""One fixed-camera session. Relative layout for simulation only."""
import json
from pathlib import Path
import numpy as np
from current_scene import TOPS as OLD
from table_fit import fit
from plane import fit4, project
from front import Front, TRAY
from pick import run

ROOT = Path(__file__).resolve().parents[1]
SESSION = '1797958175965814000'
FRAME = '1797958180837.jpg'
TOPS = [[[795,470],[925,452],[970,543],[834,564]],
        [[693,222],[811,222],[824,291],[692,292]],
        [[910,833],[1060,805],[1118,933],[958,966]]]


def measure(rows):
    if len(rows)<2 or rows[-1]['frame']!=FRAME or not all(r['all_visible'] for r in rows):
        raise ValueError('Frame labels do not match')
    spread = {}
    for k in rows[0]['objects']:
        pts = np.array([r['objects'][k]['pixel'] for r in rows])
        spread[k] = np.ptp(pts,axis=0).tolist()
    # Fixed camera and equal-height tops. Preserve old red axes and rough anchor.
    old = fit(OLD)
    current = fit(TOPS)
    scale = TRAY['approx_cube_edge_mm']
    inv = np.linalg.inv(old['top_to_pixel'])
    xy = project(inv, np.reshape(TOPS,(-1,2))).reshape(3,4,2).mean(1)*scale
    rim = np.median([r['objects']['tray']['corners'] for r in rows],axis=0)
    tray = project(inv,rim)*scale
    sides = np.linalg.norm(tray-np.roll(tray,1,axis=0),axis=1)
    local = np.vstack([xy,tray.mean(0)])
    layout = local*[-1,1]+[TRAY['base_to_red_center_mm'],0]
    names = ['red_block','blue_block','green_block','white_tray']
    # Independent desk-plane estimate, left and bottom edges extended.
    c = np.cross(np.cross([435,338,1],[560,1078,1]),np.cross([1373,963,1],[939,1058,1]))
    paper = [[435,338],[1011,282],[1373,963],(c[:2]/c[2]).tolist()]
    h = fit4(paper,[[0,0],[210,0],[210,297],[0,297]])
    pairs = [[[817,666],[949,645]],[[696,389],[817,386]],[[935,1057],[1084,1026]]]
    edges = [round(float(np.linalg.norm(np.diff(project(h,p),axis=0))),2) for p in pairs]
    return dict(session=SESSION, frame=FRAME, frames=len(rows), span_xy_px=spread,
                manual_top_px=TOPS, current_fit_rms_px=current['rms_px'],
                red_shift_old_top_axes_mm=xy[0].round(2).tolist(),
                rim_lengths_mm=sides.round(2).tolist(), paper_px=paper,
                paper_inferred='lower left', paper_bottom_edges_red_blue_green_mm=edges,
                assumed_scene_mm=dict(zip(names,layout.round(2).tolist())),
                assumptions='Old red at (170,0), fixed camera, axis-aligned bodies, 40 mm tops, 90 x 170 tray',
                base_calibrated=False, motion_allowed=False)


if __name__=='__main__':
    rows=json.loads((ROOT/'field/vision'/SESSION/'observations.json').read_text())
    report=measure(rows)
    b=Front(layout_mm=report['assumed_scene_mm'])
    report['scene_digest']=b.digest
    trials=[]
    for color in ('red','blue','green'):
        for offset in [(0,0),(-5,0),(5,0),(0,-5),(0,5)]:
            result,_=run(b,color,offset_mm=offset)
            trials.append(result)
            print(color,offset,result['success'],flush=True)
    report['trials']=trials
    # Keep the original release goal while the physical tray changes.
    stress=[]
    for width in (90,110):
        for dx in (-20,-10,0,10,20):
            if width==90 and dx==0:
                continue
            layout=dict(report['assumed_scene_mm'])
            x,y=layout['white_tray']
            layout['white_tray']=[x+dx,y]
            changed=Front(layout_mm=layout,tray_width_mm=width)
            changed.drop=b.drop.copy()
            r,_=run(changed,'red')
            stress.append(dict(width_mm=width,tray_dx_mm=dx,**r))
            print(width,dx,r['success'],r['stable_s'],r['finger_wall_phases'],r['transfer_wall_touch'])
    report['red_tray_stress']=stress
    (ROOT/'M4-02-layout.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
