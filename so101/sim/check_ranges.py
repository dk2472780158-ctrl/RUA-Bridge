"""Independent geometry checks only. Do not import candidate ranges into control."""
import json
from pathlib import Path
import numpy as np
from table_fit import fit,CORNERS

def check(red_mm,near_mm):
    dims=json.loads(Path(__file__).with_name('tray_dimensions.json').read_text())
    edge=dims['approx_cube_edge_mm']
    width=10*dims['reported']['width']
    tray_mm=near_mm+width/2
    required=(width+edge)/2
    # Only valid if cube tops and the rim are on the same plane.
    if edge!=10*dims['reported']['height']:
        raise ValueError('盒沿和方块顶面高度不同，不能共用平面映射')
    # Approximate outer corners of the rounded rim in fixed frame 1797955094154064000.
    corners=np.array([[385,367,1],[722,356,1],[766,763,1],[310,777,1]])
    p=corners@np.linalg.inv(fit(CORNERS)['top_to_pixel']).T
    xy=p[:,:2]/p[:,2:]*edge
    gap=np.linalg.norm(xy.mean(axis=0))
    cos=(red_mm**2+tray_mm**2-gap**2)/(2*red_mm*tray_mm)
    return dict(red_center_mm=red_mm,near_edge_mm=near_mm,estimated_tray_center_mm=tray_mm,
                same_ray_clearance_mm=tray_mm-red_mm-required,
                photo_center_distance_mm=round(float(gap)),
                photo_rim_edges_mm=np.rint(np.linalg.norm(np.roll(xy,1,axis=0)-xy,axis=1)).astype(int).tolist(),
                implied_angle_deg=round(float(np.degrees(np.arccos(cos)))) if abs(cos)<=1 else None,
                applied_to_simulation=True, collinear_assumption=True)

if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('tray_dimensions.json').read_text())
    print(json.dumps(check(d['base_to_red_center_mm'],d['base_to_near_outer_edge_mm']),indent=2))
