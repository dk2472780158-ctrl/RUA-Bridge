"""SO-101 field-derived simulation only. A radius does not specify base heading."""
import json
import numpy as np
from field_layout import ROOT,measure
from front import Front
from pick import run
from recover_xy import experiment


def current():
    data=measure(40)
    origin=Front().reset().xanchor[0,:2]*1000
    blocks=np.array(data['relative_red_blue_green_mm'])*[-1,1]+origin+[170,0]
    layout=dict(zip(['red_block','blue_block','green_block'],blocks.tolist()))
    layout['white_tray']=(blocks[0]+[20+30+45,0]).tolist()
    return Front(layout_mm=layout,tray_width_mm=90)


def main():
    b=current()
    results=[]
    for color in ('red','blue','green'):
        for xy in [(0,0),(-5,0),(5,0),(0,-5),(0,5)]:
            r,_=run(b,color,offset_mm=xy)
            results.append(r)
    for color in ('blue','green'):
        for t in (.3,.6,1.2):
            r,_=run(b,color,t)
            results.append(r)
    print('direct and early switches',sum(r['success'] for r in results),len(results),flush=True)
    tests=[(goal,(0,y),.15,'slip','delay') for y in (-5,0,5) for goal in ('blue','green')]
    tests.extend((goal,(0,y),.15,case,'occlusion') for goal in ('blue','green')
                 for case,y in [('held',0),('empty',35)])
    recovery=experiment(b,'axis_170',tests)
    report=dict(session=measure(40)['session'],simulation_only=True,motion_allowed=False,
                layout_mm=b.xy,measurements_mm=dict(red_radius_from_yaw_axis=170,edge=40,
                tray_outer=[170,90,40],approx_gap=30),
                assumptions=['red on +X','tray centered behind red','blue and green from RGB top faces',
                             'aligned square faces','base heading unverified'],
                initial=results,recovery=recovery)
    (ROOT/'M4-11-bench.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
