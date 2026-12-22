"""Test the consequence of an ambiguous 170 mm datum. No motor interface."""
import json
import numpy as np
from field_layout import ROOT,measure
from front import Front
from pick import run


def trial(layout, width, planned=None):
    b=Front(layout_mm=layout,tray_width_mm=width)
    if planned is not None:
        reference=Front(layout_mm=planned,tray_width_mm=width)
        b.pos=reference.pos.copy()
        b.drop=reference.drop.copy()
    results=[]
    for goal in ['red','blue','green']:
        try:
            row,_=run(b,goal)
        except ValueError as err:
            if str(err) not in ('抓取姿态求解未收敛','仿真控制量超出范围'):
                raise
            row=dict(target=goal,success=False,blocked=str(err))
        results.append(row)
    return dict(layout_mm=layout,width_mm=width,scene=b.digest,results=results)


def sweep(data,red_mm):
    offset=Front().reset().xanchor[0,:2]*1000
    blocks=np.array(data['relative_red_blue_green_mm'])
    tray=np.mean(data['rim_if_coplanar_mm'],axis=0)
    relative=np.vstack((blocks,tray))*[-1,1]
    out=[]
    for use_axis in (False,True):
        origin=offset if use_axis else np.zeros(2)
        pts=relative+[red_mm,0]+origin
        layout=dict(zip(['red_block','blue_block','green_block','white_tray'],pts.tolist()))
        for width in (90,110):
            result=trial(layout,width)
            result['datum']='yaw_axis' if use_axis else 'model_origin'
            out.append(result)
    wrong=[]
    for i,j in ((0,2),(1,3),(2,0),(3,1)):
        row=trial(out[i]['layout_mm'],out[i]['width_mm'],out[j]['layout_mm'])
        row.update(physical=out[i]['datum'],planned=out[j]['datum'])
        wrong.append(row)
    return dict(mismatched=wrong,yaw_axis_world_mm=offset.tolist(),red_radius_assumed_mm=red_mm,
                assumption='Red along model +X, tray and block tops coplanar, aligned axes, 40 mm cubes',
                groups=out)


if __name__=='__main__':
    data=measure(40)
    data.update(sweep(data,170))
    print([(g['datum'],g['width_mm'],[r['success'] for r in g['results']]) for g in data['groups']])
    (ROOT/'M4-10-datum.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
