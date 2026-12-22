"""Independent planar estimates from two manually labelled views. No robot frame."""
from pathlib import Path
import json
import numpy as np
from plane import project
from table_fit import fit

ROOT=Path(__file__).resolve().parents[1]
SESSION='1797958890563019000'
# Top faces red, blue, green. Last two points specify the straight near rim.
VIEWS={
    'phone_b53b7f73':([
        [[629,881],[692,852],[705,922],[642,951]],
        [[677,1087],[736,1064],[738,1130],[678,1154]],
        [[595,616],[664,597],[674,680],[605,700]]],[[719,735],[752,945]]),
    'fixed_1797958895468':([
        [[1143,533],[1275,517],[1318,607],[1180,628]],
        [[1049,288],[1164,287],[1176,354],[1045,357]],
        [[1245,902],[1400,880],[1451,1012],[1295,1035]]],[[1006,495],[1099,795]])}


def estimate(tops,edge):
    out=fit(tops)
    inv=np.linalg.inv(out['top_to_pixel'])
    a,b=project(inv,edge)*40
    red=project(inv,tops[0])*40
    d=b-a
    u=(red-a)@d/(d@d)
    if not ((u>=0)&(u<=1)).all():
        raise ValueError('Red corners outside measured edge segment')
    gap=np.linalg.norm(red-a-u[:,None]*d,axis=1).min()
    return dict(tops_px=tops,edge_px=edge,fit_rms_px=out['rms_px'],
                gap_mm=round(float(gap),2),center_distances_mm=(np.array(out['distances'])*40).round(2).tolist())


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT/'bridge'))
    from vision import detect,Image
    rows=[]
    for file in sorted((ROOT/'field/vision'/SESSION).glob('*.jpg')):
        with Image.open(file) as im:
            rows.append(detect(im)['objects'])
    if not rows: raise FileNotFoundError(SESSION)
    result=dict(assumptions='40 mm square tops coplanar with straight outer rim',
                robot_frame_verified=False,motion_allowed=False,
                views={k:estimate(*v) for k,v in VIEWS.items()},
                frames=len(rows),detected={k:sum(r[k]['status']=='ok' for r in rows) for k in rows[0]})
    print(result)
    (ROOT/'M4-05-photo.json').write_text(json.dumps(result,indent=2)+'\n')
