"""Manual top labels for the new fixed-camera snapshot, never a robot transform."""
from pathlib import Path
import json
from plane import np,fit4,project
from table_fit import fit
from front import Front


TOPS=np.array([[[819,490],[947,472],[991,560],[857,581]],
               [[718,238],[834,238],[847,308],[722,307]],
               [[928,863],[1081,836],[1138,970],[980,999]]],float)
PHOTO=Path(__file__).resolve().parents[1]/'field/plane/1797957218847591000/1797957223771.jpg'

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(PHOTO.parents[3]/'bridge'))
    from vision import Image,detect
    frames=sorted(PHOTO.parent.glob('*.jpg'))
    rows=[]
    for f in frames:
        with Image.open(f) as im: rows.append(detect(im))
    previous=PHOTO.parents[1]/'1797956866651801000/1797956871414.jpg'
    # Compare observations, then refit the paper from this image.
    with Image.open(previous) as im: old=detect(im)
    drift={}
    for k in old['objects']:
        pts=np.array([r['objects'][k]['pixel'] for r in rows if r['objects'][k]['pixel'] is not None],float)
        if not len(pts):
            drift[k]=None
            continue
        drift[k]=float(np.max(np.linalg.norm(pts-np.array(old['objects'][k]['pixel']),axis=1)))
    left=np.cross([437,352,1],[546,1074,1])
    bottom=np.cross([1395,998,1],[1110,1058,1])
    c=np.cross(left,bottom)
    corners=np.array([[437,352],[1038,299],[1395,998],c[:2]/c[2]])
    H=fit4(corners,[[0,0],[210,0],[210,297],[0,297]])
    edges={}
    for k,pts in dict(red=[[838,689],[971,669]],blue=[[722,404],[839,403]]).items():
        a,b=project(H,pts)
        edges[k]=round(float(np.linalg.norm(a-b)),2)
    out=fit(TOPS)
    report=dict(source=str(PHOTO.relative_to(PHOTO.parents[3])),frame_count=len(rows),
        detected={k:sum(r['objects'][k]['status']=='ok' for r in rows) for k in old['objects']},
        center_shift_from_prior_px=drift,top_corners_manual=TOPS.tolist(),top_rms_px=out['rms_px'],
        assumed_simulation_xy_mm=Front(tops=TOPS).xy,base_calibrated=False)
    report.update(manual_paper_corners_px=corners.tolist(),inferred_corner='lower-left',
                  pixel_to_paper_mm=H.tolist(),approximate_footprint_edges_mm=edges,
                  robot_command=False)
    print(json.dumps(report,indent=2))
