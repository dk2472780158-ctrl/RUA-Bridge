"""One frozen observation. Hand-picked top corners, automatic rim, no robot transform."""
from pathlib import Path
import json
from table_fit import fit,np

ROOT=Path(__file__).resolve().parents[1]
PHOTO=ROOT/'field/vision/1797956348279937000/1797956353303.jpg'
TOPS=np.array([[[836,503],[959,480],[1017,569],[886,596]],
               [[739,248],[846,234],[889,293],[778,310]],
               [[1009,866],[1158,839],[1215,969],[1059,997]]],float)

def rim_metrics(out,corners,edge):
    p=np.c_[corners,np.ones(4)]@np.linalg.inv(out['top_to_pixel']).T
    w=edge*p[:,:2]/p[:,2:]
    v=w[2]-w[1]
    n=np.array([v[1],-v[0]])/np.linalg.norm(v)
    return dict(gap_mm=float(-w[1]@n-edge/2*sum(abs(n))),
                rim_edges_mm=np.linalg.norm(np.roll(w,1,axis=0)-w,axis=1).tolist())

if __name__=='__main__':
    from front import Front,TRAY
    from pick import run
    rows=json.loads((PHOTO.parent/'observations.json').read_text())
    out=fit(TOPS)
    edge=TRAY['approx_cube_edge_mm']
    assert TRAY['reported']['height']*10==edge and rows[-1]['frame']==PHOTO.name
    stats=rim_metrics(out,rows[-1]['objects']['tray']['corners'],edge)
    print(stats)
    b=Front(tops=TOPS)
    trials=[]
    for tilt in (0,.25):
        b.tilt=tilt
        for target,when in [('red',None),('blue',None),('green',None),('blue',.6),('green',.6)]:
            r,_=run(b,target,when)
            trials.append(dict(tilt=tilt,**r))
            print(tilt,target,when,r['success'])
    data=dict(source=str(PHOTO.relative_to(ROOT)),manual_top_pixels=TOPS.tolist(),base_calibrated=False,
              automatic_status_counts={k:sum(r['objects'][k]['status']=='ok' for r in rows) for k in rows[0]['objects']},
              frame_count=len(rows),rms_px=out['rms_px'],distances_mm=(edge*np.array(out['distances'])).tolist(),
              simulation_assumed_xy_mm=b.xy,trials=trials,**stats)
    (ROOT/'M3-02-retake.json').write_text(json.dumps(data,indent=2)+'\n')
