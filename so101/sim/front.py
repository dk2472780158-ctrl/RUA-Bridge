"""Uncalibrated layout hypothesis. All distances are simulation inputs."""
import hashlib
import xml.etree.ElementTree as ET
from switch_bench import Bench, WORK, mj

XY_MM={'blue_block':(220,-130),'red_block':(190,0),'green_block':(160,120),'white_tray':(330,0)}

class Front(Bench):
    def __init__(self,tilt=.25,folder=WORK):
        super().__init__(folder)
        tree=ET.parse(folder/'场景-05.xml')
        for key,(x,y) in XY_MM.items():
            node=tree.find(f".//body[@name='{key}']")
            height=0 if key=='white_tray' else .015
            node.set('pos',f'{x/1000} {y/1000} {height}')
        xml=ET.tostring(tree.getroot(),encoding='unicode')
        self.digest=hashlib.sha256(xml.encode()).hexdigest()
        self.m=mj.MjModel.from_xml_string(xml)
        d=self.reset()
        self.pos={k:d.geom(k).xpos.copy() for k in self.pos}
        self.q={}  # Old hover targets are invalid for this layout.
        self.tilt=tilt
        self.drop=d.geom('floor').xpos[:2].copy()
        self.drop[0]-=.010

def front_camera():
    cam=mj.MjvCamera()
    cam.lookat[:]=[.192,0,.043]
    cam.azimuth,cam.elevation,cam.distance=-90,-47,.59
    return cam

if __name__=='__main__':
    import json
    import math
    from pick import run,COLORS
    b=Front()
    rows=[]
    for tilt in (0,.25,.45):
        b.tilt=tilt
        cases=[(k,None) for k in COLORS]+[(k,t) for k in COLORS[1:] for t in (.3,.6,1.2)]
        for color,t in cases:
            try:
                r,_=run(b,color,t)
            except ValueError as exc:
                if str(exc)!='仿真控制量超出范围': raise
                r=dict(target=color,switch_s=t,success=False,blocked=str(exc))
            r['tilt_rad']=tilt
            rows.append(r)
        print(round(math.degrees(tilt),1),sum(r['success'] for r in rows[-9:]),'of 9')
    report=dict(calibrated=False,xy_mm=XY_MM,scene=b.digest,mujoco=mj.__version__,dt=b.dt,rows=rows)
    (b.folder.parent/'M2-05-front.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
