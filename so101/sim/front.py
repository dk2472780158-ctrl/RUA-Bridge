"""Uncalibrated layout hypothesis. All distances are simulation inputs."""
import hashlib, json
from pathlib import Path
import xml.etree.ElementTree as ET
from switch_bench import Bench, WORK, mj
from table_fit import fit,CORNERS

TRAY=json.loads(Path(__file__).with_name('tray_dimensions.json').read_text())
# Collinear hypothesis: the near long edge is normal to the base-to-red ray.
XY_MM={'red_block':(TRAY['base_to_red_center_mm'],0),
       'white_tray':(TRAY['base_to_near_outer_edge_mm']+5*TRAY['reported']['width'],0)}
cx,cy=XY_MM['red_block']
for key,(u,v) in zip(('red_block','blue_block','green_block'),fit(CORNERS)['red_blue_green']):
    edge=TRAY['approx_cube_edge_mm']
    XY_MM[key]=(round(cx-u*edge,2),round(cy+v*edge,2))

def resize_tray(tree, width_mm=None):
    # Dimensions are outer extents. The mesh approximates a straight-sided tray.
    x=TRAY['reported']['width']/200 if width_mm is None else width_mm/2000
    y=TRAY['reported']['length']/200
    w=TRAY['assumed_wall_mm']/2000
    h=TRAY['reported']['height']/200
    z=TRAY['assumed_floor_mm']/2000
    if not (min(x,y)>2*w>0 and h>z>0):
        raise ValueError('白盒尺寸无效')
    def geom(name,size,pos):
        obj=tree.find(f".//body[@name='white_tray']/geom[@name='{name}']")
        obj.set('size',' '.join(map(str,size)))
        obj.set('pos',' '.join(map(str,pos)))
    geom('floor',(x,y,z),(0,0,z))
    for i in (1,-1):
        geom(f'x{i}',(w,y,h),(i*(x-w),0,h))
        geom(f'y{i}',(x-2*w,w,h),(0,i*(y-w),h))

class Front(Bench):
    def __init__(self,tilt=.25,folder=WORK,use_gap=True,tops=None,layout_mm=None,tray_width_mm=None):
        super().__init__(folder)
        tree=ET.parse(folder/'场景-05.xml')
        self.xy=dict(XY_MM)
        if tops is not None:
            for key,(u,v) in zip(('red_block','blue_block','green_block'),fit(tops)['red_blue_green']):
                self.xy[key]=(round(cx-u*edge,2),round(cy+v*edge,2))
        if use_gap:
            near=cx+edge/2+TRAY['red_to_near_wall_gap_mm']
            self.xy['white_tray']=(near+5*TRAY['reported']['width'],0)
        if layout_mm is not None:
            if set(layout_mm) != set(self.xy):
                raise ValueError('需要三个方块和白盒的完整布局')
            self.xy = dict(layout_mm)
        width=10*TRAY['reported']['width'] if tray_width_mm is None else tray_width_mm
        self.gap_mm=self.xy['white_tray'][0]-width/2-self.xy['red_block'][0]-edge/2
        for key,(x,y) in self.xy.items():
            node=tree.find(f".//body[@name='{key}']")
            height=0 if key=='white_tray' else TRAY['approx_cube_edge_mm']/2000
            if height:
                node.find('geom').set('size',' '.join([str(height)]*3))
            node.set('pos',f'{x/1000} {y/1000} {height}')
        resize_tray(tree,width)
        xml=ET.tostring(tree.getroot(),encoding='unicode')
        self.digest=hashlib.sha256(xml.encode()).hexdigest()
        self.m=mj.MjModel.from_xml_string(xml)
        d=self.reset()
        self.pos={k:d.geom(k).xpos.copy() for k in self.pos}
        self.q={}  # Old hover targets are invalid for this layout.
        self.tilt=tilt
        self.drop=d.geom('floor').xpos[:2].copy()
        self.drop[0]-=.003

def front_camera():
    cam=mj.MjvCamera()
    cam.lookat[:]=[.192,0,.043]
    cam.azimuth,cam.elevation,cam.distance=-90,-47,.59
    return cam

if __name__=='__main__':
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
                if str(exc) not in ('仿真控制量超出范围','抓取姿态求解未收敛'): raise
                r=dict(target=color,switch_s=t,success=False,blocked=str(exc))
            r['tilt_rad']=tilt
            rows.append(r)
        print(round(math.degrees(tilt),1),sum(r['success'] for r in rows[-9:]),'of 9')
    report=dict(calibrated=False,tray=TRAY,xy_mm=b.xy,scene=b.digest,mujoco=mj.__version__,dt=b.dt,rows=rows)
    (b.folder.parent/'M2-05-gap.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
