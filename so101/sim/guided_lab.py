"""Student-authored MJCF fragments and a small, offline MuJoCo harness."""
import ast
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj
from experiment import Lab, MODEL, Q0, GRIP

HERE=Path(__file__).resolve().parent
NAMES=['01_desk.xml','02_red.xml','03_step.py','04_colors.xml','05_tray.xml','06_switch.py']
LESSONS=[
('桌面','让桌面上表面与基座齐平',
 '你正在编辑 worldbody 里的一个 geom（几何体）。pos 是中心的 x、y、z，size 是三个方向的半长，单位都是米。只改 pos 的第三个数，让桌面上表面恰好位于 z = 0。',
 '<geom name="desk" type="box"\n      pos="0.19 0 -0.060"\n      size="0.44 0.38 0.020"\n      rgba="0.19 0.34 0.42 1"/>',
 '先找桌面中心的高度，再想想从中心到上表面要走多远。','上表面 z = 中心 z ＋ 竖直半长。注意负号。','如果把竖直半长加倍，中心应该往哪个方向移？'),
('红块','让红块拥有独立的运动自由度',
 'body 是刚体，geom 给它形状与质量。红块中心初始高度 0.09 m，边长 0.03 m。它现在被固定在空中。把注释行换成一个允许自由平移和转动的关节标签，再编译。',
 '<body name="red_block" pos="0.26 -0.075 0.09">\n  <!-- 在这里加自由关节 -->\n  <geom name="red" type="box"\n        size="0.015 0.015 0.015"\n        rgba="0.94 0.04 0.04 1"/>\n</body>',
 '现在只有机械臂的六个位置量。一个自由刚体在三维空间有六个运动自由度。','MJCF 的自由关节简写叫 freejoint。无内容的 XML 标签写作 <标签名/>。','为什么加入一个自由刚体后，nq 增加 7 而 nv 只增加 6？'),
('步进','亲手写一次仿真循环',
 'm 存模型，d 存当前状态。每步 0.005 秒。写一个循环推进 0.50 秒，观察红块如何落到桌面。只改次数和缩进的函数名。每次运行从初始状态开始。',
 'for i in range(10):\n    mj.mj_forward(m, d)',
 'range(n) 会重复 n 次。mj_forward 计算当前状态，不推进时间。先把它换成推进一步的函数。','用 mj.mj_step(m, d)。循环次数 = 总时长 ÷ 单步时长。缩进表示这行属于循环。','落稳后中心高度为什么接近 15 mm，而不是 0？'),
('三色块','亲手补上第二个自由方块',
 '下面已经有蓝块。复制整个 body 到末尾，把新副本的名字改为 green_block 和 green。新中心设为 0.33 -0.065 0.015，并改成绿色。红块会从上一步自动载入。',
 '<body name="blue_block" pos="0.19 -0.105 0.015">\n  <freejoint/>\n  <geom name="blue" type="box"\n        size="0.015 0.015 0.015"\n        rgba="0.05 0.25 0.93 1"/>\n</body>',
 '每个 body 和 geom 都要有独立名字。新块需要自己的自由关节。','rgba 的四个数依次为红、绿、蓝、透明度。让第二项最大，例如 0.05 0.67 0.22 1。','现在有三个自由刚体。nq、nv、nu 分别是多少？'),
('白盒','把固定白盒放到桌面上',
 '这是固定在世界坐标系下的盒子。它的底板和四面侧壁已预制，坐标都相对于盒子。只改 body 的 pos。让盒中心位于 x=0.25 m、y=0.206 m，盒底接触桌面。',
 '<body name="white_tray" pos="0.25 0.206 0.06">\n  <!-- 内部五块几何体由实验台补齐 -->\n</body>',
 '盒底板的局部中心在 z=0.003 m，竖直半长 0.003 m。','世界最低点 = body 的 z ＋ 底板局部 z − 底板半长。','为什么加了五块几何体，nu 仍然不变？'),
('改令','实验 B / C · 红块途中改去蓝块',
 '复用已验证的 IK。先运行默认设置，观察 0.60 秒改令后仍在执行什么。然后改最后一行，让新目标立即接管。可改成 green 或更改切换时刻。只到方块上方，不抓取。',
 'target = "blue"\nswitch_s = 0.60\ncancel_old = False',
 'target 是新目标，switch_s 是改令时刻。False 保留第一段指令直到 1.50 秒，True 取消剩余指令。','先跑一次 False，再保持前两行不变改为 True。观察旧指令持续时间与速度峰值。','取消队列后速度会连续吗？比较两次数据，再决定怎样设计下一版。')
]

def require(condition,message):
    if not condition: raise ValueError(message)

def fragment(src,index):
    require(len(src)<3500 and '<!' not in src.replace('<!--',''), '只接受简短的 MJCF 标签或普通注释。')
    try: nodes=list(ET.fromstring('<worldbody>\n'+src+'\n</worldbody>'))
    except ET.ParseError as e: raise ValueError(f'XML 第 {max(1,e.position[0]-1)} 行附近，检查引号和闭合标签。')
    require(len(nodes)<=2,'本关最多两个顶层标签。')
    for node in nodes:
        require(node.tag==('geom' if index==0 else 'body'),'请保留最外层标签。')
        for tag in node.iter():
            require(tag.tag in ('geom','body','freejoint') and set(tag.attrib)<={'pos','size','rgba','name','type'},'只使用模板中的 body、geom 和 freejoint 属性。')
            require(len(tag)<=2 and (tag.tag=='body' or not len(tag)),'请检查关节或几何体的层级。')
            if tag.tag=='geom': require(tag.get('type')=='box','本关使用 box。')
            for key,n in [('pos',3),('size',3),('rgba',4)]:
                if key in tag.attrib:
                    nums=[float(v) for v in tag.get(key).split()]
                    require(len(nums)==n and all(math.isfinite(v) and abs(v)<=1 for v in nums),f'{key} 需要 {n} 个有限小数，位置和尺寸使用米。')
                    if key=='size': require(min(nums)>=.001,'半长必须至少为 0.001 m。')
                    if key=='rgba': require(min(nums)>=0 and nums[-1]==1,'颜色值在 0 到 1 之间，本课透明度设为 1。')
    if index==4:
        require(len(nodes)==1 and len(nodes[0])==0 and nodes[0].get('name')=='white_tray','请保留白盒名称及空的 body。')
        for name,pos,size in [('floor','0 0 .003','.074 .062 .003'),('x1','.071 0 .019','.003 .062 .019'),('x-1','-.071 0 .019','.003 .062 .019'),('y1','0 .059 .019','.068 .003 .019'),('y-1','0 -.059 .019','.068 .003 .019')]:
            ET.SubElement(nodes[0],'geom',name=name,pos=pos,size=size,rgba='.96 .96 .94 1',type='box')
    return nodes

def build(parts,level):
    tree=ET.parse(MODEL)
    tree.find('compiler').set('meshdir',str(MODEL.parent))
    world=tree.find('worldbody')
    for i in (0,1,3,4):
        if i<=level: world.extend(fragment(parts[i],i))
    ET.SubElement(world,'light',pos='.45 -.35 .85',dir='-.25 .35 -1',diffuse='.68 .68 .68')
    m=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    m.vis.headlight.ambient[:]=.4
    m.vis.headlight.diffuse[:]=.52
    d=mj.MjData(m)
    d.qpos[:6]=np.r_[Q0,GRIP]
    d.ctrl[:]=d.qpos[:6]
    mj.mj_forward(m,d)
    return m,d

def check(m,d,level):
    require(np.allclose(m.geom('desk').size,[.44,.38,.02]) and np.allclose(d.geom('desk').xpos,[.19,0,-.02]),'请只调整桌面中心高度，保留模板的尺寸与水平位置。')
    if level==0: return
    colors=['red'] if level<3 else ['red','blue','green']
    require(m.nq==6+7*len(colors) and m.nv==6+6*len(colors),'检查每个方块是否各有一个自由关节。')
    for i,(name,pos) in enumerate(zip(colors,[[.26,-.075,.09],[.19,-.105,.015],[.33,-.065,.015]])):
        geom=m.geom(name)
        require(geom.bodyid[0]==m.body(name+'_block').id and np.allclose(geom.size,.015) and np.allclose(d.geom(name).xpos,pos),f'检查 {name} 的名字、半长和初始坐标。')
        require(geom.rgba[:3].argmax()==[0,2,1][i],f'检查 {name} 的颜色分量。')
    if level>=4: require(np.allclose(d.body('white_tray').xpos,[.25,.206,0]),'白盒底面还没有与桌面齐平。')

def parse_loop(src):
    # Recognize exactly one for loop and one MuJoCo function. Never eval source.
    t=ast.parse(src).body
    require(len(t)==1 and isinstance(t[0],ast.For) and len(t[0].body)==1 and not t[0].orelse,'请写一个 for 循环，循环里只放一条调用。')
    f=t[0]
    require(isinstance(f.target,ast.Name) and f.target.id=='i' and isinstance(f.iter,ast.Call) and ast.unparse(f.iter.func)=='range' and len(f.iter.args)==1 and not f.iter.keywords,'使用 for i in range(整数) 的格式。')
    n=ast.literal_eval(f.iter.args[0])
    require(type(n)==int and 1<=n<=400,'本实验接受 1 到 400 步。')
    op=ast.unparse(f.body[0])
    require(op in ('mj.mj_step(m, d)','mj.mj_forward(m, d)'),'只支持 mj.mj_step 或 mj.mj_forward，传入 m 和 d。')
    return n,mj.mj_step if 'mj_step' in op else mj.mj_forward

def switch_params(src):
    vals={}
    for expr in ast.parse(src).body:
        require(isinstance(expr,ast.Assign) and len(expr.targets)==1 and isinstance(expr.targets[0],ast.Name),'请使用模板中的三行赋值。')
        vals[expr.targets[0].id]=ast.literal_eval(expr.value)
    require(set(vals)=={'target','switch_s','cancel_old'},'请保留三个变量名。')
    target,t,cancel=vals['target'],vals['switch_s'],vals['cancel_old']
    require(target in ('blue','green') and type(t) in (int,float) and .2<=t<=1.2 and type(cancel)==bool,'目标填 "blue" 或 "green"，时刻填 0.2 到 1.2，取消标志填 True 或 False。')
    return target,t,cancel

def trial(m,d,parts,level):
    """Yield sampled state for playback; one validated simulation step at a time."""
    check(m,d,level)
    dt=m.opt.timestep
    steps,op=parse_loop(parts[2])
    if level==2:
        for i in range(steps):
            op(m,d)
            if i%4==3: yield None
        mj.mj_forward(m,d)
        z=d.body('red_block').xpos[2]
        require(abs(d.time-.5)<1e-8,f'时间为 {d.time:.3f} s，目标是 0.500 s。检查函数名与循环次数。')
        require(abs(z-.015)<.001,'红块没有落稳，请检查桌面和自由关节。')
        return f'红块中心 z = {1000*z:.1f} mm'
    require(steps==100 and op==mj.mj_step,'先完成第 03 关的 0.5 秒循环。')
    target,t,cancel=switch_params(parts[5])
    lab=Lab()
    def above(name):
        p=d.body(name+'_block').xpos.copy()
        p[2]=.1
        return p
    dest=above(target)
    red=lab.ik(above('red'))[0]
    new=lab.ik(dest)[0]
    switch=round(t/dt)
    replace=switch if cancel else round(1.5/dt)
    init=Q0.copy()
    peak=0.
    for i in range(round(3.4/dt)):
        if i==replace: init=d.qpos[:5].copy()
        u=min(1.,(i if i<replace else i-replace)*dt/1.5)
        goal=red if i<replace else new
        d.ctrl[:5]=init+(goal-init)*u*u*(3-2*u)
        op(m,d)
        peak=max(peak,float(abs(d.qvel[0])))
        if i%4==3:
            mj.mj_forward(m,d)
            yield ('红' if i<switch else ('蓝' if target=='blue' else '绿'), '红' if i<replace else ('蓝' if target=='blue' else '绿'))
    err=np.linalg.norm(d.site('gripper_frame').xpos[:2]-dest[:2])*1000
    return dict(target=target,switch_s=switch*dt,cancel=cancel,stale_s=(replace-switch)*dt,peak_rad_s=peak,xy_mm=float(err))
