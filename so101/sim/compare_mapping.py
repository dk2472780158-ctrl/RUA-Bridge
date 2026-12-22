"""Compare two hypothetical encoder signs in simulation. No hardware interface."""
import base64, io, json
from pathlib import Path
import numpy as np
from experiment import Lab, Q0, GRIP
from view import View

ROOT = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/'field'/name).read_text(encoding='utf-8-sig'))

def report():
    c=read('so101-calibration-v1.json')
    s=read(c['source_sweep'])
    raw=read('latest-joints.json')['raw_ticks']
    lab=Lab()
    assert len(raw)==len(c['joints'])==len(s['axes'])==6
    rows=[]
    for k,(j,a,x) in enumerate(zip(c['joints'],s['axes'],raw)):
        assert j['id']==a['id']==k+1 and j['name']==a['joint']==lab.m.joint(k).name
        assert all(j[key]==a[key] for key in ('raw_min','raw_max','soft_min','soft_max'))
        lo,hi=j['soft_min'],j['soft_max']
        diff=x-np.clip(x,lo,hi)
        model_span=np.degrees(np.diff(lab.m.jnt_range[k])[0])
        soft=(hi-lo)*360/c['ticks_per_rev']
        state=f'超过上限 {diff}' if diff>0 else f'低于下限 {-diff}' if diff<0 else '范围内'
        rows.append(f'<tr><td>{k+1} · {j["name"]}</td><td>{x}</td><td>{lo} – {hi}</td><td>{soft:.2f}°</td><td>{model_span:.2f}°</td><td class="{"bad" if diff else ""}">{state}</td></tr>')
    gap=raw[2]-c['joints'][2]['soft_max']
    assert gap==55, 'This lesson uses the original 3213 snapshot only'
    angle=gap*2*np.pi/c['ticks_per_rev']
    view=View()
    panels=[]
    try:
        for sign,label in ((1,'假设 A · 同向'),(-1,'假设 B · 反向')):
            q=Q0.copy()
            q[2]+=sign*angle
            xyz=lab.fk(q)
            delta=(xyz-lab.p0)*1000
            pic=view.image(np.r_[q,GRIP],lab.p0,[])
            buf=io.BytesIO()
            pic.save(buf,format='PNG')
            img=base64.b64encode(buf.getvalue()).decode()
            panels.append(f'<article><b>{label}</b><img src="data:image/png;base64,{img}"><strong>末端高度变化 {delta[2]:+.2f} mm</strong>水平 X 方向变化 {delta[0]:+.2f} mm</article>')
            print(label,delta)
    finally:
        view.close()
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 · 编码器与模型方向</title>
<style>body{font:16px/1.7 system-ui;color:#142f3a;background:#f2f6f7;max-width:1040px;margin:36px auto;padding:0 16px}h1{font-size:clamp(23px,4vw,36px);line-height:1.3}header,b,strong{color:#006d66}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:18px}article,section{padding:18px;background:white;border-radius:14px}img{width:100%;border-radius:9px;display:block;margin:12px 0}strong{display:block;font-size:21px}.bad{color:#bf3c1b;font-weight:700}section{overflow:auto;margin:16px 0}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}td,th{padding:8px;border-bottom:1px solid #dae4e8}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;font-weight:bold}</style>
<header>RUA-Bridge　/　SO-101　/　离线仿真课 02</header>
<h1>同样增加 55 格，夹爪会上升还是下降？</h1>
<p>旧快照中，肘部读数 3213 比软件上限 3158 高 55 格。借用这个差值做两次假设实验，固定其余关节。红点是共同起点，青点是变化后的夹爪参考点。以下两个姿态都不是实测姿态。</p>
<main>"""+''.join(panels)+"""</main>
<section><details><summary>先算一算，55 格对应多少度？点击查看计算</summary>按每圈 4096 格计算，55 × 360° ÷ 4096 ≈ 4.83°。在相同仿真起点，肘角从 0.4 rad 分别增加和减少 0.08437 rad。这里假设一比一传动，尚未验证实物的方向与零位。</details></section>
<h2>原始位置和模型行程对照</h2>
<section><table><tr><th>关节</th><th>读数</th><th>软件范围</th><th>软件跨度换算</th><th>模型跨度</th><th>读数检查</th></tr>"""+''.join(rows)+"""</table></section>
<p>同一关节的原始行程、软件范围和模型允许范围用途不同。跨度接近也不能确定零位。夹爪一行只比较驱动行程，不能换算为指尖距离。六轴扫限位记录均未提供模型零位。请勿将表中数值直接写入 qpos 或用作运动目标。</p></html>"""
    (ROOT/'关节方向实验.html').write_text(html,encoding='utf-8')
if __name__=='__main__': report()
