"""Render a labelled side schematic of the three horizontal axles, offline."""
from height_review import ROOT,load_model,mj,np


def hull(points):
    pts=sorted(set(map(tuple,np.round(points,1))))
    def half(seq):
        h=[]
        for p in seq:
            while len(h)>1:
                a,b=h[-2:]
                if (b[0]-a[0])*(p[1]-a[1])>(b[1]-a[1])*(p[0]-a[0]): break
                h.pop()
            h.append(p)
        return h
    return half(pts)[:-1]+half(pts[::-1])[:-1]


def svg():
    m=load_model()
    d=mj.MjData(m)
    d.qpos[:6]=[0,-.7,.65,.75,0,.3]
    mj.mj_forward(m,d)
    def screen(p):
        return p[..., [0,2]]*[2,-2]+[220,635]
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 740" width="940" height="740" font-family="PingFang SC,sans-serif">',
           '<rect width="940" height="740" fill="#f5f8fa"/>',
           '<text x="40" y="48" font-size="26" fill="#15364b" font-weight="bold">SO-101  ·  侧面认轴示意</text>',
           '<text x="40" y="82" font-size="18" fill="#485e70">仅用于辨认位置。保持原姿态，不用摆成图中形状。</text>']
    for i,g in enumerate(m.geom_dataid):
        if g<0: continue
        start=m.mesh_vertadr[g]
        v=m.mesh_vert[start:start+m.mesh_vertnum[g]]
        w=(v@d.geom(i).xmat.reshape(3,3).T+d.geom(i).xpos)*1000
        pts=' '.join(f'{x},{y}' for x,y in hull(screen(w)))
        fill='#637e91' if 'sts3215' in m.mesh(g).name else '#c6d6df'
        lines.append(f'<polygon points="{pts}" fill="{fill}" stroke="#506a7c" stroke-width="1.4"/>')
    lines.append('<path d="M40 635 H900" stroke="#233d50" stroke-width="5"/>')
    for j,(tag,col,x0) in enumerate([('肩轴','#096e64',120),('肘轴','#ae4a13',62),('腕轴','#285bb2',880)],1):
        x,y=screen(d.xanchor[j]*1000)
        lines.extend([f'<path d="M{x} {y} H{x0} V635" fill="none" stroke="{col}" stroke-width="2.5" stroke-dasharray="8 4"/>',
                      f'<circle cx="{x}" cy="{y}" r="12" fill="{col}" stroke="white" stroke-width="3"/>',
                      f'<path d="M{x0-10} 635 h20" stroke="{col}" stroke-width="6"/>',
                      f'<text x="{x0}" y="{y-16}" fill="{col}" text-anchor="middle" font-size="23" font-weight="bold">{tag}</text>'])
    lines.append('<text x="470" y="693" text-anchor="middle" font-size="21" fill="#15364b">从放方块的桌面竖直量到转轴中心，按肩、肘、腕的顺序记录。</text></svg>')
    return '\n'.join(lines)


if __name__=='__main__':
    (ROOT/'sim/axis-guide.svg').write_text(svg())
