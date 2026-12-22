"""Wrist image evidence only, independent of any motor interface."""
from wrist_check import measure,Image
from rua_verify_tray import check
import json
from pathlib import Path


def alignment(im):
    result=measure(im,diagnostic=True)
    if 'tip_px' in result:
        (left,_),(right,_)=result['tip_px']
        lo,_,hi,_=result['visible_red_box_px']
        result.update(span_px=right-left,red_width_px=hi-lo,
                      projected_margins_px=[lo-left,right-hi])
    return result


def review(folder):
    real=json.loads((folder/'readback.json').read_text())
    if real['enable_after']!=[0]*6 or real['after']['raw_ticks']!=real['raw_ticks']:
        raise ValueError('Unstable or enabled')
    fixed=check(folder/'fixed.jpg',red_only=True)
    with Image.open(folder/'wrist.jpg') as im:
        wrist=alignment(im)
    report=dict(fixed=fixed,wrist=wrist,latest_ticks=real['raw_ticks'],
                goal_delta=real['goal_check']['delta'],position=real['position'],
                motion_allowed=False,depth_verified=False,hardware_synchronized=False)
    (folder/'alignment.json').write_text(json.dumps(report,indent=2))
    return report


def page(folder,r):
    w=r['wrist']
    if 'tip_px' not in w:
        raise ValueError('No tip pair')
    (x1,y1),(x2,y2)=w['tip_px']
    left,top,right,bottom=w['visible_red_box_px']
    center=w['red_box_mid_x_px']
    mid=w['jaw_mid_x_px']
    dx=w['dx_px']
    state='偏左' if dx<0 else '偏右' if dx>0 else '重合'
    html=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>RUA-Bridge 红块定位</title>
    <style>body{{margin:3% auto;width:94%;max-width:920px;background:#101d2b;color:#f4fafb;font:16px/1.6 system-ui}}
    small{{color:#acc2d0}} svg,img{{width:100%;border-radius:12px}} b{{color:#66e8ce}} em{{color:#ffd052}}</style>
    <small>RUA-Bridge / SO-101　单次实拍　只读</small><h1>红块中心{state} {abs(dx):g} 像素</h1>
    <p><b>青线为两指中点</b>　<em>黄线为可见红块外框中心</em>　指尖水平间距 {x2-x1:g} 像素</p>
    <svg viewBox="0 0 1280 720"><image href="wrist.jpg" width="1280" height="720"/>
    <path d="M{center} {top}V{bottom}" stroke="#ffd052" stroke-width="4"/>
    <path d="M{mid} {top}V{bottom} M{x1} {y1} L{x2} {y2}" stroke="#15eac7" stroke-width="4" stroke-dasharray="9 6"/>
    <circle cx="{x1}" cy="{y1}" r="9" fill="#15eac7"/><circle cx="{x2}" cy="{y2}" r="9" fill="#15eac7"/></svg>
    <p>仅显示二维投影。指尖与红块距镜头不同，像素差不能直接换算成可抓取距离。</p>
    <h2>固定相机</h2><img src="fixed.jpg"><small>绿块被截断，未验证整体工作区。未执行动作。</small></html>"""
    (folder/'index.html').write_text(html)


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    report=review(folder)
    page(folder,report)
    print(report['wrist'])
