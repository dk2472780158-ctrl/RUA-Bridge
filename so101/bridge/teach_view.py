"""Offline inspection only. Images stay next to the generated viewer."""
import json
import re


def render(folder, samples, events):
    for sample in samples:
        for role, view in sample['views'].items():
            name = view['file']
            if not re.fullmatch(role + r'-[0-9]+\.jpg', name) or not (folder/name).is_file():
                raise ValueError(name)
    marks = [('开始', 0)] + [('夹爪变化', e['before']['t']) for e in events]
    if folder.name == '1797965495681873000':
        marks.extend([('夹持搬运', 48.103), ('靠近盒口', 51.569), ('脱离前', 53.291), ('已脱离', 53.552), ('红块入盒', 53.905)])
    marks.append(('结束', samples[-1]['t']))
    data = json.dumps([samples, marks], ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    (folder/'index.html').write_text(PAGE.replace('__DATA__', data), encoding='utf-8')


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RUA-Bridge · SO-101 示教回放</title>
<style>
body{background:#111925;color:#edf5ff;font:16px system-ui;max-width:1280px;margin:auto;padding:3vw}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px}img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#060c16}
p,section{color:#adbed4}button{background:#283951;color:white;padding:10px 15px;border:0;border-radius:8px;margin:4px;cursor:pointer}
button:hover,#play{background:#007968}input{width:100%;accent-color:#38d7bd}output{font:18px monospace}
@media(max-width:650px){main{grid-template-columns:1fr}}
</style>
<h2>RUA-Bridge　/　SO-101 手动示教</h2>
<p>离线回放 · 六轴未使能 · 按 Mac 接收时间近似对齐，偏差超过 350 ms 时留空</p>
<main><section>固定相机 <span id="fixedTime"></span><img id="fixed" alt="无对应画面"></section>
<section>腕部相机 <span id="wristTime"></span><img id="wrist" alt="无对应画面"></section></main>
<input type="range" min="0" id="seek" aria-label="时间">
<nav id="marks"><button id="play">播放</button></nav><p><output id="info"></output></p>
<script>
const [rows,marks]=__DATA__;
const get=id=>document.getElementById(id), seek=get('seek'), play=get('play');
seek.max=rows.length-1;
let timer;
function stop(){clearTimeout(timer);play.textContent='播放';timer=null}
function show(i){
  seek.value=i;
  const r=rows[i];
  get('info').textContent=r.t.toFixed(2)+' / '+rows.at(-1).t+' 秒　关节原始读数 '+r.ticks.slice(0,5).join(' · ')+'　夹爪 '+r.ticks[5];
  for(const k of ['fixed','wrist']){
    const v=r.views[k], img=get(k);
    if(!v)img.removeAttribute('src');
    else if(img.getAttribute('src')!==v.file)img.src=v.file;
    get(k+'Time').textContent=v?v.receipt_offset_ms+' ms':'缺帧';
  }
}
function tick(i){
  show(i);
  if(i===rows.length-1)return stop();
  timer=setTimeout(()=>tick(i+1),1000*(rows[i+1].t-rows[i].t));
}
function jump(t){
  stop();
  show(rows.reduce((a,r,i)=>Math.abs(r.t-t)<Math.abs(rows[a].t-t)?i:a,0));
}
for(const [label,t] of marks){
  const b=document.createElement('button');b.textContent=label;b.onclick=()=>jump(t);get('marks').append(b)
}
seek.oninput=()=>{stop();show(+seek.value)};
play.onclick=()=>{if(timer)return stop();play.textContent='暂停';tick(seek.value===seek.max?0:+seek.value)};
jump(marks[1][1]);
</script></html>"""
