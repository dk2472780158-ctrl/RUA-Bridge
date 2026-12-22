"""Produce an offline interactive comparison from the MuJoCo checks."""
import base64,json
from tray_check import run,OUT
from pathlib import Path
rows=run()
names=['初始桌面','红块还在空中','红块跨在盒沿','放错了蓝块','多放了蓝块','落稳仅 0.05 秒','红块稳定入盒']
for name,r in zip(names,rows,strict=True):
    r['name']=name
    r['img']=base64.b64encode((OUT/(r['case']+'.jpg')).read_bytes()).decode()
page="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>SO-101 · 入盒判定</title>
<style>
body{margin:32px auto;max-width:1060px;padding:0 18px;font:16px/1.65 system-ui;background:#f3f6f8;color:#152b40}
h1{font-size:clamp(24px,4vw,36px);margin:8px 0}header,strong{color:#006c63}main{display:grid;grid-template-columns:1.6fr 1fr;gap:20px;margin:20px 0}
section{background:white;border-radius:14px;padding:16px}img{width:100%;display:block;border-radius:8px}button{font:inherit;cursor:pointer;color:inherit;background:white;border:1px solid #cddae4;border-radius:8px;padding:7px 12px;margin:4px}button.active{background:#13334c;color:white}article{padding:12px 0;border-bottom:1px solid #dce4eb}b{float:right;color:#007168}.err{color:#b74115}input{width:100%;accent-color:#007168}small{font-size:14px;color:#526775}h2{font-size:21px;margin:0 0 10px}@media(max-width:720px){main{grid-template-columns:1fr}}
</style><header>RUA-Bridge　/　SO-101　/　MuJoCo 离线实验 03</header>
<h1>红块在盒子上方，算放进去了吗？</h1>
<p>任务是只把红块放入白盒。切换测试场景，比较两种判分方式。七张图来自预设初始条件后的物理仿真，不包含模型抓取。</p>
<nav id="tabs"></nav><main><section><img id="pic" alt="当前测试场景"><small>青色小点代表夹爪参考点。桌面坐标为模拟设置。</small></section>
<section><h2 id="title"></h2><div id="lines"></div><p>稳定时间要求　<strong id="dur"></strong></p><input type="range" min="1" max="80" value="30" id="slider" aria-label="稳定时间要求（百分之一秒）"><div id="score"></div></section></main>
<section><strong>试一试</strong>　选择“落稳仅 0.05 秒”，将要求从 0.30 秒调到 0.04 秒，再调回去。预期标签保持不变，观察哪项判定翻转。<p>完整条件要求红块投影整体在盒内、接触盒底、脱离机械臂，线速度低于 0.01 m/s、角速度低于 0.1 rad/s，另两块投影与盒口分离。持续时间从连续满足全部条件的时刻算起。测试只验证当前固定水平盒与指定场景，不证明实机可靠性。</p></section>
<script>
const rows=DATA, el=id=>document.getElementById(id); let idx=1;
rows.forEach((r,i)=>{let b=document.createElement('button');b.textContent=r.name;b.onclick=()=>{idx=i;draw()};el('tabs').append(b)});
function draw(){
const s=Number(el('slider').value)/100,r=rows[idx],ok=x=>x.hold_s>=s;
[...el('tabs').children].forEach((b,i)=>b.classList.toggle('active',i===idx));
el('pic').src='data:image/jpeg;base64,'+r.img;el('title').textContent=r.name;el('dur').textContent=s.toFixed(2)+' 秒';
const line=(k,v)=>'<article>'+k+'<b class="'+(v===r.expected?'':'err')+'">'+(v?'完成':'未完成')+'</b></article>';
el('lines').innerHTML=line('预期标签',r.expected)+line('仅看中心坐标',r.xy)+line('检查接触与稳定时间',ok(r))+'<article>已连续满足 <b>'+r.hold_s.toFixed(2)+' 秒</b></article>';
el('score').textContent='七例中判错数：仅看中心 '+rows.filter(x=>x.xy!==x.expected).length+'，完整条件 '+rows.filter(x=>ok(x)!==x.expected).length+'。'}
el('slider').oninput=draw;draw();
</script></html>"""
(Path(__file__).resolve().parents[1]/'入盒判定实验.html').write_text(page.replace('=DATA,','='+json.dumps(rows,ensure_ascii=False)+','),encoding='utf8')
