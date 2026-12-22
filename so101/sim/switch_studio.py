"""MuJoCo instruction switching lab. Replays computed states, never accesses hardware."""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from workshop import BG,CARD,INK,DIM,MINT,GOLD,BLUE,frame,text,button
from switch_bench import Bench,MODES,WORK,valid,boundary,np,mj,json
import sys

class SwitchUI:
    def __init__(self,root,folder=WORK):
        self.root=root
        self.folder=folder
        self.b=Bench(folder)
        self.d=self.b.reset()
        self.dt=self.b.dt
        self.renderer=mj.Renderer(self.b.m,height=320,width=480)
        self.cam=mj.MjvCamera()
        self.cam.lookat[:]=[.19,.035,.09]
        self.cam.azimuth,self.cam.elevation,self.cam.distance=155,-50,.77
        self.job=None
        self.mode='C'
        self.target='blue'
        self.when=.6
        self.params=None
        self.frame=0
        root.title('SO-101   /   M2-02b   ·   我的改令实验')
        root.geometry('1150x700');root.minsize(1100,670);root.configure(bg=BG)
        outer=frame(root,BG);outer.pack(fill='both',expand=True,padx=15,pady=12)
        top=frame(outer,BG);top.pack(fill='x',pady=(0,10))
        text(top,'SO-101  /  改令实验',20,MINT,True).pack(side='left',padx=(0,20))
        self.nav=[]
        for i,title in enumerate(['07  找到跳变','08  写速度项','09  换时刻验证']):
            item=button(top,title,lambda j=i:self.lesson(j))
            item.pack(side='left',padx=4)
            self.nav.append(item)
        text(top,'场景-05.xml   ·   无硬件连接',14,DIM).pack(side='right')
        left=frame(outer,BG,width=480);left.pack(side='left',fill='y');left.pack_propagate(False)
        self.img=text(left);self.img.pack()
        self.status=text(left,'',15,MINT,True);self.status.pack(fill='x',pady=6)
        self.slider=ttk.Scale(left,from_=0,to=1,command=self.scrub)
        self.slider.pack(fill='x')
        bar=frame(left,BG);bar.pack(fill='x',pady=7)
        for title,fn in [('播放 / 暂停',self.play),('改令前',lambda:self.shift(-1)),('改令后',lambda:self.shift(0)),('末帧',lambda:self.go(len(self.r['q'])-1))]:
            button(bar,title,fn).pack(side='left',padx=(0,6))
        self.plot=tk.Canvas(left,bg=CARD,height=148,highlightthickness=0)
        self.plot.pack(fill='x')
        text(left,'J1  ·  横轴按每步开始时间，实际角取该步末值。白线为改令点。',13,DIM).pack(fill='x',pady=4)
        right=frame(outer,padx=15,pady=12)
        right.pack(side='left',fill='both',expand=True,padx=(16,0))
        self.head=text(right,'',20,INK,True);self.head.pack(fill='x')
        self.desc=text(right,'',15,DIM,wraplength=515,height=4);self.desc.pack(fill='x')
        self.tools=frame(right);self.tools.pack(fill='x',pady=5)
        self.message=text(right,'',14,GOLD,wraplength=515,height=3);self.message.pack(fill='x')
        self.grid=frame(right);self.grid.pack(fill='x',pady=4)
        self.labels={}
        for i,row in enumerate([['选择方案','旧令 s','帧差 rad','加速峰','XY mm']]+[[k+'  '+name,'','','',''] for k,name in MODES.items()]):
            items=[]
            for j,v in enumerate(row):
                box=text(self.grid,v,14 if i else 13,INK if i else DIM,padx=6,pady=7)
                box.grid(row=i,column=j,sticky='ew',pady=1)
                self.grid.columnconfigure(j,weight=1)
                if i:
                    box.config(cursor='hand2')
                    box.bind('<Button-1>',lambda e,k=row[0][0]:self.choose(k))
                items.append(box)
            if i:self.labels[row[0][0]]=items
        text(right,'帧差为切换前后两条 J1 参考角之差的绝对值。加速峰为改令后 100 ms 内 J1 角加速度绝对值的最大值，单位 rad/s²。A 始终去红块，仅作参照。',13,DIM,wraplength=510).pack(fill='x',pady=5)
        self.result=text(right,'',14,MINT,True,wraplength=510);self.result.pack(fill='x',pady=2)
        self.vars=[tk.StringVar(value='') for _ in range(3)]
        self.cache=folder/'08_coefficients.json'
        if self.cache.exists():
            vals=json.loads(self.cache.read_text())
            if valid(vals):
                self.params=vals
                for v,x in zip(self.vars,vals):v.set(str(x))
        self.lesson(0)
        self.compute(False)
        root.protocol('WM_DELETE_WINDOW',self.close)
    def lesson(self,i):
        self.stop()
        for j,item in enumerate(self.nav):item.config(bg='#235351' if i==j else CARD,fg=MINT if i==j else INK)
        for w in self.tools.winfo_children():w.destroy()
        self.message.config(text='')
        def add(title,fn):button(self.tools,title,fn).pack(side='left',padx=(0,6))
        if i==0:
            self.head.config(text='旧指令取消了，速度就平稳了吗？')
            self.desc.config(text='先点 C，再交替点「改令前」「改令后」。橙线是给电机的参考角，青线是关节实际角。看看哪一条变化更大。再点 B，对比同一时刻。')
            add('B  保留旧令',lambda:self.choose('B'))
            add('C  立即取消',lambda:self.choose('C'))
            add('保存本次对照',self.save)
            self.message.config(text='下表可直接点击。轨迹由你的场景和第 03 关步进函数计算。数值只反映仿真到点。')
        elif i==1:
            self.head.config(text='为新轨迹补上初速度')
            self.desc.config(text='u 表示进度，范围 0 到 1。给原位置曲线加上 T × 当前速度 × h(u)。填写 h(u) = a·u + b·u² + c·u³ 的系数。目标是起点斜率 1、终点值 0、终点斜率 0。')
            for label,v in zip('abc',self.vars):
                text(self.tools,label+' ',15,MINT).pack(side='left')
                tk.Entry(self.tools,width=4,font=('Menlo',-16),textvariable=v).pack(side='left',padx=(0,9))
            add('检查并仿真',self.solve)
            add('提示',lambda:self.message.config(text='依次检查 a = 1，a + b + c = 0，a + 2b + 3c = 0。先用第二式消掉 b，再代入第三式。'))
            self.message.config(text='D 与 E 都用实测速度。D 从实测角开始，E 从原参考曲线在切换时刻的位置开始。填对后会保存系数和配对数据。')
        else:
            self.head.config(text='先预测，再更换改令时机')
            self.desc.config(text='红块的原计划在 1.50 秒结束。先测 0.60 秒，再测 1.80 秒。比较 B 和 C 何时重合。最后把目标换成绿块，观察是否还能得出同样的结论。')
            self.color=tk.StringVar(value='蓝' if self.target=='blue' else '绿')
            self.timevar=tk.StringVar(value=f'{self.when:.2f}')
            for label,var,vals in [('颜色',self.color,['蓝','绿']),('改令 / s',self.timevar,['0.25','0.60','1.20','1.80'])]:
                text(self.tools,label,14).pack(side='left')
                ttk.Combobox(self.tools,textvariable=var,values=vals,state='readonly',width=5).pack(side='left',padx=6)
            add('运行并记录',self.change)
            self.message.config(text='每次只改一个条件。日志保存在「我的实验 / 07_trials.jsonl」。换时刻也会重算 A 组参照窗口。')
    def solve(self):
        try:
            vals=[float(v.get()) for v in self.vars]
            if not all(np.isfinite(vals)) or max(map(abs,vals))>100:raise ValueError()
        except ValueError:
            self.message.config(text='请在 a、b、c 中分别填一个小整数或小数。');return
        if not valid(vals):
            a,b,c=boundary(*vals)
            self.message.config(text=f'当前：起点斜率 {a:g}，终点值 {b:g}，终点斜率 {c:g}。与目标 (1, 0, 0) 对照，试着先满足第一项。表格保留上次结果。');return
        self.params=vals
        self.cache.write_text(json.dumps(vals))
        self.mode='D';self.compute(True)
        self.message.config(text='三个边界条件均满足。点 D 和 E，比较帧差与加速峰。哪组改变了位置起点？')
    def change(self):
        self.target='blue' if self.color.get()=='蓝' else 'green'
        self.when=float(self.timevar.get());self.compute(True)
        self.message.config(text='对照已保存。'+('请比较 D 和 E。' if self.params else '完成第 08 关后可加入 D 和 E。'))
    def save(self):
        self.b.record(self.runs,self.target,self.when,self.params)
        self.message.config(text='已记录到 07_trials.jsonl。试着解释：为什么取消命令不等于机械臂瞬间停下？')
    def compute(self,save):
        self.stop()
        self.runs=self.b.compare(self.target,self.when,self.params)
        if save:self.b.record(self.runs,self.target,self.when,self.params)
        self.choose(self.mode)
    def choose(self,k):
        if k not in self.runs:
            self.message.config(text='先在第 08 关填入三个系数，通过边界检查后再比较 D / E。');return
        self.stop()
        self.mode=k;self.r=self.runs[k]
        self.slider.config(to=len(self.r['q'])-1)
        for name,boxes in self.labels.items():
            vals=['—']*4
            if name in self.runs:
                m=self.runs[name]['metrics']
                vals=['—' if name=='A' else f"{m['stale_s']:.2f}", f"{m['ref_jump']:.4f}", f"{m['accel100']:.2f}", f"{m['xy_mm']:.2f}"]
            for j,box in enumerate(boxes):
                box.config(bg='#234d4c' if name==k else '#213646',fg=MINT if name==k else (INK if name in self.runs else DIM))
                if j:box.config(text=vals[j-1])
        m=self.r['metrics']
        self.result.config(text=f'{k}  ·  '+('仅红' if k=='A' else ('红 → 蓝' if self.target=='blue' else '红 → 绿'))+f"   |   {self.when:.2f} s    J1 全程峰速 {m['peak_rad_s']:.3f} rad/s    路径 {m['length_mm']:.1f} mm")
        self.shift(0)
    def stop(self):
        if self.job is not None:self.root.after_cancel(self.job)
        self.job=None
    def shift(self,n):self.go(self.r['switch']+n)
    def go(self,i):
        self.stop();self.draw(i)
    def scrub(self,val):
        if not getattr(self,'setting',False):self.go(round(float(val)))
    def draw(self,i):
        self.frame=i;self.setting=True;self.slider.set(i);self.setting=False
        r=self.r;d=self.d
        d.qpos[:]=r['q'][i]
        mj.mj_forward(self.b.m,d)
        self.renderer.update_scene(d,camera=self.cam)
        scene=self.renderer.scene
        for j in range(0,i+1,5):
            if scene.ngeom>=scene.maxgeom:break
            color=[1,.56,.20,1] if r['replace'] is None or j<r['replace'] else [.2,.96,.88,1]
            mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.002),r['xyz'][j],np.eye(3).ravel(),np.array(color,dtype=np.float32))
            scene.ngeom+=1
        img=ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.img.config(image=img);self.img.img=img
        new='蓝' if self.target=='blue' else '绿'
        instruction=new if self.mode!='A' and i>=r['switch'] else '红'
        active=new if r['replace'] is not None and i>=r['replace'] else '红'
        self.status.config(text=f'{self.mode}    指令 {instruction}  /  执行 {active}     第 {i+1} 步末   t = {(i+1)*self.dt:.3f} s')
        c=self.plot;c.delete('all')
        s=r['switch'];lo=s-32;hi=s+48
        def x(idx):return 12+455*(idx-lo)/80
        def txt(x0,y,t,col):c.create_text(x0,y,text=t,fill=col,font=('PingFang SC',-14),anchor='w')
        for index,(arr,col,title) in enumerate([(r['cmd'],GOLD,'参考角'),(r['q'],MINT,'实际角')]):
            txt(10+index*175,15,f'{title}  {arr[i,0]:+.5f} rad',col)
        txt(375,15,'局部放大',DIM)
        values=np.stack([r[key][lo:hi+1,0] for key in ('cmd','q')])
        bottom=values.min();span=max(.005,np.ptp(values))
        def y(v):return 123-(v-bottom)*90/span
        for arr,col in zip(values,(GOLD,MINT)):
            c.create_line(*[w for j,v in enumerate(arr) for w in (x(j+lo),y(v))],fill=col,width=2)
        c.create_line(x(s),30,x(s),127,dash=(3,3),fill=INK)
        if lo<=i<=hi:
            for key,col in [('cmd',GOLD),('q',MINT)]:
                a,b=x(i),y(r[key][i,0]);c.create_oval(a-4,b-4,a+4,b+4,fill=col)
        for j in [lo,s,hi]:txt(x(j)-6 if j==lo else x(j)-30,136,f'{(j-s)*5:+d}ms',DIM)
    def play(self):
        if self.job is not None:self.stop();return
        self.draw(0);self.advance()
    def advance(self):
        self.job=None
        end=len(self.r['q'])-1
        self.draw(min(end,self.frame+5))
        if self.frame<end:self.job=self.root.after(20,self.advance)
    def close(self):
        self.stop();self.renderer.close();self.root.destroy()

if __name__=='__main__':
    root=tk.Tk()
    ui=SwitchUI(root)
    root.mainloop()
