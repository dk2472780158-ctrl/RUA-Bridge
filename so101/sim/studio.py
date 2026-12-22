"""SO-101 离线实验台。只读模型文件，不访问串口与网络。"""
import sys
import tkinter as tk
from PIL import ImageTk
import numpy as np
from experiment import Lab, Q0, GRIP, OFFSETS, N, advantages, HERE
from view import View

BG, PANEL, TEXT, MUTED = '#0d1721','#17293a','#f0f6ff','#b6cadb'
MINT, GOLD, SKY, RED = '#65e4bd','#ffc56c','#67caff','#ff847b'
FONT = 'PingFang SC'


def label(box, text, size=16, color=TEXT, bold=False):
    x = tk.Label(box, text=text, font=(FONT,-size,'bold' if bold else 'normal'),
                 bg=box['bg'],fg=color,anchor='w',justify='left',wraplength=525)
    x.pack(anchor='w',fill='x',pady=4)
    return x


def btn(box, name, fn, active=False):
    b = tk.Button(box,text=name,command=fn,relief='flat',bd=0,padx=13,pady=7,
                  cursor='hand2',bg=MINT if active else '#28445c',
                  fg=BG if active else TEXT,font=(FONT,-16,'bold'))
    b.pack(side='left',padx=(0,8))
    return b


def row(box):
    f = tk.Frame(box,bg=box['bg'])
    f.pack(fill='x',pady=7)
    return f


class Studio:
    def __init__(self, root):
        self.root = root
        self.lab = Lab()
        self.view = View()
        root.title('SO-101   /   PEAR 论文实验    ·    MuJoCo 离线仿真')
        root.configure(bg=BG)
        root.geometry('1170x712')
        root.minsize(1150,680)
        main = tk.Frame(root,bg=BG)
        main.pack(fill='both', expand=True,padx=18,pady=12)
        top = row(main)
        self.tabs = [btn(top,s,lambda i=i:self.select(i)) for i,s in
                     enumerate(['01   泰勒展开与雅可比','02   逆解与物理执行','03   PEAR 组内优势'])]
        tk.Label(top,text='SO-101    /    纯仿真    ·    无硬件连接',font=(FONT,-16,'bold'),
                 fg=MINT,bg=BG).pack(side='right')
        left = tk.Frame(main,bg=BG,width=560)
        left.pack(side='left',fill='y',pady=(8,0))
        left.pack_propagate(False)
        self.picture = tk.Label(left,bg=PANEL,bd=0)
        self.picture.pack()
        self.legend = label(left,'',15,MUTED)
        self.graph = tk.Canvas(left,width=560,height=142,bg=PANEL,highlightthickness=0)
        self.graph.pack(pady=(7,0))
        self.right = tk.Frame(main,bg=PANEL,padx=16,pady=12)
        self.right.pack(side='left',fill='both',expand=True,padx=(18,0),pady=(8,0))
        self.job = None
        self.cm, self.angle, self.limit = 3, 10, 8
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda _:self.close())
        self.select(1)

    def close(self):
        self.stop()
        self.view.close()
        self.root.destroy()

    def stop(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None

    def select(self, tab):
        self.stop()
        for i,b in enumerate(self.tabs):
            b.config(bg=MINT if i==tab else '#28445c',fg=BG if i==tab else TEXT)
        for w in self.right.winfo_children():
            w.destroy()
        [self.linear,self.physical,self.group][tab]()

    def show(self,q,goal,path):
        self.photo = ImageTk.PhotoImage(self.view.image(q,goal,path))
        self.picture.configure(image=self.photo)

    def text(self,x,y,s,color=MUTED):
        self.graph.create_text(x,y,anchor='nw',fill=color,text=s,font=(FONT,-14,'bold'))

    def chart(self, lines, name, end):
        c = self.graph
        c.delete('all')
        self.text(15,6,name)
        peak = max(.1,max(max(a) for a,_ in lines))
        for i in [0,1,2]:
            y = 35+i*39
            c.create_line(56,y,545,y,fill='#314659')
            self.text(8,y-10,f'{peak*(1-i/2):.1f}')
        for a,col in lines:
            c.create_line(*[(56+489*j/(len(a)-1),113-78*v/peak) for j,v in enumerate(a)],
                          fill=col,width=3)
        self.text(55,117,'0')
        self.text(478,117,end)

    def linear(self):
        r = self.right
        label(r,'关节转一小步，夹爪会去哪里？',22,TEXT,True)
        label(r,'只转肘关节。把实际曲线在起点处的切线，拿来预测末端的位移。红点是预测，绿点是模型算出的真实位置。',16,MUTED)
        label(r,'p(q + Δq) ≈ p(q) + J(q) @ Δq',21,MINT,True)
        label(r,'J 的行对应 X、Y、Z。列依次为底座、肩、肘、腕俯仰、腕旋转。下面的单位是毫米 / 弧度。',15,MUTED)
        self.matrix = tk.Label(r,text='\n'.join(axis+'   '+' '.join(f'{v:7.1f}' for v in values)
                      for axis,values in zip('XYZ',1000*self.lab.J)),font=('Consolas',-17),bg=BG,fg=SKY,pady=9)
        self.matrix.pack(fill='x',pady=8)
        bar = row(r)
        for a in [1,2,5,10,20]:
            btn(bar,f'肘 +{a}°',lambda a=a:self.turn(a))
        self.values = label(r,'',17,MINT,True)
        label(r,'动手验证  /  先点 5°，再点 10°。角度翻倍后，切线预测的误差翻了几倍？用二阶余项解释。',16,GOLD)
        self.turn(self.angle)

    def turn(self,a):
        self.angle = a
        estimate, actual, err = self.lab.taylor(a)
        q = np.r_[Q0, GRIP]
        q[2] += np.deg2rad(a)
        points = [self.lab.taylor(x) for x in np.linspace(0,a,32)]
        self.show(q,estimate,[v[1] for v in points])
        self.legend.config(text='红点   一阶预测       绿点   正运动学       蓝线   实际位置曲线')
        self.chart([([v[2] for v in points],GOLD)],'预测误差    /    mm',f'{a}°')
        delta = (estimate-self.lab.p0)*1000
        dz = (actual-self.lab.p0)[2]*1000
        self.values.config(text=f'肘转 {a}°  =  {np.deg2rad(a):.5f} rad\n预测 ΔZ    {delta[2]:+.3f} mm      实际 ΔZ    {dz:+.3f} mm\n三维位置误差    {err:.4f} mm')

    def physical(self):
        r = self.right
        label(r,'让工具点沿世界 Y 轴移动',22,TEXT,True)
        label(r,'这里由你指定动作，代替论文里的模型输出。先做位置逆解，再用同样的关节目标跑两次动力学。夹爪开度固定。',16,MUTED)
        bar = row(r)
        for x in [-6,-3,3,6]:
            btn(bar,f'{x:+d} cm',lambda x=x:self.move(x))
        self.trace = label(r,'',17,SKY,True)
        label(r,'蓝线有重力，黄线无重力。两次都用原模型的执行器，每 20 ms 更新一次目标，内部计算 4 个物理步。',15,MUTED)
        self.result = label(r,'',18,MINT,True)
        bar = row(r)
        btn(bar,'回放有重力',lambda:self.play(0),True)
        btn(bar,'回放无重力',lambda:self.play(1))
        self.stamp = label(r,'',15,MUTED)
        label(r,'实验  /  切换到 +6 cm。对比第一次逆解后的残差和最终执行误差。多迭代几次逆解，能消除重力造成的偏差吗？',16,GOLD)
        self.move(self.cm)

    def move(self, cm):
        self.cm = cm
        self.runs = [self.lab.run(cm), self.lab.run(cm,gravity=False)]
        a,b = self.runs
        self.trace.config(text=f'目标 ΔY  {cm:+d} cm     /     每轮逆解残差（mm）\n'+'  →  '.join(f'{v:.4f}' for v in a['ik']))
        self.result.config(text=f"运动学残差      {a['ik'][-1]:.5f} mm\n1.2 秒后      有重力 {a['errors'][-1]:.2f}    无重力 {b['errors'][-1]:.2f} mm")
        self.chart([(a['errors'],SKY),(b['errors'],GOLD)],'距离目标的误差    /    mm','1.2 s')
        self.legend.config(text='红点   目标       绿点   工具点       蓝线   经物理仿真得到的轨迹')
        self.play(0)

    def play(self,k):
        self.stop()
        a = self.runs[k]
        def frame(i):
            self.job = None
            self.show(a['q'][i],a['goal'],a['path'][:i+1])
            self.stamp.config(text=('有重力','无重力')[k]+f"     仿真时刻 {i*.02:.2f} 秒     当前误差 {a['errors'][i]:.3f} mm")
            if i < N:
                self.job = self.root.after(36,frame,i+2)
        frame(0)

    def group(self):
        r = self.right
        label(r,'PEAR   /   同一任务，八条轨迹',22,TEXT,True)
        label(r,f'目标 ΔY 为 {self.cm:+d} cm。每次从同一姿态出发，给动作加不同的偏移。此处用手工候选模拟采样，只计算论文公式（1）。',15,MUTED)
        label(r,'A[i] = (R[i] − 组均值) / (标准差 + ε)',20,MINT,True)
        label(r,'终点距离不超过阈值时 R = 1，否则 R = 0。调整阈值，轨迹不变。',15,MUTED)
        bar = row(r)
        for x in [1,6,8,12,25]:
            btn(bar,f'{x} mm',lambda x=x:self.score(x))
        self.table = tk.Label(r,justify='left',font=('Consolas',-15),padx=8,pady=3,bg=BG,fg=SKY)
        self.table.pack(fill='x')
        self.scoreboard = label(r,'',16,MINT,True)
        label(r,'推导  /  设为 6 mm。为什么成功轨迹的优势绝对值更大？',15,GOLD)
        self.legend.config(text='红点   共同目标       蓝点   八次模拟的落点       绿点   零偏移结果')
        runs = [self.lab.run(self.cm,off) for off in OFFSETS]
        self.errs = [run['errors'][-1] for run in runs]
        self.show(runs[3]['q'][-1],runs[3]['goal'],[v['path'][-1] for v in runs])
        self.score(self.limit)

    def score(self,x):
        self.limit = x
        r,A = advantages(self.errs,x)
        lines=['   i     bias(cm)    error(mm)     R        A']
        self.graph.delete('all')
        self.text(15,5,'各轨迹的组内优势    /    A')
        self.graph.create_line(15,73,542,73,fill='#738ea8')
        for i,(off,e,v,a) in enumerate(zip(OFFSETS,self.errs,r,A)):
            lines.append(f'{i+1:4d}     {off:+7.2f}     {e:8.3f}     {v:.0f}    {a:+6.3f}')
            u = 28 + 65*i
            self.graph.create_rectangle(u,73,u+38,73-16*a,fill=MINT if a>0 else RED,outline='')
            self.text(u+13,118,str(i+1))
        self.table.config(text='\n'.join(lines))
        note = '优势全为零，组内没有可比较的差异。' if np.ptp(r)==0 else '同组有成有败，可以比较。'
        self.scoreboard.config(text=f'阈值 {x} mm    成功 {int(r.sum())}/8    均值 {r.mean():.3f}    标准差 {r.std():.3f}\n'+note)


if __name__ == '__main__':
    root = tk.Tk()
    test = '--test' in sys.argv
    if test:
        root.attributes('-alpha',0)
    app = Studio(root)
    if test:
        root.geometry('1150x680')
        for i in [0,1,2]:
            app.select(i)
            if i==0: app.turn(20)
            if i==1: app.move(-6)
            if i==2: app.score(6)
            root.update()
            print(i, app.right.winfo_reqheight(),app.right.winfo_height())
            assert app.right.winfo_reqheight() <= app.right.winfo_height()
            assert app.graph.winfo_height()>=140
        app.close()
    else:
        root.mainloop()
