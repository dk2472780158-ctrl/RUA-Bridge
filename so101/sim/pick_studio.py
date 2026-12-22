"""Replay complete physics runs. No device connections."""
import time
from front import Front,front_camera
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
from workshop import BG,MINT,GOLD,DIM,frame,text,button
from pick import Bench,mj,run

def camera():
    cam=mj.MjvCamera()
    cam.lookat[:]=[.181,.045,.105]
    cam.azimuth,cam.elevation,cam.distance=151,-42,.79
    return cam

class Studio:
    def __init__(self,root,front=False):
        self.root=root
        self.b=Front() if front else Bench()
        self.d=self.b.reset()
        self.renderer=mj.Renderer(self.b.m,400,600)
        self.cam=front_camera() if front else camera()
        root.title('RUA-Bridge   /   SO-101   ·   抓取与改令')
        root.configure(bg=BG)
        text(root,'SO-101    /    抓取与改令                                         MuJoCo   ·   纯仿真',20,MINT,True).pack(anchor='w',padx=18,pady=14)
        left=frame(root,BG)
        left.pack(side='left',padx=16,pady=(0,16))
        layout=frame(left,BG)
        layout.pack(fill='x',pady=(0,6))
        for label,angle in [('原布局',None),('正前方 · 垂直',0),('正前方 · 前倾 14°',.25)]:
            button(layout,label,lambda a=angle:self.change(a)).pack(side='left',padx=(0,5))
        button(layout,'2 / 3 cm',self.swap_gap).pack(side='left')
        button(layout,'查看历史照片',self.photo_view).pack(side='right')
        self.caption=text(left,'',14,GOLD,True)
        self.caption.pack(fill='x',pady=(0,6))
        self.img=text(left)
        self.img.pack()
        self.status=text(left,'',16,MINT,True)
        self.status.pack(fill='x',pady=7)
        self.progress=tk.DoubleVar()
        self.slider=ttk.Scale(left,variable=self.progress,command=self.seek)
        self.slider.pack(fill='x')
        bar=frame(left,BG)
        bar.pack(fill='x',pady=6)
        for title,fn in [('播放 / 暂停',self.toggle),('夹紧',lambda:self.jump('夹紧')),('抬升',lambda:self.jump('抬升')),('松开',lambda:self.jump('松开')),('看结果',lambda:self.seek(len(self.frames)-1))]:
            button(bar,title,fn).pack(side='left',padx=(0,6))
        right=frame(root,padx=16,pady=14)
        right.pack(side='left',fill='both',expand=True,padx=(0,16),pady=(0,16))
        text(right,'选择任务',18,MINT,True).pack(fill='x')
        self.job=None
        for title,args in [('红 → 蓝   /   0.60 秒改令',('blue',.6)),('红 → 绿   /   0.60 秒改令',('green',.6)),('对照   /   忽略改抓蓝块的指令',('blue',.6,'A')),('误差   /   绿块沿 X 偏移 −3 mm',('green',.6,'E',None,(-3,0)))]:
            button(right,title,lambda t=title,a=args:self.load(t,a)).pack(fill='x',pady=3)
        row=frame(right)
        row.pack(fill='x',pady=5)
        for label,color in zip('红蓝绿',['red','blue','green']):
            button(row,'抓'+label+'块',lambda t=label,k=color:self.load('直接抓'+t+'块',(k,))).pack(side='left',padx=(0,5))
        self.report=text(right,'',15,GOLD,True,height=7)
        self.report.pack(fill='x')
        text(right,'判定要求双指接触且方块中心高于\n55 mm 持续 0.20 秒，随后目标单独\n稳定入盒至少 0.30 秒。\n使用预设坐标，未连接真机。',14,DIM).pack(fill='x')
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.load('红 → 蓝   /   0.60 秒改令',('blue',.6))

    def photo_view(self):
        self.stop()
        window=tk.Toplevel(self.root)
        window.title('历史固定相机画面  /  未标定')
        path=self.b.folder.parent/'field/mac-sessions/6ccde14b-7d78-4dc4-a73b-6d4157a074b6/fixed.jpg'
        if not path.exists():
            text(window,'本机未找到历史照片').pack()
            return
        with Image.open(path) as im:
            im.thumbnail((960,540))
            window.pic=ImageTk.PhotoImage(im)
        tk.Label(window,image=window.pic).pack()

    def swap_gap(self):
        if isinstance(self.b,Front):
            self.change(self.b.tilt,self.b.gap_mm!=30)
        else:
            self.change(.25,True)

    def change(self,angle,use_gap=None):
        if use_gap is None:
            use_gap=not isinstance(self.b,Front) or self.b.gap_mm==30
        self.stop()
        new=Bench() if angle is None else Front(angle,use_gap=use_gap)
        self.renderer.close()
        self.b=new
        self.d=new.reset()
        self.renderer=mj.Renderer(new.m,400,600)
        self.cam=camera() if angle is None else front_camera()
        self.load(*self.current)

    def load(self,title,args):
        self.current=(title,args)
        caption='原布局  /  侧前方放盒'
        if isinstance(self.b,Front):
            caption='正前方放盒  /  '+('前倾 14.3°' if self.b.tilt else '垂直')+f'  ·  红块中心 17 cm，净空 {self.b.gap_mm/10:g} cm，盒近边推算 {self.b.gap_mm/10+19:g} cm'
        self.caption.config(text=caption)
        self.stop()
        r,self.frames=run(self.b,*args)
        self.slider.configure(to=len(self.frames)-1)
        self.report.config(text=f"{title}\n本次仿真   {'通过' if r['success'] else '失败'}\n目标双指抬升   {r['dual_lift_s']:.3f} s\n目标稳定入盒   {r['stable_s']:.3f} s\n指尖碰桌   {'有' if r['finger_desk'] else '无'}")
        if 'finger_wall_phases' in r:
            self.report.config(text=self.report.cget('text')+'\n指尖碰盒壁   '+('有' if r['finger_wall_phases'] else '无'))
        self.seek(0)
        self.toggle()

    def stop(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None

    def toggle(self):
        if self.job is not None:
            self.stop()
            return
        if self.index==len(self.frames)-1: self.seek(0)
        self.origin=time.monotonic()-self.index*self.b.dt
        self.tick()

    def tick(self):
        self.job=None
        self.draw(min(len(self.frames)-1,round((time.monotonic()-self.origin)/self.b.dt)))
        if self.index<len(self.frames)-1:
            self.job=self.root.after(24,self.tick)

    def jump(self,stage):
        self.seek(next(i for i,f in enumerate(self.frames) if f[1]==stage))

    def seek(self,value):
        self.stop()
        self.draw(round(float(value)))

    def draw(self,i):
        self.index=i
        t,name,q,n,z,hold=self.frames[i]
        self.progress.set(i)
        self.d.qpos[:]=q
        mj.mj_forward(self.b.m,self.d)
        self.renderer.update_scene(self.d,camera=self.cam)
        self.photo=ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.img.config(image=self.photo)
        self.status.config(text=f'{t:.2f} s    {name}    ·    目标中心 {z*1000:.1f} mm    ·    接触 {n} 指    ·    入盒稳定 {hold:.2f} s')

    def close(self):
        self.stop()
        self.renderer.close()
        self.root.destroy()

if __name__=='__main__':
    root=tk.Tk()
    import sys
    Studio(root,front="--front" in sys.argv)
    root.mainloop()
