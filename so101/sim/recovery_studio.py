"""Paired physics replay. No camera, network or motor I/O."""
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
import time
from recovery import Interrupt,Front,TOPS,mj,front_camera,run,np
from workshop import BG,CARD,MINT,GOLD,DIM,text,frame,button

class Compare:
    heading='抬升后改令'
    options=[('红块',['抓住','抓空']),('改抓',['蓝块','绿块']),('左侧策略',['直接切换','总是放回','只看夹爪','只看图像']),('观测',['正常','夹爪偏低','图像冻结'])]
    note='判分要求新目标稳定入盒，红块未从高处掉落，最终回到起点 15 mm 内并静止。图像冻结只影响策略输入，回放仍显示仿真真值。'
    def __init__(self,root,*,scene=None):
        self.root=root
        self.b=Front(tops=TOPS) if scene is None else scene
        self.d=self.b.reset()
        self.renderer=mj.Renderer(self.b.m,400,600)
        self.cam=front_camera()
        self.job=None
        root.title('RUA-Bridge   /   '+self.heading+'   ·   纯仿真')
        root.config(bg=BG)
        main=frame(root,BG,padx=16,pady=12)
        main.pack()
        text(main,'SO-101    /    '+self.heading+'                                MuJoCo   ·   纯仿真',20,MINT,True).pack(fill='x')
        self.opts=[]
        bar=frame(main,BG)
        bar.pack(fill='x',pady=10)
        for title,values in self.options:
            text(bar,title,14,DIM).pack(side='left',padx=4)
            box=ttk.Combobox(bar,values=values,state='readonly',width=9)
            box.current(0)
            box.pack(side='left',padx=(0,8))
            self.opts.append(box)
            box.bind('<<ComboboxSelected>>',self.load)
        self.panels=[]
        area=frame(main,BG)
        area.pack()
        for _ in range(2):
            pane=frame(area,CARD,padx=7,pady=6)
            pane.pack(side='left',padx=3)
            items=[text(pane,'',17,MINT,True),text(pane),text(pane,'',15,GOLD,True),text(pane,'',14,DIM)]
            for w in items: w.pack(fill='x',pady=3)
            self.panels.append(items)
        self.progress=tk.DoubleVar()
        self.scale=ttk.Scale(main,variable=self.progress,command=self.seek)
        self.scale.pack(fill='x',pady=8)
        controls=frame(main,BG)
        controls.pack(fill='x')
        for title,fn in [('播放 / 暂停',self.play),('从头看',lambda:self.seek(0)),('改令时刻',lambda:self.seek(self.at)),('看结局',lambda:self.seek(self.last))]:
            button(controls,title,fn).pack(side='left',padx=(0,6))
        self.status=text(controls,'',15,MINT,True)
        self.status.pack(side='right')
        text(main,self.note,13,DIM).pack(fill='x',pady=7)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.load()

    def load(self,event=None):
        self.stop()
        case,goal,mode,fault=[x.current() for x in self.opts]
        self.runs=[]
        for i,k in enumerate((['skip','return','jaw','rgb'][mode],'fusion')):
            h=Interrupt(self.b,self.renderer,k,['none','jaw_bias','frozen_rgb'][fault])
            r,frames=run(self.b,['blue','green'][goal],offset_mm=(0,[0,35][case]),interrupt=h)
            self.runs.append((r,frames))
            title,_,_,summary=self.panels[i]
            title.config(text=('视觉 + 夹爪反馈' if i else self.opts[2].get())+'    /    '+('通过' if r['success'] else '失败'),fg=MINT if r['success'] else GOLD)
            summary.config(text=f"新目标{'入盒' if r['new_target_ok'] else '失败'}   ·   红块偏移 {r['red_drift_mm']:.1f} mm   ·   {'高处掉落' if r['high_release'] else '无高处掉落'}   ·   {r['duration_s']:.2f} s")
        self.at=round(h.switch/self.b.dt)-1
        assert all(np.array_equal(a[2],b[2]) for a,b in zip(self.runs[0][1][:self.at+1],self.runs[1][1][:self.at+1]))
        self.last=max(len(f) for _,f in self.runs)-1
        self.scale.config(to=self.last)
        self.seek(self.at)

    def draw(self,i):
        self.i=min(self.last,max(i,0))
        self.progress.set(self.i)
        self.status.config(text=f"{(self.i+1)*self.b.dt:.3f} s     "+('接近红块' if self.i<self.at else '改抓'+self.opts[1].get()))
        for (_,image,caption,_),(r,f) in zip(self.panels,self.runs):
            t,name,q,*_=f[min(self.i,len(f)-1)]
            self.d.qpos[:]=q
            mj.mj_forward(self.b.m,self.d)
            self.renderer.update_scene(self.d,camera=self.cam)
            image.photo=ImageTk.PhotoImage(Image.fromarray(self.renderer.render()).resize((480,320)))
            image.config(image=image.photo)
            if 'reobserved' in r:
                action={'place_back':'放回','redirect':'改抓','regrasp':'重新夹取'}[r['decision']]
                feedback='复查' if r['reobserved'] else '沿用'
                caption.config(text=('已结束' if self.i>=len(f)-1 else name)+('   ·   等待改令' if self.i<self.at else
                    f"   ·   {feedback} → {action}   ·   {r['jaw_rad']:.3f} rad / Δx {r['x_shift_px']} px"))
                continue
            decision='先放回' if r['decision']=='place_back' else '立即改抓'
            caption.config(text=('已结束' if self.i>=len(f)-1 else name)+('   ·   等待改令' if self.i<self.at else
                f"   ·   {decision}   ·   改令时 {r['jaw_rad']:.3f} rad / {r['red_rise_px']} px"))

    def stop(self):
        if self.job is not None: self.root.after_cancel(self.job)
        self.job=None
    def seek(self,v):
        self.stop()
        self.draw(round(float(v)))
    def play(self):
        if self.job is not None:
            self.stop()
            return
        if self.i==self.last: self.seek(self.at)
        self.origin=time.monotonic()-self.i*self.b.dt
        self.tick()
    def tick(self):
        self.job=None
        self.draw(round((time.monotonic()-self.origin)/self.b.dt))
        if self.i<self.last: self.job=self.root.after(24,self.tick)
    def close(self):
        self.stop()
        self.renderer.close()
        self.root.destroy()

if __name__=='__main__':
    app=tk.Tk()
    Compare(app)
    app.mainloop()
