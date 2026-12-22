"""Desktop operator benchmark. No network, device bridge or API calls."""
import json, time, secrets
import tkinter as tk
from PIL import Image,ImageTk
import numpy as np
from front import Front,front_camera,mj
from retake import TOPS
from pick import run

PROMPT="""只操作 RUA-Bridge Skydive 仿真窗口。点击「开始抓红块」，等屏幕出现新指令后，读出新目标并立即点击对应的改抓按钮一次。等到结果出现，报告新目标、实际选择、改令时刻和是否稳定入盒。不要打开其他窗口，不要操作任何硬件，不要自动重试。"""
CN={'red':'红','blue':'蓝','green':'绿'}
BG='#101923'
MINT='#74edcc'
GOLD='#fcd17e'

class Lab:
    def __init__(self,root,log=None):
        self.root=root
        self.b=Front(tops=TOPS)
        self.log=log or self.b.folder/'skydive_ui.jsonl'
        self.rend=mj.Renderer(self.b.m,400,600)
        self.d=self.b.reset()
        self.camera=front_camera()
        self.state='ready'
        self.job=None
        self.index=0
        self.original,self.base=run(self.b,'red')
        self.frames=self.base
        root.title('RUA-Bridge Skydive 仿真')
        root.configure(bg=BG)
        def label(s,size=16,color='white'):
            w=tk.Label(root,text=s,bg=BG,fg=color,font=('PingFang SC',-size,'bold'))
            w.pack(padx=20,pady=4)
            return w
        label('RUA-Bridge   /   Skydive     ·     MuJoCo 纯仿真',19,MINT)
        self.cue=label('等待开始   ·   初始目标为红块',22,GOLD)
        self.img=label('')
        self.info=label('读屏改令   ·   接近阶段 0.1 倍速，改令后正常速度')
        bar=tk.Frame(root,bg=BG)
        bar.pack(pady=4)
        self.buttons=[]
        for title,action in [('开始抓红块',self.begin),('改抓蓝块',lambda:self.choose('blue')),('改抓绿块',lambda:self.choose('green')),('重置',self.reset)]:
            btn=tk.Button(bar,text=title,command=action,font=('PingFang SC',-17))
            btn.pack(side='left',padx=6)
            self.buttons.append(btn)
        self.hint=label('外部读屏操作  ·  点击来源未认证  ·  无真机连接',13)
        tk.Button(root,text='复制 Skydive 任务',command=self.copy).pack(pady=6)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.controls()
        self.draw()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(PROMPT)
        self.hint.config(text='任务已复制，可粘贴到 Mac 版 ChatGPT 的 Skydive')

    def controls(self):
        for btn,active in zip(self.buttons,[self.state=='ready',self.state=='cue',self.state=='cue',self.state!='ready']):
            btn.config(state='normal' if active else 'disabled')

    def draw(self):
        t,name,q,*_=self.frames[self.index]
        self.d.qpos[:]=q
        mj.mj_forward(self.b.m,self.d)
        self.rend.update_scene(self.d,camera=self.camera)
        self.photo=ImageTk.PhotoImage(Image.fromarray(self.rend.render()))
        self.img.config(image=self.photo)
        self.info.config(text=f'仿真 {t:.3f} s   ·   {name}')

    def begin(self):
        if self.state!='ready': return
        self.target=secrets.choice(['blue','green'])
        self.state='approach'
        self.selected='red'
        self.r=self.original
        self.cue.config(text='接近红块   ·   等待新指令')
        self.hint.config(text='目标出现后约有 10 秒作答，按首次点击计分')
        self.event=dict(start_ns=time.time_ns(),scene=self.b.digest,operator='unverified_desktop',expected=self.target,
                        mujoco=mj.__version__,robot_command=False,approach_speed=.1)
        self.origin=time.monotonic()
        self.controls()
        self.tick()

    def cancel(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None

    def tick(self):
        self.job=None
        now=time.monotonic()
        if self.state in ('approach','cue'):
            t=(now-self.origin)*.1
            if t>=1.4:
                self.state='playing'
                self.origin=now-1.4
                self.cue.config(text='超时   ·   继续原红块任务')
                self.controls()
                t=1.4
            elif t>=.4 and self.state=='approach':
                self.state='cue'
                self.shown=now
                self.event['cue_s']=round(t,4)
                self.cue.config(text='新指令   /   改抓'+CN[self.target]+'块')
                self.controls()
        else:
            t=now-self.origin
        self.index=min(len(self.frames)-1,max(0,int(t/self.b.dt)-1))
        self.draw()
        if self.index==len(self.frames)-1:
            self.finish('finished')
        else:
            self.job=self.root.after(30,self.tick)

    def choose(self,k):
        if self.state!='cue' or k not in ('blue','green'): return
        now=time.monotonic()
        if now-self.origin>=14: return
        self.cancel()
        n=self.index+1
        t=n*self.b.dt
        self.selected=k
        self.event.update(click_delay_s=round(now-self.shown,3),switch_s=t)
        try:
            self.r,frames=run(self.b,k,t)
            if not all(np.array_equal(self.base[i][2],frames[i][2]) for i in range(n)):
                raise ValueError('改令前轨迹不一致')
        except ValueError as e:
            self.event['error']=str(e)
            self.finish('blocked')
            return
        self.frames=frames
        self.state='playing'
        self.cue.config(text=f'要求 {CN[self.target]}块   /   已选 {CN[k]}块   /   {t:.3f} s')
        self.controls()
        self.origin=time.monotonic()-t
        self.tick()

    def finish(self,status):
        self.cancel()
        done=status=='finished'
        ok=done and self.selected==self.target and self.r['success']
        self.event.update(status=status,selected=self.selected,passed=ok,physics=self.r if done else None)
        with self.log.open('a') as f: f.write(json.dumps(self.event)+'\n')
        self.state='done'
        self.controls()
        self.cue.config(text=f"{'通过' if ok else '未通过'}   /   要求 {CN[self.target]}块   /   实选 {CN[self.selected]}块")
        stamp=self.event.get('switch_s','未改令')
        self.info.config(text=f"改令 {stamp}   ·   实选块稳定入盒 {self.r['stable_s']:.3f} s" if done else status)
        self.hint.config(text='已保存本轮记录   ·   点击来源未认证')

    def reset(self):
        if self.state not in ('ready','done'): self.finish('aborted')
        self.state='ready'
        self.frames=self.base
        self.index=0
        self.controls()
        self.cue.config(text='等待开始   ·   初始目标为红块')
        self.draw()

    def close(self):
        if self.state not in ('ready','done'): self.finish('aborted')
        self.rend.close()
        self.root.destroy()

if __name__=='__main__':
    root=tk.Tk()
    Lab(root)
    root.mainloop()
