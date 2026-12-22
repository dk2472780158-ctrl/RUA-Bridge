"""Native guided lab. No sockets, hardware or general-purpose code execution."""
import sys
import tkinter as tk
from pathlib import Path
import tempfile
from PIL import Image,ImageTk
from guided_lab import HERE,NAMES,LESSONS,build,check,trial,parse_loop,switch_params,mj,np,json

BG='#101923';CARD='#192a39';INK='#eff6fa';DIM='#b3c6d6';MINT='#63dfc0';GOLD='#ffd085';BLUE='#83bfff'
def frame(parent,bg=CARD,**kw):
    return tk.Frame(parent,bg=bg,**kw)
def text(parent,s='',size=15,color=INK,bold=False,**kw):
    return tk.Label(parent,bg=parent['bg'],fg=color,font=('PingFang SC',-size,'bold' if bold else 'normal'),text=s,anchor='w',justify='left',bd=0,**kw)
def button(parent,s,fn,active=False):
    b=text(parent,s,15,MINT if active else INK,True,padx=11,pady=7,cursor='hand2')
    b.config(bg='#234b4a' if active else '#2b4154')
    b.bind('<Button-1>',lambda e:fn())
    return b
def save_file(path,contents):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(contents,encoding='utf-8')
    tmp.replace(path)

class Workshop:
    def __init__(self,root,folder):
        self.root=root
        self.folder=folder
        folder.mkdir(exist_ok=True,parents=True)
        self.statefile=folder/'progress.json'
        self.log=folder/'trials.jsonl'
        self.parts=[(folder/n).read_text() if (folder/n).exists() else l[3] for n,l in zip(NAMES,LESSONS)]
        state=json.loads(self.statefile.read_text()) if self.statefile.exists() else {}
        self.done=state.get('passed',[])
        self.runs=state.get('runs',{})
        self.i=None
        self.job=self.render=None
        root.title('SO-101   ·   我的 MuJoCo 工作台   /   M2-02')
        root.geometry('1160x700')
        root.minsize(1090,665)
        root.configure(bg=BG)
        main=frame(root,BG)
        main.pack(fill='both',expand=True,padx=16,pady=12)
        nav=frame(main,BG)
        nav.pack(fill='x',pady=(0,12))
        text(nav,'SO-101    /    搭建课',18,MINT,True).pack(side='left',padx=(0,18))
        self.tabs=[]
        for i,l in enumerate(LESSONS):
            tab=button(nav,l[0],lambda k=i:self.select(k))
            tab.pack(side='left',padx=(0,5))
            self.tabs.append(tab)
        text(nav,'纯仿真  ·  离线',13,DIM).pack(side='right')
        left=frame(main,BG,width=515)
        left.pack(side='left',fill='y')
        left.pack_propagate(False)
        self.photo=text(left)
        self.photo.pack(fill='x')
        self.photo.bind('<Button-1>',self.down)
        self.photo.bind('<B1-Motion>',self.drag)
        self.photo.bind('<MouseWheel>',self.zoom)
        self.photo.bind('<Double-Button-1>',lambda _:self.reset_view())
        self.stats=text(left,'',16,MINT,True)
        self.stats.pack(fill='x',pady=6)
        self.plot=tk.Canvas(left,bg=CARD,height=108,highlightthickness=0)
        self.plot.pack(fill='x')
        self.note=text(left,'',14,DIM,wraplength=506)
        self.note.pack(fill='x',pady=(7,0))
        self.panel=frame(main,padx=16,pady=12)
        self.panel.pack(side='left',fill='both',expand=True,padx=(16,0))
        self.title=text(self.panel,'',21,INK,True)
        self.title.pack(fill='x')
        self.desc=text(self.panel,'',15,DIM,wraplength=495)
        self.desc.pack(fill='x',pady=7)
        self.path=text(self.panel,'',14,MINT)
        self.path.pack(fill='x',pady=(0,5))
        bottom=frame(self.panel)
        bottom.pack(side='bottom',fill='x')
        bar=frame(bottom)
        bar.pack(fill='x',pady=8)
        self.runbtn=button(bar,'运行并检查   ⌘↵',self.run,True)
        self.runbtn.pack(side='left')
        button(bar,'提示',self.help).pack(side='left',padx=6)
        button(bar,'恢复模板',self.restore).pack(side='left')
        self.nextbtn=button(bar,'下一关  →',self.next,True)
        self.nextbtn.pack(side='right')
        self.status=text(bottom,'',15,GOLD,wraplength=495,height=4)
        self.status.pack(fill='x')
        self.guide=text(bottom,'',14,DIM,wraplength=495,height=3)
        self.guide.pack(fill='x')
        self.code=tk.Text(self.panel,font=('Menlo',-15),bg='#0b1520',fg='#dbedfa',insertbackground=MINT,
            selectbackground='#315777',selectforeground='white',wrap='none',padx=10,pady=9,bd=0,highlightthickness=0,
            undo=True,width=38,height=6,spacing3=3)
        self.code.pack(fill='both',expand=True)
        self.code.bind('<<Modified>>',self.modify)
        root.bind('<Command-Return>',lambda _:self.run())
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.cam=mj.MjvCamera()
        self.reset_view()
        self.select(min(state.get('page',0),len(self.done),5))
    def down(self,e): self.xy=e.x,e.y
    def drag(self,e):
        dx,dy=e.x-self.xy[0],e.y-self.xy[1]
        self.cam.azimuth-=dx*.45
        self.cam.elevation=np.clip(self.cam.elevation-dy*.4,-88,0)
        self.down(e); self.draw()
    def zoom(self,e):
        self.cam.distance=np.clip(self.cam.distance-e.delta*.025,.35,1.6)
        self.draw()
    def reset_view(self):
        self.cam.lookat[:]=[.19,.033,.09]
        self.cam.azimuth,self.cam.elevation,self.cam.distance=155,-50,.78
        if self.render:self.draw()
    def stop(self):
        if self.job is not None: self.root.after_cancel(self.job)
        self.job=None
    def close(self):
        self.stop()
        self.persist()
        if self.render:self.render.close()
        self.root.destroy()
    def persist(self):
        if self.i is None:return
        val=self.code.get('1.0','end-1c')
        if val!=self.parts[self.i]:
            self.parts[self.i]=val
            self.done=[k for k in self.done if k<self.i]
            if self.i<5:self.runs={}
        save_file(self.folder/NAMES[self.i],val)
        save_file(self.statefile,json.dumps(dict(passed=self.done,page=self.i,runs=self.runs)))
        self.tabs_update()
    def tabs_update(self):
        for k,b in enumerate(self.tabs):
            b.config(text=('✓ ' if k in self.done else f'{k+1:02} ')+LESSONS[k][0],
                bg='#224d4d' if k==self.i else CARD,fg=MINT if k==self.i else (INK if k<=len(self.done) else '#8494a6'))
        self.nextbtn.config(text='下一关  →' if self.i<5 else '查看对照',fg=MINT if self.i in self.done or self.i==5 else DIM)
    def modify(self,event):
        if not self.code.edit_modified():return
        self.code.edit_modified(False)
        if self.i is not None and self.code.get('1.0','end-1c')!=self.parts[self.i]:
            self.stop();self.persist()
            self.status.config(text='草稿已保存。左侧保留上次画面，点「运行并检查」应用修改。',fg=GOLD)
    def select(self,k):
        self.persist()
        if k>len(self.done):
            self.status.config(text='先完成前面的搭建。下一步会直接使用你已经写好的场景。',fg=GOLD)
            return
        self.stop()
        self.i=k;self.hint=0
        lesson=LESSONS[k]
        self.title.config(text=lesson[1]);self.desc.config(text=lesson[2])
        self.path.config(text='我的实验  /  '+NAMES[k]+('    ·    MJCF' if NAMES[k].endswith('xml') else '    ·    Python 限定练习'))
        self.code.delete('1.0','end');self.code.insert('1.0',self.parts[k]);self.code.edit_reset();self.code.edit_modified(False)
        self.guide.config(text='思考  ·  '+lesson[6])
        self.status.config(text='从右侧代码开始。运行后对照左侧画面和数值。' if k else '第一步  ·  点击 -0.060 修改数值，然后运行。单位是米。',fg=GOLD)
        self.persist()
        try:self.refresh()
        except Exception as e:self.error(e)
        if k==0:
            pos=self.code.search('-0.060','1.0')
            if pos:self.code.tag_add('sel',pos,pos+'+6c');self.code.mark_set('insert',pos+'+6c')
        self.code.focus_set()
    def restore(self):
        self.stop()
        self.code.delete('1.0','end');self.code.insert('1.0',LESSONS[self.i][3]);self.persist()
        self.hint=0
        self.refresh()
        self.status.config(text='本关已恢复。后续关卡保留草稿，需要重新验证。',fg=GOLD)
    def help(self):
        self.status.config(text=f'提示 {self.hint+1}  ·  '+LESSONS[self.i][4+self.hint],fg=BLUE)
        self.hint=min(1,self.hint+1)
    def next(self):
        self.persist()
        if self.i==5:
            if self.job is None:self.compare()
        elif self.i in self.done:self.select(self.i+1)
        else:self.status.config(text='先运行并通过本关检查。需要思路时点「提示」。',fg=GOLD)
    def refresh(self):
        m,d=build(self.parts,self.i)
        if self.render:self.render.close()
        self.render=None
        self.m,self.d=m,d
        self.render=mj.Renderer(m,height=330,width=514)
        self.series=[]; self.mode=None
        self.draw()
    def draw(self):
        if not self.render:return
        m,d=self.m,self.d
        self.render.update_scene(d,camera=self.cam)
        if self.i==5 and self.series:
            sc=self.render.scene
            for p,active in self.path_points:
                if sc.ngeom>=sc.maxgeom:break
                color=[1,.56,.20,1] if active=='红' else [.2,.96,.88,1]
                mj.mjv_initGeom(sc.geoms[sc.ngeom],mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.002),p,np.eye(3).ravel(),np.array(color,dtype=np.float32))
                sc.ngeom+=1
        img=ImageTk.PhotoImage(Image.fromarray(self.render.render()))
        self.photo.config(image=img);self.photo.img=img
        self.stats.config(text=f'  t  {d.time:.3f} s      nq  {m.nq}      nv  {m.nv}      nu  {m.nu}      Δt  {m.opt.timestep*1000:g} ms')
        c=self.plot;c.delete('all')
        def mark(x,y,s,col=INK):c.create_text(x,y,text=s,anchor='w',fill=col,font=('PingFang SC',-14))
        if self.i==0:
            z=d.geom('desk').xpos[2]+m.geom('desk').size[2]
            mark(12,18,f'桌面剖面    ·    上表面高度 {z*1000:+.1f} mm',MINT if abs(z)<1e-7 else GOLD)
            y=float(np.clip(50-z*800,32,95))
            c.create_rectangle(87,y,491,min(y+32,108),fill='#41657a',outline='')
            c.create_line(80,50,510,50,dash=(5,4),fill=MINT)
            mark(10,50,'z = 0',MINT)
        elif self.i==5:
            mark(10,16,('指令 '+self.mode[0]+'   /   执行 '+self.mode[1] if self.mode else '等待对照实验')+'     J1 位置 rad / 速度 rad/s',MINT)
            for k,col in enumerate((GOLD,BLUE)):
                yy=46+38*k
                vals=[r[k] for r in self.series]
                mark(9,yy,('q   ' if k==0 else 'v   ')+f'{(vals or [0])[-1]:+.2f}',col)
                c.create_line(94,yy,502,yy,fill='#425566')
                if len(vals)>1:c.create_line(*[w for n,v in enumerate(vals) for w in (94+n*2.4,yy-np.clip(v*(23 if k==0 else 13),-17,17))],fill=col,width=2)
            if self.series:
                x=94+self.switch_s*120
                c.create_line(x,28,x,105,fill=INK,dash=(3,3))
        else:
            zz=d.body('red_block').xpos[2]*1000
            mark(12,17,f'红块中心高度  {zz:.1f} mm      接触数  {d.ncon}',MINT)
            if self.series:
                c.create_line(12,90,496,90,fill='#457585',dash=(4,2))
                if len(self.series)>1:c.create_line(*[w for i,z in enumerate(self.series) for w in (12+i*480/max(25,len(self.series)-1),100-z*.7)],fill=GOLD,width=2)
            else:
                mark(12,52,'nq  位置变量数       nv  速度变量数       nu  控制输入数',DIM)
                mark(12,82,'编译后先看初始状态。时间尚未推进。',DIM)
        self.note.config(text='拖动画面旋转  ·  滚动缩放  ·  双击复位视角'+('\n轨迹橙色为旧目标，青色为新目标，竖线为改令时刻。' if self.i==5 else '\n所有操作只在 MuJoCo 中执行。按 ⌘↵ 重新运行。'))
    def error(self,e):
        self.stop()
        why=str(e)
        if isinstance(e,SyntaxError):why=f'第 {e.lineno} 行语法错误。检查冒号、括号和缩进。'
        elif isinstance(e,KeyError):why='没有找到需要的对象，请核对模板里的 name 和颜色。'
        self.status.config(text='请检查  ·  '+why[:118],fg=GOLD)
    def run(self):
        self.stop();self.persist()
        try:
            self.refresh()
            if self.i not in (2,5):
                check(self.m,self.d,self.i)
                self.passed(f'已导出完整场景 场景-{self.i+1:02}.xml。')
                return
            self.path_points=[]
            if self.i==5:self.switch_s=switch_params(self.parts[5])[1]
            self.gen=trial(self.m,self.d,self.parts,self.i)
            self.status.config(text='运行中  ·  观察左侧的仿真时钟与状态。',fg=BLUE)
            self.tick()
        except Exception as e:self.error(e)
    def tick(self):
        self.job=None
        try:
            self.mode=next(self.gen)
            mj.mj_forward(self.m,self.d)
            if self.i==2:self.series.append(self.d.body('red_block').xpos[2]*1000)
            else:
                self.series.append(self.d.qpos[:1].tolist()+self.d.qvel[:1].tolist())
                self.path_points.append((self.d.site('gripper_frame').xpos.copy(),self.mode[1]))
            self.draw()
            self.job=self.root.after(30 if self.i==2 else 15,self.tick)
        except StopIteration as end:
            self.draw()
            if self.i==2:self.passed(end.value)
            else:
                result=end.value
                with self.log.open('a') as out:out.write(json.dumps(result)+'\n')
                self.runs[self.key(result['target'],result['switch_s'],result['cancel'])]=result
                self.persist();self.compare()
        except Exception as e:self.draw();self.error(e)
    def key(self,target,t,cancel):return f'{target}/{t:.3f}/{cancel}'
    def compare(self):
        try:target,t,cancel=switch_params(self.parts[5])
        except Exception as e:self.error(e);return
        vals=[self.runs.get(self.key(target,round(t/.005)*.005,k)) for k in (False,True)]
        lines=[f'{"C 取消" if r["cancel"] else "B 保留"}  ·  旧令 {r["stale_s"]:.2f}s   峰速 {r["peak_rad_s"]:.2f} rad/s   XY 误差 {r["xy_mm"]:.2f}mm' for r in vals if r]
        if all(vals):self.passed('\n'.join(lines))
        else:self.status.config(text='\n'.join(lines+['保持目标和切换时刻不变，分别运行 False 和 True。']),fg=GOLD)
    def passed(self,msg):
        if self.i not in self.done:self.done.append(self.i)
        self.persist()
        # Export the student's last validated scene, never the exercise placeholders.
        if self.i in (0,1,3,4):
            mj.mj_saveLastXML(str(self.folder/f'场景-{self.i+1:02}.xml'), self.m)
        self.status.config(text=('检查通过  ·  '+msg+'   点击下一关。' if self.i<5 else '配对实验完成\n'+msg),fg=MINT)

def main():
    root=tk.Tk()
    ui=Workshop(root,HERE.parent/'我的实验')
    root.mainloop()

if __name__=='__main__':main()
