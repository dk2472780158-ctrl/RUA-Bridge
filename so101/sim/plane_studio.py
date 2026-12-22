"""Manual A4 validation. Fixed camera only. No robot imports."""
import sys,time,tkinter as tk,json
from pathlib import Path
from queue import Queue,Empty
from threading import Thread
from PIL import Image,ImageTk
from plane import GRID,validate,np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bridge'))
from preview import FIELD,receive,start

BG='#101923'
CARD='#192a39'
MINT='#67efcd'
GOLD='#ffd078'
NAMES=['左上','右上','右下','左下','上边中点','右边中点','下边中点','左边中点','正中心']

def label(parent,s,size=15,color='white'):
    v=tk.Label(parent,text=s,bg=parent['bg'],fg=color,justify='left',anchor='w',font=('PingFang SC',-size))
    v.pack(fill='x',pady=4)
    return v

def guide(c,k,x,y):
    color=MINT if k<4 else GOLD
    c.create_oval(x-5,y-5,x+5,y+5,fill=color,outline=BG,tags='point')
    c.create_text(x+12,y-10,text=str(k+1),fill=color,font=('Helvetica',-16,'bold'),tags='point')

class Panel:
    def __init__(self,root):
        self.root=root
        root.title('SO-101   /   A4 平面标定与独立检验')
        root.configure(bg=BG)
        self.points=[]
        self.q=Queue()
        self.photo=None
        self.busy=False
        left=tk.Frame(root,bg=BG)
        left.pack(side='left',padx=14,pady=12)
        self.title=label(left,'01   /   画纸   ·   单位厘米，纸张竖放',19,MINT)
        self.c=tk.Canvas(left,width=768,height=432,bg=CARD,highlightthickness=0)
        self.c.pack()
        self.c.bind('<Button-1>',self.click)
        self.c.bind('<Motion>',self.zoom)
        self.hint=label(left,'在纸上画出下图的 9 个十字。数字只表示点击顺序，不用抄。',15,GOLD)
        bar=tk.Frame(left,bg=BG)
        bar.pack(fill='x',pady=6)
        for title,fn in [('采集固定相机',self.capture),('撤销一点',self.undo),('查看示意图',self.diagram),('返回照片',self.resume)]:
            tk.Button(bar,text=title,command=fn).pack(side='left',padx=4)
        side=tk.Frame(root,bg=CARD,padx=12,pady=12)
        side.pack(side='left',fill='y',padx=(0,14),pady=12)
        label(side,'从纸张左上角量起',17,MINT)
        label(side,'向右    2、10、18 cm\n向下    3、15、27 cm\n外框    16 × 24 cm')
        self.magnifier=tk.Label(side,bg=BG)
        self.magnifier.pack(pady=5)
        self.result=label(side,'青色四点计算映射\n黄色五点独立检查',15,GOLD)
        label(side,'只适用于纸面高度。\n未标定机械臂基座。\n不发送运动指令。',14,'#bccad8')
        self.diagram()

    def diagram(self):
        if self.busy: return
        self.showing=False
        self.c.delete('all')
        self.title.config(text='01   /   画纸   ·   单位厘米，纸张竖放')
        self.c.create_rectangle(246,24,519,410,outline='white',width=2)
        for x in (2,10,18):
            u=246+13*x
            self.c.create_line(u,63,u,375,fill='#9bb3ca')
            self.c.create_text(u,42,text=f'{x} cm',fill='white')
        for y in (3,15,27):
            v=24+13*y
            self.c.create_line(272,v,480,v,fill='#9bb3ca')
            self.c.create_text(211,v,text=f'{y} cm',fill='white')
        for k,(u,v) in enumerate(GRID): guide(self.c,k,272+1.3*u,63+1.3*v)
        self.hint.config(text='青色先点，黄色后点。纸上只画十字。相机固定，纸面平整，九点都要入镜。')

    def capture(self):
        if self.busy: return
        self.busy=True
        self.hint.config(text='正在采集约 4 秒，请保持画面静止…')
        def work():
            try:
                frames=[]
                def save(role,t,n,im,raw):
                    if role=='fixed': frames[:]=[(t,im,raw)]
                receive(start(4),save)
                if not frames: raise ValueError('未收到固定相机画面')
                t,im,raw=frames[0]
                if im.size!=(1920,1080): raise ValueError('分辨率发生变化')
                folder=FIELD/'plane'/str(t)
                folder.mkdir(parents=True)
                (folder/'fixed.jpg').write_bytes(raw)
                self.q.put((folder,im))
            except Exception as exc: self.q.put(exc)
        Thread(target=work,daemon=True).start()
        self.root.after(100,self.poll)

    def poll(self):
        try: val=self.q.get_nowait()
        except Empty:
            self.root.after(100,self.poll)
            return
        self.busy=False
        if isinstance(val,Exception):
            self.hint.config(text='采集失败，未替换照片。'+str(val))
            return
        self.folder,self.photo=val
        self.points=[]
        self.resume()

    def resume(self):
        if self.busy or self.photo is None: return
        self.showing=True
        self.c.delete('all')
        self.img=ImageTk.PhotoImage(self.photo.resize((768,432)))
        self.c.create_image(0,0,image=self.img,anchor='nw')
        self.title.config(text='02   /   依次点击十字中心   ·   右侧显示放大图')
        self.draw()

    def zoom(self,e):
        if not self.showing: return
        x,y=round(e.x/.4),round(e.y/.4)
        im=self.photo.crop((x-45,y-35,x+46,y+36)).resize((182,142))
        self.loupe=ImageTk.PhotoImage(im)
        self.magnifier.config(image=self.loupe)

    def click(self,e):
        if self.busy or not self.showing or len(self.points)>=9: return
        self.points.append([e.x/.4,e.y/.4])
        self.draw()

    def undo(self):
        if self.showing and self.points and not self.busy:
            self.points.pop()
            self.draw()

    def draw(self):
        self.c.delete('point')
        for k,(x,y) in enumerate(self.points): guide(self.c,k,x*.4,y*.4)
        n=len(self.points)
        if n<9:
            self.hint.config(text=f'第 {n+1} 点   /   {NAMES[n]}   ·   从纸左上向右 {2+GRID[n,0]/10:g} cm，向下 {3+GRID[n,1]/10:g} cm')
            self.result.config(text=f'已选 {n} / 9\n四角拟合，五点检验')
            return
        try: r=validate(self.points)
        except (ValueError,np.linalg.LinAlgError) as exc:
            self.hint.config(text='请撤销并核对顺序。'+str(exc))
            return
        (self.folder/f'check-{time.time_ns()}.json').write_text(json.dumps(r,indent=2))
        self.hint.config(text='已保存本次纸面检查。结果不能直接用于方块顶面或真机。')
        self.result.config(text='五点误差  /  mm\n'+'\n'.join(f'{NAMES[i+4]}   {v:.2f}' for i,v in enumerate(r['check_errors_mm']))+f"\n均方根   {r['rms_mm']:.2f}\n最大   {r['max_mm']:.2f}")

if __name__=='__main__':
    root=tk.Tk()
    Panel(root)
    root.mainloop()
