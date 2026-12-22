"""Review stored observations and acquire short camera-only batches."""
import tkinter as tk
from threading import Thread
from queue import Queue,Empty
from PIL import ImageTk
from vision import FIELD,Image,capture,batch

BG='#101923'
MINT='#69ebc0'
GOLD='#ffce64'
NAMES={'red':'红块','green':'绿块','blue':'蓝块','tray':'白盒'}
STATE={'missing':'未找到','ambiguous':'多个候选','clipped':'边缘截断'}

class Review:
    def __init__(self,root):
        self.root=root
        root.title('SO-101  /  固定相机定位  ·  只读')
        root.config(bg=BG)
        self.queue=Queue()
        def label(size):
            obj=tk.Label(root,font=('PingFang SC',-size),bg=BG,fg='white',anchor='w')
            obj.pack(fill='x',padx=14,pady=4)
            return obj
        self.title=label(17)
        self.canvas=tk.Canvas(root,width=960,height=540,highlightthickness=0,bg=BG)
        self.canvas.pack(padx=14)
        self.info=label(15)
        self.note=label(14)
        self.btn=tk.Button(root,text='重新采集 4 秒',command=self.acquire)
        self.btn.pack(pady=(0,10))
        files=sorted((FIELD/'vision').glob('*/observations.json'))
        if files:
            folder=files[-1].parent
            self.show(folder,batch(folder))
        else: self.acquire()

    def show(self,folder,rows):
        last=rows[-1]
        n=len(rows)
        self.title.config(text=f"固定相机    /    已保存 {n} 帧    ·    末帧 {last['frame']}    ·    像素坐标，仅供观察")
        self.pic=ImageTk.PhotoImage(Image.open(folder/last['frame']).resize((960,540)))
        c=self.canvas
        c.delete('all')
        c.create_image(0,0,image=self.pic,anchor='nw')
        summary=[]
        for key,obj in last['objects'].items():
            valid=sum(r['objects'][key]['status']=='ok' for r in rows)
            summary.append(f'{NAMES[key]}   {valid}/{n}')
            color=MINT if obj['pixel'] else GOLD
            if 'box' in obj:
                x,y,u,v=[i/2 for i in obj['box']]
                c.create_rectangle(x,y,u,v,outline=color,width=2)
            elif 'corners' in obj:
                pts=[(a/2,b/2) for a,b in obj['corners']]
                x,y=pts[0]
                c.create_polygon(pts,outline=color,fill='',width=2)
            else:
                summary[-1]+=' '+STATE[obj['status']]
                continue
            if obj['pixel']:
                u,v=obj['pixel']
                detail=f'{u:.0f}, {v:.0f}'
                c.create_oval(u/2-4,v/2-4,u/2+4,v/2+4,fill=color,outline=BG)
            else: detail=STATE[obj['status']]
            c.create_rectangle(x,y-24,x+125,y,fill=BG,outline='')
            c.create_text(x+4,y-12,anchor='w',fill=color,font=('PingFang SC',-14),text=NAMES[key]+'  '+detail)
        self.info.config(text='检出帧数    '+'       '.join(summary))
        ok=all(r['all_visible'] for r in rows)
        self.note.config(fg=MINT if ok else GOLD,text=('本批全部可见' if ok else '本批有缺失或遮挡，请检查画面后重拍')+'    ·    标记为图像中心估计，未转换到机械臂坐标。')

    def acquire(self):
        self.btn.config(state='disabled')
        self.note.config(text='采集中，画面仍是上次结果…')
        def work():
            try: self.queue.put(capture())
            except Exception as e: self.queue.put(e)
        Thread(target=work,daemon=True).start()
        self.poll()

    def poll(self):
        try: result=self.queue.get_nowait()
        except Empty:
            self.root.after(100,self.poll)
            return
        self.btn.config(state='normal')
        if isinstance(result,Exception):
            self.note.config(text='采集失败，未更新画面。'+str(result),fg=GOLD)
        else: self.show(*result)

if __name__=='__main__':
    root=tk.Tk()
    Review(root)
    root.mainloop()
