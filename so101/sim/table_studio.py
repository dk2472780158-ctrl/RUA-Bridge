"""Manual refinement for one frozen camera observation, without robot access."""
import json,time
from pathlib import Path
import tkinter as tk
from PIL import Image,ImageTk
from workshop import BG,MINT,GOLD,DIM,frame,text,button
from table_fit import fit,np
from retake import PHOTO,TOPS as CORNERS,rim_metrics

DIR=PHOTO.parent

class Table:
    def __init__(self,root):
        root.title('SO-101  /  固定相机  ·  方块间距粗测')
        root.configure(bg=BG)
        text(root,'01   核对顶面四角     /     02   填入尺寸     /     03   检查距离',18,MINT,True).pack(anchor='w',padx=16,pady=12)
        self.points=CORNERS.copy()
        self.rim=json.loads((DIR/'observations.json').read_text())[-1]['objects']['tray']['corners']
        self.drag=None
        left=frame(root,BG)
        left.pack(side='left',padx=12,pady=10)
        self.photo=ImageTk.PhotoImage(Image.open(PHOTO).resize((768,432)))
        self.canvas=tk.Canvas(left,width=768,height=432,highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_image(0,0,image=self.photo,anchor='nw')
        self.canvas.create_polygon(*(np.array(self.rim)*.4).ravel(),outline=GOLD,fill='',width=2)
        self.canvas.bind('<ButtonPress-1>',self.start)
        self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<ButtonRelease-1>',lambda e:setattr(self,'drag',None))
        text(left,'本次采集的静态照片   ·   白点可拖动，青线为拟合结果。只选方块顶面。',14,DIM).pack(anchor='w',pady=8)
        right=frame(root,padx=14,pady=10)
        right.pack(side='left',fill='y',padx=10,pady=10)
        text(right,'现场尺寸   /   毫米',17,MINT,True).pack(anchor='w')
        self.fields={}
        for name,label in [('edge','方块边长'),('long','白盒外沿长'),('short','白盒外沿宽'),('height','白盒高度'),('check','蓝绿中心距')]:
            row=frame(right)
            row.pack(fill='x',pady=3)
            text(row,label,width=12).pack(side='left')
            v=tk.StringVar()
            self.fields[name]=v
            tk.Entry(row,width=8,textvariable=v).pack(side='left')
            v.trace_add('write',self.refresh)
        text(right,'可留空。手机裸机长 150 mm，\n宽 71.9 mm，仅作粗略参考。',13,DIM).pack(anchor='w',pady=6)
        self.info=text(right,'',14,GOLD,height=7,width=30)
        self.info.pack(anchor='w')
        button(right,'保存本次粗测',self.save).pack(fill='x')
        button(right,'恢复初始角点',self.reset).pack(fill='x',pady=4)
        self.note=text(right,'未标定基座，禁止用于控制。',13,DIM)
        self.note.pack(anchor='w')
        dims=json.loads(Path(__file__).with_name('tray_dimensions.json').read_text())
        for name,key in [('long','length'),('short','width'),('height','height')]:
            self.fields[name].set(str(dims['reported'][key]*10))
        self.fields['edge'].set(str(dims['approx_cube_edge_mm']))
        self.refresh()

    def reset(self):
        self.points=CORNERS.copy()
        self.refresh()

    def start(self,e):
        dist=np.linalg.norm(self.points.reshape(-1,2)*.4-[e.x,e.y],axis=1)
        self.drag=dist.argmin() if dist.min()<14 else None

    def move(self,e):
        if self.drag is not None:
            self.points.reshape(-1,2)[self.drag]=np.clip([e.x,e.y],[0,0],[767,431])/.4
            self.refresh()

    def refresh(self,*args):
        self.data=None
        self.note.config(text='未标定基座，禁止用于控制。')
        c=self.canvas
        c.delete('marks')
        for x,y in self.points.reshape(-1,2)*.4:
            c.create_oval(x-4,y-4,x+4,y+4,fill='white',outline=BG,tags='marks')
        try:
            out=fit(self.points)
            for square in np.array(out['fitted'])*.4:
                c.create_polygon(*square.ravel(),fill='',outline=MINT,width=2,tags='marks')
            vals={k:float(v.get()) if v.get().strip() else None for k,v in self.fields.items()}
            if any(v is not None and not 0<v<2000 for v in vals.values()): raise ValueError()
            if vals['long'] and vals['short'] and vals['long']<vals['short']: raise ValueError()
        except (ValueError,np.linalg.LinAlgError):
            self.info.config(text='请检查角点顺序和毫米数值')
            return
        edge=vals['edge']
        units='mm' if edge else '倍边长'
        dist=np.array(out['distances'])*(edge or 1)
        lines=[f'{name}    {d:.2f} {units}' for name,d in zip(('红蓝','红绿','蓝绿'),dist)]
        lines.append(f"顶面拟合误差  {out['rms_px']:.2f} px")
        if edge and edge==vals['height']:
            lines.append(f"红块到盒边约  {rim_metrics(out,self.rim,edge)['gap_mm']:.0f} mm")
        if edge and vals['check']: lines.append(f"蓝绿实测偏差  {dist[2]-vals['check']:+.1f} mm")
        self.info.config(text='\n'.join(lines))
        self.data=dict(base_calibrated=False,image=PHOTO.name,corners=self.points.tolist(),inputs_mm=vals,fit_edge_units=out)
    def save(self):
        if self.data is None: return
        path=DIR/f'fit-{time.time_ns()}.json'
        path.write_text(json.dumps(self.data,indent=2))
        self.note.config(text='已保存粗测。未更新控制参数。')

if __name__=='__main__':
    root=tk.Tk()
    Table(root)
    root.mainloop()
