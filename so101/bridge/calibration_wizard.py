"""Offline SO-101 reference editor. Only saved session files are used."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from uuid import uuid4
from PIL import Image, ImageTk
from calibration_review import GROUPS, NAMES, read
from visit import analyze

BASE=Path(__file__).resolve().parents[1]/'field'/'mac-sessions'
FILES=('references.json','geometry.json','visit.json','calibration-review.md','calibration-review.json')
ROLES=('fit','check')


def number(s):
    v=float(s)
    if not math.isfinite(v):
        raise ValueError('数值必须有限')
    return v


def point(x,y,w,h):
    return (min(1919,max(0,int(1920*x/w))), min(1079,max(0,int(1080*y/h))))


class Editor:
    def __init__(self,path):
        self.path=Path(path).resolve()
        self.before=self.snapshot()
        self.refs=read(self.path/FILES[0]) if self.before[FILES[0]] is not None else None
        if self.before[FILES[1]] is None:
            self.geo=dict(session=self.path.name,groups={
                k:dict(source='',fit=[],check=[]) for k in GROUPS})
        else:
            self.geo=read(self.path/FILES[1])
        if self.geo['session']!=self.path.name:
            raise ValueError('参考文件批次不符')
        self.poses=read(self.path/'visit.json')['candidates']
        self.preview()

    def snapshot(self):
        return {f:(self.path/f).read_bytes() if (self.path/f).exists() else None for f in FILES}

    def preview(self):
        # Isolate the standard analyzer, which retires old reports on replay.
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'mac-sessions'/self.path.name
            target.mkdir(parents=True)
            for f in ('session.json','burst','../../so101-calibration-v1.json'):
                (target/f).symlink_to((self.path/f).resolve())
            for name,data in zip(FILES[:2],(self.refs,self.geo)):
                if data is None:
                    continue
                (target/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
            result=analyze(target)
            if result['candidates']!=self.poses:
                raise ValueError('姿态记录已变化，请重新分析该批次')
            if self.refs is None:
                self.refs=read(target/FILES[0])
            self.review=read(target/FILES[-1])
            self.output={f:(target/f).read_bytes() for f in FILES}

    def change(self,axis,index,role,source,values,remove=None):
        if axis not in range(9) or role not in ROLES:
            raise ValueError('无效项目或用途')
        source=source.strip()
        if remove is None:
            if not source or source.lower() in ('target','ticks','encoder','command'):
                raise ValueError('请填写独立的实测来源')
            nums=[number(v) for v in values]
            if len(nums)!=(1 if axis<6 else 4):
                raise ValueError('请填全数据')
        old=deepcopy((self.refs,self.geo))
        try:
            if axis<6:
                match=[r for r in self.refs if r['axis']==axis+1 and r['index']==index]
                if len(match)!=1:
                    raise ValueError('需要对应的静止姿态')
                r=match[0]
                key='angle_deg' if axis<5 else 'width_mm'
                if remove is None:
                    r.update(source=source,role=role)
                    r[key]=nums[0]
                else:
                    r.update(source=None,role=None)
                    r[key]=None
            else:
                group=self.geo['groups'][GROUPS[axis-6]]
                if remove is not None:
                    group[role].pop(remove)
                    if not any(group[k] for k in ROLES):
                        group['source']=''
                else:
                    if group['source'] and source!=group['source']:
                        raise ValueError('该组参考来源不一致，不能混合')
                    if axis<8 and not (0<=nums[0]<1920 and 0<=nums[1]<1080):
                        raise ValueError('固定相机坐标超出画面')
                    if axis==8 and nums[0]<0:
                        raise ValueError('开度不能为负')
                    for k in ROLES:
                        for row in group[k]:
                            n=1 if axis==8 else 2
                            if row[:n]==nums[:n] or (axis<8 and row[2:]==nums[2:]):
                                raise ValueError('重复位置或开度不能作为独立样本')
                    group['source']=source
                    group[role].append(nums)
            self.preview()
        except Exception:
            self.refs,self.geo=old
            raise

    def save(self):
        self.preview()
        if self.before!=self.snapshot():
            raise ValueError('批次文件已由其他程序更新，请重新打开')
        backup=self.path/'review-backups'/uuid4().hex
        backup.mkdir(parents=True)
        for f,raw in self.before.items():
            if raw is not None:
                (backup/f).write_bytes(raw)
        changed=[]
        try:
            with tempfile.TemporaryDirectory(dir=self.path) as tmp:
                for f,raw in self.output.items():
                    p=Path(tmp)/f
                    p.write_bytes(raw)
                    p.replace(self.path/f)
                    changed.append(f)
        except Exception:
            for f in changed:
                if self.before[f] is None:
                    (self.path/f).unlink(missing_ok=True)
                else:
                    shutil.copyfile(backup/f,self.path/f)
            raise
        self.before=self.snapshot()
        return backup


class Wizard:
    def __init__(self,root,folder):
        self.root=root
        self.editor=Editor(folder)
        self.dirty=False
        root.title('RUA-Bridge  /  SO-101 标定向导')
        root.protocol('WM_DELETE_WINDOW',self.close)
        pane=ttk.Frame(root,padding=16)
        pane.pack()
        bar=ttk.Frame(pane)
        bar.pack(fill='x')
        ttk.Label(bar,text='SO-101   /   离线标定',font=('PingFang SC',20,'bold')).pack(side='left')
        ttk.Button(bar,text='切换批次',command=self.choose).pack(side='right')
        ttk.Button(bar,text='保存并生成报告',command=self.save).pack(side='right')
        self.info=ttk.Label(pane,foreground='#065f58')
        self.info.pack(anchor='w',pady=6)
        body=ttk.Frame(pane)
        body.pack()
        left=ttk.Frame(body)
        left.grid(row=0,column=0,sticky='n')
        right=ttk.Frame(body,padding=(15,0,0,0))
        right.grid(row=0,column=1,sticky='n')
        row=ttk.Frame(left)
        row.pack(fill='x')
        self.pose=ttk.Combobox(row,state='readonly',width=22)
        self.pose.pack(side='left')
        self.cam=ttk.Combobox(row,values=['固定相机','腕部相机'],state='readonly',width=11)
        self.cam.current(0)
        self.cam.pack(side='right')
        for w in (self.pose,self.cam):
            w.bind('<<ComboboxSelected>>',self.refresh)
        self.canvas=tk.Canvas(left,width=576,height=324,bg='#162637',highlightthickness=0)
        self.canvas.pack(pady=6)
        self.canvas.bind('<Button-1>',self.click)
        self.axes=ttk.Label(left)
        self.axes.pack(anchor='w')
        self.block=ttk.Label(left,wraplength=565,foreground='#963c18')
        self.block.pack(anchor='w',pady=6)
        self.table=ttk.Treeview(right,columns=('name','progress'),show='headings',height=9,selectmode='browse')
        for k,label,width in [('name','复验项目',115),('progress','进度或最大误差',252)]:
            self.table.heading(k,text=label)
            self.table.column(k,width=width,stretch=False)
        for i,n in enumerate(NAMES):
            self.table.insert('','end',iid=str(i),values=(n,''))
        self.table.selection_set('0')
        self.table.pack()
        self.table.bind('<<TreeviewSelect>>',self.refresh)
        self.hint=ttk.Label(right,wraplength=365,foreground='#005d67')
        self.hint.pack(anchor='w',pady=5)
        self.role=ttk.Combobox(right,values=['拟合','独立复验'],state='readonly')
        self.role.current(0)
        self.role.pack(fill='x')
        ttk.Label(right,text='实测来源（请勿填写电机指令或编码器值）').pack(anchor='w')
        self.source=ttk.Entry(right)
        self.source.pack(fill='x')
        fields=ttk.Frame(right)
        fields.pack(fill='x')
        self.fields=[]
        for j in range(4):
            label=ttk.Label(fields)
            entry=ttk.Entry(fields,width=8)
            label.grid(row=0,column=j,sticky='w')
            entry.grid(row=1,column=j,sticky='w')
            self.fields.append((label,entry))
        buttons=ttk.Frame(right)
        buttons.pack(fill='x',pady=4)
        ttk.Button(buttons,text='暂存并复算',command=self.add).pack(side='left')
        ttk.Button(buttons,text='移除所选记录',command=self.remove).pack(side='right')
        self.listbox=tk.Listbox(right,height=4,width=40,exportselection=False)
        self.listbox.pack(fill='x')
        self.status=ttk.Label(pane,foreground='#075867',wraplength=925)
        self.status.pack(anchor='w',pady=5)
        self.load()

    def load(self):
        e=self.editor
        self.pose['values']=[f"姿态 {i+1}  ·  帧 {p['index']}" for i,p in enumerate(e.poses)] or ['无静止候选']
        self.pose.current(0)
        self.cam.current(0)
        self.role.current(0)
        self.dirty=False
        self.status.config(text='仅使用已保存的图像。不会连接设备、写入电机或批准运动。')
        self.refresh()

    def refresh(self,event=None):
        e=self.editor
        self.axis=int((self.table.selection() or ['0'])[0])
        a=self.axis
        p=e.poses[self.pose.current()] if e.poses else None
        self.idx=p['index'] if p else None
        self.info.config(text=f"{e.path.name}    ·    {len(e.poses)} 个静止姿态    ·    "+('暂存未保存' if self.dirty else '本地记录'))
        for i,r in enumerate(e.review['entries']):
            msg=r['note'].replace('，需注明测量来源','')
            if r['max_error'] is not None:
                msg=f"{r['max_error']:.3g} {r['unit']}   {msg}"
            self.table.item(str(i),values=(r['name'],msg))
        self.axes.config(text=('编码器原始格数    '+'   '.join(f"{v:g}" for v in p['median_ticks'])) if p else '无可用姿态')
        self.block.config(text='\n'.join(e.review['blockers']))
        self.canvas.delete('all')
        self.clickable=False
        if p:
            path=e.path/p['frames'][self.cam.current()]
            if path.is_file():
                with Image.open(path) as img:
                    self.clickable=self.cam.current()==0 and img.size==(1920,1080)
                    self.photo=ImageTk.PhotoImage(img.resize((576,324)))
                    self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        self.listbox.delete(0,'end')
        self.records=[]
        self.source.delete(0,'end')
        if a<6:
            labels=['角度 °' if a<5 else '开度 mm']
            self.hint.config(text='选择左侧姿态，录入实测值。重复录入会更新该姿态的本轴记录。')
            for row in e.refs:
                if row['axis']==a+1 and row['role'] in ROLES:
                    self.records.append((row['index'],row['role'],None))
                    v=row.get('angle_deg',row.get('width_mm'))
                    self.listbox.insert('end',f"帧 {row['index']}   {row['role']}    {v}    {row['source']}")
        else:
            labels=['开度','X','Y','Z'] if a==8 else ['u','v','基座 X','基座 Y']
            self.hint.config(text='开度和 gripper_link 下的抓取中心坐标均用毫米。' if a==8 else
                             '点固定相机画面填像素，基座坐标用毫米。桌面与方块顶面分开录入。')
            g=e.geo['groups'][GROUPS[a-6]]
            self.source.insert(0,g['source'])
            for role in ROLES:
                for j,values in enumerate(g[role]):
                    self.records.append((self.idx,role,j))
                    self.listbox.insert('end',role+'  '+'   '.join(f'{n:g}' for n in values))
                    if self.clickable and a<8:
                        self.mark(*values[:2],color='#ffdc52' if role=='fit' else '#00d1c1')
        for i,(label,entry) in enumerate(self.fields):
            entry.delete(0,'end')
            if i<len(labels):
                label.config(text=labels[i])
                label.grid()
                entry.grid()
            else:
                label.grid_remove()
                entry.grid_remove()

    def mark(self,u,v,color,tag='saved'):
        x,y=u*.3,v*.3
        self.canvas.create_oval(x-5,y-5,x+5,y+5,outline=color,width=2,tags=tag)

    def click(self,event):
        if self.axis not in (6,7) or not self.clickable:
            return
        uv=point(event.x,event.y,576,324)
        self.canvas.delete('pending')
        self.mark(*uv,color='#ff4671',tag='pending')
        for (_,entry),v in zip(self.fields,uv):
            entry.delete(0,'end')
            entry.insert(0,str(v))

    def apply(self,*args,**kwargs):
        try:
            self.editor.change(self.axis,*args,**kwargs)
        except Exception as exc:
            messagebox.showerror('未录入',str(exc))
            return
        self.dirty=True
        self.refresh()
        self.status.config(text='已在内存中复算。点击“保存并生成报告”后才会更新本地文件。')

    def add(self):
        self.apply(self.idx,ROLES[self.role.current()],self.source.get(),
                   [entry.get() for _,entry in self.fields[:1 if self.axis<6 else 4]])

    def remove(self):
        sel=self.listbox.curselection()
        if sel:
            idx,role,j=self.records[sel[0]]
            self.apply(idx,role,'',[],remove=j if j is not None else 0)

    def save(self):
        if not self.dirty:
            self.status.config(text='没有已暂存的改动。填写后请先点“暂存并复算”。')
            return
        try:
            self.editor.save()
        except Exception as exc:
            messagebox.showerror('未保存',str(exc))
            return
        self.dirty=False
        self.refresh()
        self.status.config(text='原文件已备份。报告保存到 '+str(self.editor.path/'calibration-review.md'))

    def discard(self):
        return not self.dirty or messagebox.askyesno('未保存','放弃已暂存的改动？')

    def choose(self):
        folder=filedialog.askdirectory(initialdir=BASE)
        if folder and self.discard():
            try:
                self.editor=Editor(folder)
            except Exception as exc:
                messagebox.showerror('批次不可用',str(exc))
                return
            self.load()

    def close(self):
        if self.discard():
            self.root.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('session',nargs='?',type=Path)
    args=parser.parse_args()
    root=tk.Tk()
    try:
        folder=args.session or max(BASE.glob('*/visit.json'),key=lambda p:(p.parent/'session.json').stat().st_mtime).parent
        Wizard(root,folder)
    except Exception as exc:
        messagebox.showerror('无法打开采集批次',str(exc))
        root.destroy()
    else:
        root.mainloop()
