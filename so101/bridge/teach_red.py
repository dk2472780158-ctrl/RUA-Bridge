"""Passive keyframe collection only. No replay, writes, or torque changes."""
import json
import time
from pathlib import Path
from hold_check import Hold
from joints import FIELD, connect, sample
from torque_status import status

POINTS=[('P1_above_red','红块正上方'),('P2_grasp_red','红块抓取位置'),
        ('P3_above_box','白盒上方放置位置'),('P4_home_obs','返回观察位置')]


class Recorder:
    def __init__(self):
        self.tracker=Hold([(0,4095)]*6)
        self.points={}
        self.origin=None

    def add(self,row):
        duration=self.tracker.add(row)
        q=row['raw_ticks']
        if self.origin is None:
            self.origin=q.copy()
        if len(self.points)==len(POINTS):
            return 'complete'
        if max(abs(x-y) for x,y in zip(q[:5],self.origin[:5]))<12:
            return 'unchanged'
        if duration<1200 or len(self.tracker.buffer)<8:
            return 'moving'
        key=POINTS[len(self.points)][0]
        self.points[key]=dict(raw_ticks=q.copy(),end_ms=row['end_ms'],duration_ms=duration,
                              samples=len(self.tracker.buffer))
        self.origin=q.copy()
        self.tracker.buffer.clear()
        return key

    def save(self,path):
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(kind='passive_candidates',waypoints=self.points,
            validated=False,motion_allowed=False),indent=2))
        temp.replace(path)


def main():
    import tkinter as tk
    root=tk.Tk()
    root.title('SO-101 · 红块入盒 · 只读示教')
    def line(text,size=16,color='#223743'):
        label=tk.Label(root,text=text,font=('PingFang SC',size),fg=color,padx=22,pady=6,anchor='w')
        label.pack(fill='x')
        return label
    top=line('待机 · 未连接串口',22)
    line('只记录关节位置，不驱动、不回放。候选点需复核。')
    line('仅在底座牢固、臂重有可靠支撑且能避开夹点时使用。',15,'#a13b20')
    line('有阻力、下坠或失去支撑时立即停止。不要把手伸到臂下。',15,'#a13b20')
    line('每次姿态变化后停稳 1.2 秒自动留点。无需操作键盘。')
    labels=[line(f'{i+1}   {name}') for i,(_,name) in enumerate(POINTS)]
    note=line('等待读取六轴力矩状态。',14)
    rec=Recorder()
    port=None
    log=None
    folder=None
    def close():
        if port is not None and port.is_open:
            port.close()
        if log is not None:
            log.close()
    def stop(message):
        close()
        top.config(text=message,fg='#a13b20')
        note.config(text='请保持支撑。已停止采集，不会自动运动。')
    def update():
        try:
            if time.monotonic()-started>300:
                stop('采集已到时')
                return
            row=sample(port)
            row['torque_enable']=[status(port,i) for i in range(1,7)]
            log.write(json.dumps(row)+'\n')
            result=rec.add(row)
            if result.startswith('P'):
                rec.save(folder/'candidates.json')
                i=len(rec.points)-1
                labels[i].config(text=f'✓   {POINTS[i][1]}    候选已保存',fg='#087457')
            if len(rec.points)==4:
                close()
                top.config(text='四个候选已保存 · 采集结束')
                note.config(text='请保持支撑。未执行回放。')
                return
            top.config(text='只读采集中 · 六轴使能均为 0',fg='#087457')
            note.config(text='等待候选   '+POINTS[len(rec.points)][1]+'     '+str(row['raw_ticks']))
            root.after(80,update)
        except Exception as exc:
            stop('已停止 · '+str(exc)[:60])
    def begin():
        nonlocal port,folder,log,started
        button.config(state='disabled')
        try:
            port=connect()
            folder=FIELD/'teach-red'/str(time.time_ns())
            folder.mkdir(parents=True)
            log=(folder/'passive.jsonl').open('x',buffering=1)
            started=time.monotonic()
            update()
        except Exception as exc:
            stop('已停止 · '+str(exc)[:60])
    started=0
    button=tk.Button(root,text='开始只读采集',command=begin)
    button.pack(pady=8)
    tk.Button(root,text='结束并关闭',command=root.destroy).pack(pady=8)
    try:
        root.mainloop()
    finally:
        close()


if __name__=='__main__':
    main()
