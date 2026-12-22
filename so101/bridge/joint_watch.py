"""Bounded, position-only monitor. Never interprets in-range as approval."""
import json
import time
import tkinter as tk
from joints import FIELD,connect,sample
from torque_status import status
from servo_config import registers

def watch():
    axes=json.loads((FIELD/'so101-calibration-v1.json').read_text())['joints']
    if [a['id'] for a in axes]!=list(range(1,7)):
        raise ValueError('关节顺序异常')
    root=tk.Tk()
    root.title('SO-101  /  只读位置 · 关闭窗口释放串口')
    def line(size):
        label=tk.Label(root,font=('PingFang SC',size),anchor='w',padx=18,pady=6)
        label.pack(fill='x')
        return label
    line(18).config(text='只读位置   ·   不发送运动指令   ·   不要强掰关节')
    labels={i:line(24 if i==3 else 16) for i in (3,4,1,2,5,6)}
    footer=line(14)
    names=['底座','肩部','肘部（两段臂之间）','腕俯仰（靠近夹爪）','腕旋转','夹爪']
    with connect() as port:
        cfg=[registers(port,i) for i in range(1,7)]
        end=time.monotonic()+120
        def update():
            try:
                if time.monotonic()>=end:
                    root.destroy()
                    return
                if any(status(port,i)!=0 for i in range(1,7)):
                    raise ValueError('力矩使能状态变化')
                data=sample(port)
                for i,(a,c,x) in enumerate(zip(axes,cfg,data['raw_ticks']),1):
                    hi=min(a['soft_max'],c['maximum'])
                    lo=max(a['soft_min'],c['minimum'])
                    note=f'高 {x-hi} 格' if x>hi else f'低 {lo-x} 格' if x<lo else '范围内'
                    labels[i].config(text=f'{i}  {names[i-1]}   {x}    {lo}–{hi}    {note}',
                                     fg='#c5401d' if not lo<=x<=hi else '#08796a')
                footer.config(text=f"采样 {time.strftime('%H:%M:%S')}  ·  使能均为 0  ·  {int(end-time.monotonic())} 秒后关闭  ·  范围内不代表可启动")
                root.after(250,update)
            except Exception as exc:
                for label in labels.values(): label.config(text='—')
                footer.config(text=f'停止采样   {exc}')
                port.close()
        root.after(0,update)
        root.mainloop()

if __name__=='__main__':
    watch()
