"""Interactive launcher for the read-only waypoint recorder."""
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from record_pose import connect, status, load_store


def main():
    root=tk.Tk()
    root.title('RUA-Bridge · 蓝绿抓取点 · 只读')
    root.attributes('-topmost',True)
    title=tk.Label(root,font=('PingFang SC',21),pady=10)
    title.pack()
    state=tk.Label(root,font=('PingFang SC',16),padx=20,pady=8)
    state.pack()
    tk.Label(root,text='先按空格，再用双手托稳臂身。倒计时结束时停稳 1 秒。\n夹爪张开，两指分居方块两侧，不夹紧、不搬动。\n避开夹缝，切勿用手支撑在臂下。遇阻或窗口停止就停。',padx=20,pady=10).pack()
    todo=[(k,v) for k,v in [('blue','蓝'),('green','绿')] if k not in load_store()]
    busy=False
    deadline=None
    port=None
    def arm(event=None):
        nonlocal deadline
        if not busy and todo and deadline is None and port is not None:
            deadline=time.monotonic()+12
    button=tk.Button(root,text='开始 12 秒倒计时（空格）',command=arm)
    button.pack(pady=10)
    root.bind('<space>',arm)
    def update():
        nonlocal busy,deadline,port
        try:
            if not todo:
                title.config(text='蓝、绿抓取点已保存')
                state.config(text='已结束，保持臂身稳定支撑。')
                button.config(state='disabled')
                return
            name,color=todo[0]
            if port is None:
                port=connect()
            if [status(port,i) for i in range(1,7)] != [0]*6:
                raise RuntimeError('有电机使能')
            title.config(text='当前录'+color+'块抓取点',fg='#005fcc' if name=='blue' else '#008255')
            left=None if deadline is None else deadline-time.monotonic()
            state.config(text='六轴使能均为 0 · '+('等待空格' if left is None else f'{max(0,left):.1f} 秒后录点'))
            if left is not None and left<=0:
                busy=True
                port.close()
                port=None
                r=subprocess.run([sys.executable,str(Path(__file__).with_name('record_pose.py')),'--name',name],capture_output=True,text=True,timeout=5)
                if r.returncode:
                    raise RuntimeError(r.stderr.strip().splitlines()[-1])
                print(r.stdout,flush=True)
                todo.pop(0)
                deadline=None
                busy=False
                root.bell()
            root.after(150,update)
        except Exception as exc:
            if port is not None: port.close()
            title.config(text='录点停止，请保持支撑',fg='#b23117')
            state.config(text=str(exc)[:65])
            button.config(state='disabled')
            print(exc,flush=True)
    root.after(50,update)
    try:
        root.mainloop()
    finally:
        if port is not None: port.close()


if __name__=='__main__':
    main()
