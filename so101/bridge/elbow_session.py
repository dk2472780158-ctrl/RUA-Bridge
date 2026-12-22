"""Supervised passive elbow check. No actuator commands; no calibration writes."""
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from hold_check import Hold, bounds
from elbow_backup import verify, read_all, connect, sample, status


def run(folder):
    backup=verify(folder)
    sw=json.loads((folder/'so101-calibration-v1.json').read_text())['joints']
    tracker=Hold(bounds(backup['axes'],sw))
    limits=sw[2]
    axis=backup['axes'][2]
    lo=max(axis['minimum'],limits['soft_min'])
    hi=min(axis['maximum'],limits['soft_max'])
    root=tk.Tk()
    root.title('SO-101   /   ③ 肘部标定前核验')
    def line(size):
        label=tk.Label(root,font=('PingFang SC',size),padx=20,pady=7,anchor='w')
        label.pack(fill='x')
        return label
    title=line(18)
    display=line(26)
    detail=line(16)
    line(14).config(text=f"肘部历史实测 {limits['raw_min']} – {limits['raw_max']}    舵机配置 {axis['minimum']} – {axis['maximum']}    软件限位 {limits['soft_min']} – {limits['soft_max']}")
    progress=line(17)
    line(15).config(text='只读记录。支撑臂重，避开夹点。卡阻、下坠或不确定时停止。')
    line(15).config(text='不找机械极限，不要强掰。筛选读数不能判定机械极限。')
    footer=line(14)
    button=tk.Button(root,text='结束并保存',command=root.destroy)
    button.pack(pady=10)
    path=folder/f"passive-{time.time_ns()}.jsonl"
    print(path,flush=True)
    with connect() as port,path.open('x',buffering=1) as f:
        if read_all(port)!=backup['axes'] or any(a['mode']!=0 for a in backup['axes']):
            raise ValueError('Configuration mismatch')
        start=time.monotonic()
        history=[]
        recorded=set()
        def refresh():
            try:
                if time.monotonic()-start>=240:
                    root.destroy()
                    return
                if any(status(port,i)!=0 for i in range(1,7)):
                    raise ValueError('使能状态变化')
                row=sample(port)
                row['torque_enable']=[0]*6
                f.write(json.dumps(row)+'\n')
                q=row['raw_ticks']
                x=q[2]
                history.append(x)
                duration=tracker.add(row)
                if duration is None:
                    progress.config(text='原始数据已保存，当前帧未入选六轴停稳样本。',fg='#a34320')
                elif duration<900:
                    progress.config(text=f'观察静止区间   {duration/1000:.1f} 秒',fg='#12657a')
                else:
                    key=tracker.buffer[0][0]
                    if key not in recorded:
                        with path.with_suffix('.candidates.jsonl').open('a') as out:
                            out.write(json.dumps(dict(start_ms=key,end_ms=row['start_ms'],
                                samples=len(tracker.buffer),raw_ticks=q,angle_verified=False,
                                motion_allowed=False))+'\n')
                        recorded.add(key)
                    progress.config(text='静止候选已自动记录，保持稳定支撑即可。',fg='#07694c')
                title.config(text='采集中   ·   六轴使能值均为 0   ·   不自动运动')
                display.config(text=f'③ 肘部   {x}     '+('符合采样条件' if lo<=x<=hi else '仅记录原始值'),
                               fg='#0a7761' if lo<=x<=hi else '#af3b20')
                detail.config(text=f'② 肩部 {q[1]}      ④ 腕部 {q[3]}      肘部采样区间 {lo} – {hi}')
                footer.config(text=f'肘部起始 {history[0]}    最小 {min(history)}    最大 {max(history)}    余 {int(240-time.monotonic()+start)} 秒')
                root.after(100,refresh)
            except Exception as exc:
                title.config(text='已停止采集，请停止操作',fg='#af3b20')
                display.config(text=str(exc))
                detail.config(text='')
                progress.config(text='')
                footer.config(text='')
                port.close()
        root.after(0,refresh)
        root.mainloop()


if __name__=='__main__':
    if sys.argv[1:]==['--new']:
        from elbow_backup import backup
        run(backup()[0])
    else:
        run(Path(sys.argv[1]))
