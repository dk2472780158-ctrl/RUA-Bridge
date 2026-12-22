"""One passive demonstration, including release. No motor writes or replay."""
import json
import threading
import time
import tkinter as tk
from preview import FIELD, start, receive
from joints import connect, sample
from torque_status import status


def main():
    root=tk.Tk()
    root.title('RUA-Bridge · 红块入盒 · 连续只读示教')
    root.attributes('-topmost',True)
    def line(text,size=16):
        label=tk.Label(root,text=text,font=('PingFang SC',size),anchor='w',padx=18,pady=5)
        label.pack(fill='x')
        return label
    title=line('正在连接双摄和从臂，请先不要动',20)
    details=line('等候数据')
    line('红块上方 → 抓取位置 → 白盒上方 → 释放后撤离')
    line('不按停顿计数。每步停约 2 秒，最后让相机看清白盒。')
    line('仅在能托稳臂重时示教。避开夹点，勿强掰或把手放进臂下。',14)
    line('出现阻力、下坠或窗口提示停止时，停止示教，保持支撑。',14)
    folder=FIELD/'teach-red'/str(time.time_ns())
    folder.mkdir(parents=True)
    print(folder,flush=True)
    port=connect()
    proc=start(240)
    began=time.monotonic()
    latest={}
    fail=[]
    counts={'fixed':0,'wrist':0}
    done=False
    stream=(folder/'passive.jsonl').open('x',buffering=1)
    def camera():
        try:
            with (folder/'frames.jsonl').open('x',buffering=1) as f:
                def save(role,ts,now,img,raw):
                    if done: return
                    name=f'{role}-{counts[role]:05}.jpg'
                    (folder/name).write_bytes(raw)
                    f.write(json.dumps(dict(file=name,role=role,windows_ms=ts,mac_received_s=now))+'\n')
                    counts[role]+=1
                    latest[role]=now
                receive(proc,save)
        except Exception as exc:
            if not done: fail.append(str(exc))
    worker=threading.Thread(target=camera,daemon=True)
    worker.start()
    def stop(reason='已结束'):
        nonlocal done
        if done: return
        done=True
        port.close()
        stream.close()
        if proc.poll() is None: proc.terminate()
        worker.join(timeout=1)
        title.config(text=reason+' · 停止示教，保持支撑',fg='#a43a20')
        details.config(text=f"已保存  固定 {counts['fixed']} 帧   腕部 {counts['wrist']} 帧")
        (folder/'summary.json').write_text(json.dumps(dict(reason=reason,counts=counts,
            timing='Mac receipt, no hardware synchronization',motion_allowed=False),ensure_ascii=False))
        button.config(text='关闭窗口',command=root.destroy)
    button=tk.Button(root,text='结束并保存',command=stop)
    button.pack(pady=12)
    root.protocol('WM_DELETE_WINDOW',lambda:(stop(),root.destroy()))
    def refresh():
        if done: return
        try:
            now=time.monotonic()
            if (folder/'STOP').exists() or now-began>=235: return stop()
            if fail or not worker.is_alive(): return stop('双摄已中断')
            if now-began>10 and any(now-latest.get(k,began)>2 for k in counts):
                return stop('相机超时')
            flags=[status(port,i) for i in range(1,7)]
            if flags!=[0]*6: return stop('力矩状态变化')
            row=sample(port)
            row.update(torque_enable=flags,mac_s=time.monotonic(),motion_command_sent=False)
            stream.write(json.dumps(row)+'\n')
            if len(latest)==2 and all(now-v<1 for v in latest.values()):
                title.config(text='连续采集中 · 六轴使能均为 0 · 双摄在线',fg='#007354')
            else:
                title.config(text='等候双摄，请暂停动作',fg='#ac4720')
            details.config(text=f"剩余 {int(235-now+began)} 秒    关节 {row['raw_ticks']}    双摄 {counts['fixed']} / {counts['wrist']}")
            root.after(65,refresh)
        except Exception as e:
            print(e,flush=True)
            stop('读数异常')
    refresh()
    try: root.mainloop()
    finally: stop()


if __name__=='__main__':
    main()
