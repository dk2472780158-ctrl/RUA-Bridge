"""SO-101 dual camera reader. No serial or robot commands."""
import argparse, base64, io, json, subprocess, threading, time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "field"
EXE = r"C:\Users\Administrator\Documents\Codex\2026-12-22\new-chat\outputs\SO101\mac-link\DualFrames.exe"
roles = ('fixed','wrist')
def start(seconds):
    ip = subprocess.check_output(['ipconfig','getifaddr','en0'], text=True).strip()
    return subprocess.Popen(['ssh','-T','-o',f'ProxyCommand=/usr/bin/nc -G 5 -b en0 -s {ip} %h %p',
        '-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
        '-o','ConnectTimeout=7','-o','ServerAliveInterval=4','-o','ServerAliveCountMax=2',
        '-o',f'UserKnownHostsFile={FIELD/"known_hosts"}','-i',str(Path.home()/'.ssh/id_ed25519'),
        'Administrator@192.168.0.195',EXE,str(seconds)],stdout=subprocess.PIPE)

def receive(proc,updates):
    try:
        for line in proc.stdout:
            now=time.monotonic()
            role,ms,data=line.strip().split(b' ',2)
            name=role.decode('ascii')
            if name not in roles: raise ValueError("Unexpected device")
            raw=base64.b64decode(data,validate=True)
            img=Image.open(io.BytesIO(raw))
            if img.format!='JPEG' or img.width*img.height>9_000_000: raise ValueError('Unexpected format')
            img.load()
            updates(name,int(ms),now,img,raw)
        if proc.wait()!=0: raise RuntimeError('Windows acquisition or SSH failed')
    finally:
        if proc.poll() is None: proc.terminate()

def check(seconds):
    stats={r:[] for r in roles}
    def update(r,t,now,img,raw):
        stats[r].append((t,now))
        (FIELD/(r+'.jpg')).write_bytes(raw)
        if len(stats[r])==1: print(r,img.size)
    receive(start(seconds),update)
    for r,s in stats.items():
        if len(s)<2: raise SystemExit(r+' insufficient frames')
        print(r,len(s),'frames',round((len(s)-1)/(s[-1][1]-s[0][1]),2),'fps')
    print('minimum Windows sampling gap (ms)',min(abs(t-u) for t,_ in stats['fixed'] for u,_ in stats['wrist']))
    (FIELD/'transfer.json').write_text(json.dumps(stats))

def view(seconds):
    import tkinter as tk
    from PIL import ImageTk
    win=tk.Tk()
    win.title('SO-101   |   Windows → Mac   ·   仅相机')
    win.configure(bg='#112735')
    labels={}; latest={}; lock=threading.Lock(); status=['连接中']
    for i,r in enumerate(roles):
        frame=tk.Frame(win,bg='#112735');frame.grid(row=0,column=i,padx=6,pady=10)
        tile=tk.Label(frame,bg='#112735',fg='white',text='等待画面');tile.pack()
        caption=tk.Label(frame,bg='#112735',fg='#84e6ce',font=('Helvetica',15));caption.pack(pady=8)
        labels[r]=tile,caption
    info=tk.Label(win,bg='#112735',fg='white',pady=12);info.grid(row=1,columnspan=2)
    proc=start(seconds)
    def update(r,t,now,img,raw):
        img.thumbnail((540,400))
        with lock: latest[r]=(t,now,img)
    def worker():
        try:
            receive(proc,update);status[0]='采集结束，重新打开可再看'
        except Exception as e: status[0]='连接异常 '+str(e)
    def paint():
        with lock: items=latest.copy()
        for r,(tile,cap) in labels.items():
            name='全局相机' if r=='fixed' else '腕部相机'
            if r not in items: cap.config(text=name+' · 无帧');continue
            t,ts,img=items[r]
            if getattr(tile,'stamp',None)!=t:
                tile.img=ImageTk.PhotoImage(img);tile.config(image=tile.img);tile.stamp=t
            age=time.monotonic()-ts
            cap.config(text=f"{name}  ·  {age:.1f} 秒前收到"+('  ·  已过期' if age>1 else ''),fg='#ffad79' if age>1 else '#84e6ce')
        note=status[0] if proc.poll() is not None or status[0]!='连接中' else '只读预览  ·  每次最长 5 分钟  ·  关闭窗口停止接收'
        info.config(text=note)
        win.after(100,paint)
    threading.Thread(target=worker,daemon=True).start()
    try: paint();win.mainloop()
    finally:
        if proc.poll() is None: proc.terminate()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',type=int,choices=range(3,31))
    a=p.parse_args()
    if a.check: check(a.check)
    else: view(300)
