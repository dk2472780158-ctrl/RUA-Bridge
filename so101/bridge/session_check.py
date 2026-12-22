"""Single read-only field visit. Retain paired observations locally for review."""
from pathlib import Path
import json
import subprocess
import sys
import uuid
from joints import connect, sample, FIELD
from preview import receive, start
from torque_status import status
from real_check import check


def capture(seconds=6, require_disabled=False):
    base=Path(__file__).resolve().parent
    for script in ('audit.py','reference_check.py'):
        subprocess.run([sys.executable,str(base/script)],check=True)
    folder=FIELD/'mac-sessions'/str(uuid.uuid4())
    frames=folder/'burst'
    frames.mkdir(parents=True)
    recent={}
    rows=[]
    with connect() as port:
        def on_frame(role, ts, now, img, raw):
            recent[role]=(ts,now,raw)
            if len(recent)!=2:
                return
            a,b=recent['fixed'],recent['wrist']
            if abs(a[0]-b[0])>150 or abs(a[1]-b[1])>.25:
                return
            row=sample(port)
            row.update(windows_sample_gap_ms=abs(a[0]-b[0]),
                       windows_ms={k:v[0] for k,v in recent.items()},
                       torque_enable=[status(port,i) for i in range(1,7)],
                       timing='Software timestamps, sequential serial reads, no hardware sync',
                       motion_command_sent=False)
            if require_disabled and row['torque_enable'] != [0]*6:
                raise RuntimeError('检测到力矩状态异常，已停止采集，没有改变电机状态')
            dest=frames/str(len(rows))
            dest.mkdir()
            for k,v in recent.items():
                (dest/(k+'.jpg')).write_bytes(v[2])
            (dest/'observation.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
            recent.clear()
        receive(start(seconds),on_frame)
    if not rows:
        raise RuntimeError('未获得相机配对，不能复用旧数据')
    best=min(range(len(rows)),key=lambda i:rows[i]['windows_sample_gap_ms'])
    for f in (frames/str(best)).iterdir():
        (folder/f.name).write_bytes(f.read_bytes())
    readings=[check(frames/str(i)) for i in range(len(rows))]
    check(folder)
    axes=list(zip(*(r['raw_ticks'] for r in rows)))
    summary=dict(pairs=len(rows),selected=best,range_ticks=[[min(a),max(a)] for a in axes],
                 torque_all_zero=all(r['torque_enable']==[0]*6 for r in rows),
                 fixed_ok={k:sum(r['objects'][k]['status']=='ok' for r in readings)
                           for k in ('red','blue','green','tray')},
                 wrist_ok=sum(r['wrist']['status']=='ok' for r in readings),
                 blockers=sorted(set().union(*(r['blockers'] for r in readings))),
                 motion_allowed=False)
    (folder/'session.json').write_text(json.dumps(summary,indent=2))
    print(folder,summary)
    print('只读检查结束，未写入标定或发送运动指令。')
    print('关节零位与方向、夹爪开度、相机到基座映射仍需独立验证。')
    return folder


if __name__=='__main__':
    capture()
