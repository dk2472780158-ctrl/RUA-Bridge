"""Read-only SO-101 checks. A saved observation is never an execution permit."""
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw
from vision import FIELD, detect
from wrist_check import measure
from startup_state import classify

NAMES = ('底座', '肩部', '肘部', '腕俯仰', '腕旋转', '夹爪')


def margins(ticks, axes):
    if len(ticks) != 6 or [a['id'] for a in axes] != list(range(1, 7)):
        raise ValueError('关节数量或顺序错误')
    result = []
    for x, a in zip(ticks, axes):
        lo, hi = a['soft_min'], a['soft_max']
        if not (type(x) is int and 0 <= x < 4096 and
                0 <= a['raw_min'] <= lo < hi <= a['raw_max'] < 4096):
            raise ValueError('编码器或标定数据无效')
        result.append(dict(id=a['id'], ticks=x, low=lo, high=hi,
                           margin=min(x-lo, hi-x),
                           in_sweep=a['raw_min'] <= x <= a['raw_max']))
    return result


def compare_history(ticks, calibration, history):
    """Compare actual readings only. Targets and stage labels are not joint angles."""
    if history['calibration'] != 'so101-calibration-v1.json':
        raise ValueError('标定文件不匹配')
    expected = [(a['id'], a['name']) for a in calibration['joints']]
    stages = {}
    for stage in history['stages']:
        name = stage['stage']
        joints = stage['joints']
        if name in stages or [(j['id'], j['joint']) for j in joints] != expected:
            raise ValueError('历史记录重复或关节顺序错误')
        actual = [j['actual'] for j in joints]
        margins(actual, calibration['joints'])
        stages[name] = dict(actual=actual,
            tracking_error_ticks=[j['actual']-j['target'] for j in joints])
    rest = stages['safe_rest']['actual']
    delta = [x-y for x,y in zip(ticks,rest,strict=True)]
    return dict(stages=stages, delta_from_rest_ticks=delta,
                encoder_delta_deg=[round(x*360/calibration['ticks_per_rev'],2) for x in delta],
                verified_model_angles=False)


def check(folder):
    obs = json.loads((folder/'observation.json').read_text())
    if obs['model'] != 777 or obs['motion_command_sent'] is not False:
        raise ValueError('来源错误')
    calibration = json.loads((FIELD/'so101-calibration-v1.json').read_text())
    axes = margins(obs['raw_ticks'], calibration['joints'])
    with Image.open(folder/'fixed.jpg') as im:
        objects = detect(im)['objects']
        frame = im.convert('RGB')
    with Image.open(folder/'wrist.jpg') as wrist:
        wrist_result = measure(wrist)
    blocked = ['joint_mapping_unverified', 'camera_to_base_unverified', 'read_only']
    if wrist_result['status'] != 'ok':
        blocked.append('wrist_'+wrist_result['status'])
    for axis in axes:
        if axis['margin'] < 0:
            blocked.append('soft_limit_id%d' % axis['id'])
    for key, obj in objects.items():
        if obj['status'] != 'ok':
            blocked.append(key+'_'+obj['status'])
    result = dict(position_band=classify(obs["raw_ticks"], calibration["joints"]), session=folder.name, sample_ms=obs['end_ms'], axes=axes,
                  windows_gap_ms=obs['windows_sample_gap_ms'], objects=objects,
                  wrist=wrist_result, blockers=blocked, motion_allowed=False, units='ticks and pixels')
    previous = FIELD/'m1-observations'/'m1-3-standup-test.json'
    if previous.is_file():
        result['history'] = compare_history(obs['raw_ticks'], calibration,
                                             json.loads(previous.read_text(encoding='utf-8-sig')))
    (folder/'readiness.json').write_text(json.dumps(result, indent=2))
    pen = ImageDraw.Draw(frame)
    for key, obj in objects.items():
        if obj['pixel']:
            x, y = obj['pixel']
            pen.ellipse((x-15,y-15,x+15,y+15), outline='yellow', width=5)
        elif 'box' in obj:
            pen.rectangle(obj['box'], outline='orange', width=8)
    frame.thumbnail((800,450))
    frame.save(folder/'readiness.png')
    return result


def show(folder, report):
    import tkinter as tk
    from PIL import ImageTk
    from datetime import datetime
    root = tk.Tk()
    root.title('RUA-Bridge   /   SO-101 真机检查')
    def line(text, color='#183248', size=16):
        tk.Label(root, text=text, fg=color, bg='white', font=('PingFang SC', size),
                 anchor='w', padx=20, pady=3).pack(fill='x')
    stamp = datetime.fromtimestamp(report['sample_ms']/1000)
    line(f'只读快照    {stamp:%m-%d %H:%M:%S}     ·     禁止运动', '#ad3615', 19)
    photo = ImageTk.PhotoImage(Image.open(folder/'readiness.png').resize((640,360)))
    tk.Label(root, image=photo).pack()
    line('    '.join(n+' '+report['objects'][k]['status'] for n,k in
                     zip(('红','蓝','绿','白盒'), ('red','blue','green','tray'))))
    for a, name in zip(report['axes'], NAMES):
        diff = a['margin']
        note = ('超出历史扫描' if not a['in_sweep'] else
                f'历史扫描内，距工作区 {-diff} 格' if diff<0 else f'工作区余量 {diff} 格')
        line(f"ID {a['id']}    {name}    {a['ticks']}      工作范围 {a['low']} – {a['high']}      {note}",
             '#ad3615' if diff < 0 else '#183248', 15)
    if 'history' in report:
        delta = report['history']['delta_from_rest_ticks']
        line('相对历史收臂实测值（格）   '+'   '.join(f'{x:+d}' for x in delta), size=14)
    line('待核对关节零位、方向和相机到基座的坐标变换。', size=14)
    root.mainloop()


if __name__ == '__main__':
    if '--live' in sys.argv:
        from observe import collect
        folder = collect()
    else:
        folder = Path(sys.argv[1])
    report = check(folder)
    print(report, flush=True)
    if '--show' in sys.argv:
        show(folder, report)
