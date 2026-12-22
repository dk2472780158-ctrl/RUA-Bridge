"""Permutation check for a single pick task. Output is image evidence only."""
import json,subprocess,shlex
from pathlib import Path
from PIL import Image
from vision import detect
from rua_red import capture


def proposals(objects):
    if any(objects[k]['status']!='ok' for k in ('red','blue','green','tray')):
        raise ValueError('Need four unambiguous proposals')
    boxes=[]
    for name in ('blue','tray','green','red'):
        obj=objects[name]
        if name=='tray':
            x,y=zip(*obj['corners'])
            box=[min(x),min(y),max(x),max(y)]
        else:
            box=obj['box']
        boxes.append([max(0,int(box[0]-20)),max(0,int(box[1]-20)),
                      min(1920,int(box[2]+20)),min(1080,int(box[3]+20))])
    return boxes


def check(trial):
    try:
        r=json.loads(trial['raw'])
        if type(r)!=dict or set(r)!={'red','tray'} or sorted(trial['order'])!=list(range(4)):
            return False
        if any(type(v)!=int or not 1<=v<=4 for v in r.values()):
            return False
        return [trial['order'][r[k]-1] for k in ('red','tray')]==[3,1]
    except (KeyError,TypeError,ValueError):
        return False


def run(folder):
    objs=detect(Image.open(folder/'fixed.jpg'))['objects']
    boxes=proposals(objs)
    worker=Path(__file__).with_name('rua_regions_worker.py').read_text()
    cmd=('cd rua_bridge && exec env HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 '
         'timeout 120 "$HOME/miniconda3/envs/halo-tracker/bin/python" -c '+shlex.quote(worker)+' '+shlex.quote(json.dumps(boxes)))
    p=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','4090-via-a10',cmd],
                     input=(folder/'fixed.jpg').read_bytes(),capture_output=True,timeout=140)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace')[-800:])
    report=json.loads(p.stdout)
    report.update(boxes=boxes,objects=objs,motion_allowed=False,task='red_to_tray',
                  matches=sum(check(t) for t in report['trials']))
    (folder/'regions.json').write_text(json.dumps(report,indent=2))
    print(report['matches'],report['trials'])


def evidence(folder):
    r=json.loads((folder/'regions.json').read_text())
    trials=r['trials']
    matches=sum(check(t) for t in trials)
    if (matches!=4 or len(trials)!=4 or
        any(len({t['order'][i] for t in trials})!=4 for i in range(4))):
        raise ValueError('No four-way agreement')
    markup=''
    for index,label,color in [(3,'01  红块','#ffcb57'),(1,'02  白盒','#58ebce')]:
        x,y,right,bottom=r['boxes'][index]
        markup+=f'<rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}" rx="15" fill="none" stroke="{color}" stroke-width="6"/><rect x="{x}" y="{y-60}" width="178" height="60" rx="8" fill="{color}"/><text x="{x+14}" y="{y-18}" font-size="36" font-weight="bold">{label}</text>'
    html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>RUA · 红块入盒</title>
    <style>body{max-width:980px;margin:32px auto;background:#11202c;color:white;font:17px/1.6 system-ui}b{color:#58ebce}svg{display:block;width:100%;border-radius:14px}small{color:#bfced8}</style>
    <small>RUA-Bridge　/　SO-101　/　Qwen3-VL-2B + LoRA SFT + GRPO</small>
    <h1>只取红块，放入白盒</h1><p><b>4 / 4 次选择一致</b>　同一张固定相机实拍，四种候选顺序。机械臂未执行。</p>
    <svg viewBox="0 0 1920 1080"><image href="fixed.jpg" width="1920" height="1080"/>"""+markup+"""</svg>
    <p>彩框由视觉检测生成，RUA 模型选择目标区域。蓝色和绿色保留在原位。</p>
    <small>全图直接定位未通过。候选区域未换算成基座坐标，不能用作真机运动指令。</small></html>"""
    (folder/'index.html').write_text(html)


if __name__=='__main__':
    folder=capture()
    run(folder)
    evidence(folder)
