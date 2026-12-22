"""Read-only single-red task. Pixel evidence cannot set a robot goal."""
import json,subprocess,shlex,time
from pathlib import Path
from PIL import Image
from preview import FIELD,start,receive
from vision import detect


def capture():
    dest=FIELD/'rua-red'/str(time.time_ns())
    dest.mkdir(parents=True)
    def save(role,ts,now,img,raw):
        (dest/(role+'.jpg')).write_bytes(raw)
    receive(start(4),save)
    print(dest,flush=True)
    return dest


def query(folder):
    worker=Path(__file__).with_name('rua_red_worker.py').read_text()
    cmd=('cd rua_bridge && exec env HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 '
         'timeout 100 "$HOME/miniconda3/envs/halo-tracker/bin/python" -c '+shlex.quote(worker))
    p=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','4090-via-a10',cmd],
                     input=(folder/'fixed.jpg').read_bytes(),capture_output=True,timeout=120)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace')[-800:])
    reply=json.loads(p.stdout)
    (folder/'model.json').write_text(json.dumps(reply,indent=2))
    return reply


if __name__=='__main__':
    path=capture()
    print(detect(Image.open(path/'fixed.jpg'))['objects'],flush=True)
    print(query(path)['raw'])
