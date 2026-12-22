"""RUA-Bridge inference only. No actuator or serial imports."""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rua_train.policy_client import query_policy

URL='http://127.0.0.1:18901'
EXPECTED='Qwen/Qwen3-VL-2B-Instruct+lora_sft_grpo'
DATA=ROOT/'rua_bench/data'
OUT=ROOT/'so101/field/rua-shadow'
ACTIONS={'held':'place_back','empty':'redirect','slip':'regrasp'}


def health():
    with urllib.request.urlopen(URL+'/health',timeout=5) as response:
        r=json.load(response)
    if r.get('model')!=EXPECTED or r.get('status')!='ok':
        raise ValueError('Expected GRPO adapter unavailable')
    return r


def decide(before,now,goal,tel,stage=1):
    if goal not in ('blue','green') or stage not in (1,2):
        raise ValueError('Unsupported RUA switch task')
    required={'frame_age_s','jaw_rad','arm_qvel_norm','red_detected','red_visible_px',
              'red_area_ratio','red_dx_px','red_dy_px','exec_delay_s'}
    if any(tel.get(k) is None for k in required):
        raise ValueError('Incomplete policy features')
    r=query_policy(before,now,goal,tel,stage=stage,url=URL,timeout=30)
    if (r.get('model')!=EXPECTED or r.get('format_valid') is not True
            or r.get('motion_allowed') is not False or type(r.get('reobserve'))!=bool
            or r.get('state_est') not in (*ACTIONS,'uncertain') or r.get('action') not in ACTIONS.values()):
        raise ValueError('Invalid RUA response')
    return r


def bench():
    folder=OUT/str(time.time_ns())
    folder.mkdir(parents=True)
    print(health(),folder,flush=True)
    for line in (DATA/'quick.jsonl').read_text().splitlines():
        case=json.loads(line)
        spec=case['scenario']
        images=case['images']
        calls=[]
        for stage in (1,2):
            r=decide(DATA/images['before'],DATA/images[f'obs{stage}'],spec['goal'],
                     case[f'obs{stage}_features'],stage)
            calls.append(r)
            if not r['reobserve']:
                break
        truth=case['truth_state']
        result=dict(id=spec['scenario_id'],source='simulation',goal=spec['goal'],truth=truth,
                    calls=calls,match=r['state_est']==truth and r['action']==ACTIONS[truth],
                    motion_allowed=False)
        with (folder/'bench.jsonl').open('a') as f:
            f.write(json.dumps(result)+'\n')
        print(spec['scenario_id'],truth,r['state_est'],r['action'],len(calls),result['match'],flush=True)


if __name__=='__main__':
    bench()
