"""One supervised wrist roll on this specific bench. No other axis writes or EEPROM writes."""
import json
import time
import sys
from joints import FIELD, connect, sample
from servo_config import registers
from torque_status import status

def packet(op,payload):
    body=bytes([5,len(payload)+2,op])+payload
    return b'\xff\xff'+body+bytes([~sum(body)&255])

def exchange(port,op,data,n):
    req=packet(op,data)
    if port.in_waiting or port.write(req)!=len(req):
        raise IOError('Unexpected serial traffic')
    reply=port.read(n+6)
    if len(reply)!=n+6 or reply[:5]!=bytes([255,255,5,n+2,0]) or sum(reply[2:])%256!=255:
        raise IOError('Bad acknowledgment '+reply.hex())
    return reply[5:-1]

def read(port,a,n):
    return exchange(port,2,bytes([a,n]),n)

def word(x):
    return x.to_bytes(2,'little')

def num(x):
    return int.from_bytes(x,'little')

def write(port,a,data):
    if (a,len(data)) not in {(40,1),(42,2),(46,4),(41,1)}:
        raise ValueError('SRAM whitelist')
    exchange(port,3,bytes([a])+data,0)

def torque(port):
    return [status(port,i) for i in range(1,7)]

def disable(port):
    for _ in range(3):
        try:
            port.reset_input_buffer()
            port.write(packet(3,bytes([40,0])))
            port.read(6)
            if status(port,5)==0:
                return
        except Exception:
            continue
    raise RuntimeError('Cannot verify torque off. Cut power now.')

def run():
    dest=FIELD/'roll-2125-once.jsonl'
    with connect() as p, dest.open('x') as f:
        def log(**row):
            f.write(json.dumps(row)+'\n')
            f.flush()
        p.timeout=.08
        base=sample(p)['raw_ticks']
        old=read(p,40,10)
        cfg=registers(p,5)
        backup=json.loads((FIELD/'calibration-backups/1797963072474/config.json').read_text())
        if (cfg!=backup['axes'][4] or cfg['mode']!=0 or torque(p)!=[0]*6 or
            base!=[2094,761,3122,2434,2125,2240] or
            old!=bytes([0,15,77,8,0,0,220,0,232,3])):
            raise ValueError('Changed start state')
        start=base[4]
        goal=start+57
        params=lambda q:bytes([5])+word(q)+word(0)+word(55)+word(100)
        log(base=base,old=list(old),target=goal,time_ns=time.time_ns())
        try:
            if num(old[2:4])!=start:
                raise ValueError('Start goal differs')
            write(p,46,params(start)[5:])
            write(p,41,params(start)[:1])
            log(preset=list(read(p,40,10)))
            if read(p,40,10)!=bytes([0])+params(start):
                raise RuntimeError('Preset mismatch')
            write(p,40,b'\x01')
            if torque(p)!=[0]*4+[1,0] or abs(sample(p)['raw_ticks'][4]-start)>4:
                raise RuntimeError('Enable mismatch')
            active=read(p,40,10)
            log(active=list(active))
            if active!=bytes([1])+params(start):
                raise RuntimeError('Active parameters changed')
            write(p,42,word(goal))
            begin=time.monotonic()
            last=begin
            best=start
            while True:
                q=sample(p)['raw_ticks']
                now=time.monotonic()
                log(t=now-begin,ticks=q)
                if (not start-4<=q[4]<=goal+3 or
                    any(abs(x-y)>5 for x,y in zip(q[:4]+q[5:],base[:4]+base[5:]))):
                    raise RuntimeError('Unexpected displacement')
                if q[4]>=goal-2:
                    break
                if q[4]>best+1:
                    best=q[4]
                    last=now
                if now-last>.25 or now-begin>1.8:
                    raise RuntimeError('Motion stopped early')
                time.sleep(.015)
        finally:
            disable(p)
            post=sample(p)['raw_ticks']
            flags=torque(p)
            log(post=post,enable=flags)
            print('post',post,'enable',flags,flush=True)
            if flags==[0]*6:
                write(p,46,old[6:])
                write(p,41,old[1:2])
                final=read(p,40,10)
                log(sram=list(final),final=sample(p)['raw_ticks'])
                print('sram',list(final))

