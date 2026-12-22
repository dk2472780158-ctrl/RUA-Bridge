"""One supervised opening on this specific bench. No arm writes or EEPROM writes."""
import json
import time
import sys
from joints import FIELD, connect, sample
from servo_config import registers
from torque_status import status

def packet(op,payload):
    body=bytes([6,len(payload)+2,op])+payload
    return b'\xff\xff'+body+bytes([~sum(body)&255])

def exchange(port,op,data,n):
    req=packet(op,data)
    if port.in_waiting or port.write(req)!=len(req):
        raise IOError('Unexpected serial traffic')
    reply=port.read(n+6)
    if len(reply)!=n+6 or reply[:5]!=bytes([255,255,6,n+2,0]) or sum(reply[2:])%256!=255:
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
            if status(port,6)==0:
                return
        except Exception:
            continue
    raise RuntimeError('Cannot verify torque off. Cut power now.')

def run():
    dest=FIELD/'jaw-once-2122-v2.jsonl'
    with connect() as p, dest.open('x') as f:
        def log(**row):
            f.write(json.dumps(row)+'\n')
            f.flush()
        p.timeout=.08
        base=sample(p)['raw_ticks']
        old=read(p,40,10)
        cfg=registers(p,6)
        backup=json.loads((FIELD/'calibration-backups/1797962044582/config.json').read_text())
        if (cfg!=backup['axes'][5] or cfg['mode']!=0 or torque(p)!=[0]*6 or
            any(abs(x-y)>3 for x,y in zip(base,[2091,760,3211,2434,2125,2122])) or
            old!=bytes([0,15,74,8,0,0,220,0,244,1])):
            raise ValueError('Changed start state')
        start=base[5]
        goal=start+120
        params=lambda q:bytes([5])+word(q)+word(0)+word(100)+word(150)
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
            if torque(p)!=[0]*5+[1] or abs(sample(p)['raw_ticks'][5]-start)>4:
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
                if (not start-4<=q[5]<=goal+6 or
                    any(abs(x-y)>5 for x,y in zip(q[:5],base[:5]))):
                    raise RuntimeError('Unexpected displacement')
                if q[5]>=goal-4:
                    break
                if q[5]>best+1:
                    best=q[5]
                    last=now
                if now-last>.25 or now-begin>1.8:
                    raise RuntimeError('Motion stopped early')
                time.sleep(.02)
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

if __name__=='__main__' and sys.argv[1:]==['--supervised-open-once']:
    run()
