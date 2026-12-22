"""Supervised one-shot RAM target alignment on the recorded fixture only."""
import json
import time
from joints import FIELD, sample
from torque_status import status
from servo_config import registers

POSE=[2094,761,3122,2434,2125,2240]
OLD=bytes.fromhex('00 0f 5a 0a 00 00 dc 00 e8 03')
LOW=bytes([30,0,40,0])


def packet(op,payload,i=4):
    body=bytes([i,len(payload)+2,op])+payload
    return b'\xff\xff'+body+bytes([~sum(body)&255])


REMAINING={1:2055,2:860,3:3130,6:2242}


def expected(i):
    if i==4:
        return OLD
    return OLD[:2]+REMAINING[i].to_bytes(2,'little')+OLD[4:8]+(500 if i==6 else 1000).to_bytes(2,'little')


def tx(p,a,data=None,n=0,i=4):
    old=expected(i)
    if data is not None and (a,data) not in {
        (46,LOW),(46,old[6:]),(42,POSE[i-1].to_bytes(2,"little")),(40,b'\x00')}:
        raise ValueError('Not in one-shot scope')
    req=packet(2,bytes([a,n]),i) if data is None else packet(3,bytes([a])+data,i)
    if p.in_waiting or p.write(req)!=len(req):
        raise IOError('Port error')
    rep=p.read(n+6)
    if len(rep)!=n+6 or rep[:5]!=bytes([255,255,i,n+2,0]) or sum(rep[2:])%256!=255:
        raise IOError('Bad reply')
    return rep[5:-1]


def off(p,i):
    for _ in range(3):
        try:
            p.reset_input_buffer()
            try:
                tx(p,40,b'\x00',i=i)
            except IOError:
                p.reset_input_buffer()
            if status(p,i)==0:
                return
        except Exception:
            continue
    raise RuntimeError('CUT POWER NOW: torque status unknown')


def flags(p):
    return [status(p,i) for i in range(1,7)]


def align(p,log,i=4):
    old=expected(i)
    match=POSE[i-1].to_bytes(2,'little')
    def exchange(*args,**kw):
        return tx(p,*args,i=i,**kw)

    p.timeout=.04
    backup=json.loads((FIELD/'calibration-backups/1797963072474/config.json').read_text())
    if (registers(p,i)!=backup['axes'][i-1] or flags(p)!=[0]*6 or
            exchange(40,n=10)!=old or sample(p)['raw_ticks']!=POSE):
        raise ValueError('Fixture changed')
    log(axis=i,before=POSE,ram=list(old),time_ns=time.time_ns())
    c=backup['axes'][i-1]
    if c['mode']!=0 or not c['minimum']<POSE[i-1]<c['maximum']:
        raise ValueError('Outside device bounds')
    try:
        exchange(46,LOW)
        if exchange(40,n=10)!=old[:6]+LOW or flags(p)!=[0]*6:
            raise ValueError('Preset not confirmed')
        if sample(p)['raw_ticks']!=POSE:
            raise ValueError('Position drift')
        t=time.monotonic_ns()
        exchange(42,match)

    finally:
        off(p,i)
        post=sample(p)['raw_ticks']
        enable=flags(p)
        log(post=post,enable=enable,time_ns=time.time_ns())
        if enable!=[0]*6:
            raise RuntimeError('Unexpected torque state')
        try:
            state=exchange(40,n=10)
            during=sample(p)['raw_ticks']
        finally:
            exchange(46,old[6:])
    log(observed=list(state),after_off=during,elapsed_ms=(time.monotonic_ns()-t)/1e6)
    time.sleep(.25)
    ram=exchange(40,n=10)
    end=sample(p)['raw_ticks']
    enable=flags(p)
    log(final=end,ram=list(ram),enable=enable)
    if (state[0]!=0 or ram!=old[:2]+match+old[4:] or state[1:]!=ram[1:6]+LOW or
            enable!=[0]*6 or any(q!=POSE for q in [during,post,end])):
        raise RuntimeError('Review readback, do not repeat')
