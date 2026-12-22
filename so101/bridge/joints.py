"""Feetech protocol 0. Only model and current position READ packets."""
import json, sys, time, subprocess
from pathlib import Path
import serial
from serial.tools.list_ports import comports
FIELD=Path(__file__).resolve().parents[1]/'field'

def packet(i,addr):
    if i not in range(1,7) or addr not in (3,56):
        raise ValueError('Unsupported read')
    body=bytes([i,4,2,addr,2])
    return b'\xff\xff'+body+bytes([~sum(body)&255])

def parse(buf,req):
    if len(buf)!=8 or buf==req or buf[:4]!=req[:4] or sum(buf[2:])%256!=255 or buf[4]:
        raise ValueError('Invalid or missing response ID %d: %s'%(req[2],buf.hex()))
    return int.from_bytes(buf[5:7],'little')

def read(port,i,addr):
    if port.in_waiting: raise ValueError('Unexpected pending serial data')
    req=packet(i,addr)
    if port.write(req)!=8: raise IOError('Short read request')
    return parse(port.read(8),req)

def connect():
    sn=(FIELD/'adapter.txt').read_text().strip()
    candidates=[p.device for p in comports() if sn and (p.vid,p.pid,p.serial_number)==(0x1a86,0x55d3,sn)]
    if len(candidates)!=1: raise RuntimeError('Expected the confirmed CH343 adapter')
    path=candidates[0]
    if subprocess.run(['/usr/sbin/lsof',path,path.replace('/cu.','/tty.')],capture_output=True).returncode!=1:
        raise RuntimeError('Port may be in use')
    port=serial.Serial(port=None,baudrate=1000000,timeout=.35,write_timeout=.35,exclusive=True)
    port.port=path
    port.dtr=False
    port.rts=False
    try:
        port.open()
        time.sleep(.15)
        for i in range(1,7):
            if read(port,i,3)!=777: raise ValueError('Unexpected motor model ID %d'%i)
        return port
    except BaseException:
        port.close()
        raise

def sample(port):
    t0=time.time_ns()//1000000
    q=[read(port,i,56) for i in range(1,7)]
    if not all(0<=x<4096 for x in q): raise ValueError('Unexpected position')
    return dict(start_ms=t0,end_ms=time.time_ns()//1000000,raw_ticks=q,model=777)

def selftest():
    req=packet(1,3)
    assert req.hex()=='ffff0104020302f3' and packet(6,56).hex()=='ffff0604023802b9'
    assert parse(bytes.fromhex('ffff0104000903ee'),req)==777
    for bad in (req,b'',bytes.fromhex('ffff0104000903ef'),bytes.fromhex('ffff0104010903ed'),bytes.fromhex('ffff0204000903ed')):
        try: parse(bad,req)
        except ValueError: continue
        raise AssertionError('bad response accepted')
    print('READ packet tests passed')

if __name__=='__main__':
    selftest()
    if sys.argv[1:]==['--read-once']:
        with connect() as port: data=sample(port)
        print(data)
        (FIELD/'latest-joints.json').write_text(json.dumps(data))
