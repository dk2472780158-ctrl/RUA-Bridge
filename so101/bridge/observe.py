"""One camera pair plus a Mac joint snapshot. No clock synchronization assumed."""
import json, time, uuid
from pathlib import Path
from preview import FIELD, receive, start
from joints import connect, sample

def collect():
    frames={}
    with connect() as port:
        def on_frame(role,ts,now,img,raw):
            frames[role]=(ts,now,raw,time.time_ns()//1000000)
            if len(frames)!=2: return
            span=abs(frames['fixed'][0]-frames['wrist'][0])
            skew=abs(frames['fixed'][1]-frames['wrist'][1])
            if span>150 or skew>.25: return
            if result and result['windows_sample_gap_ms']<=span: return
            data=sample(port)
            result.update(data,windows_sample_gap_ms=span,windows_ms={k:v[0] for k,v in frames.items()},
                          mac_arrival_ms={k:v[3] for k,v in frames.items()},motion_command_sent=False,
                          timing='Windows software sample times; Mac receipt and sequential reads. No hardware sync.')
            pair.update({k:v[2] for k,v in frames.items()})
        result={}; pair={}
        receive(start(6),on_frame)
    if not pair: raise RuntimeError('No sufficiently close pair; no observation saved')
    dest=FIELD/'mac-sessions'/str(uuid.uuid4())
    dest.mkdir(parents=True)
    for role,raw in pair.items(): (dest/(role+'.jpg')).write_bytes(raw)
    (dest/'observation.json').write_text(json.dumps(result,indent=2))
    print(dest, result)
    return dest

if __name__=='__main__': collect()
