"""Camera-only goal switching demo. No motor or serial imports."""
import json,time
from preview import FIELD,receive,start
from vision import detect
from wrist_check import measure


def select(objects,goal):
    if goal not in ('red','green','blue'):
        raise ValueError('Unknown goal')
    valid=all(objects[k]['status']=='ok' for k in (goal,'tray'))
    return dict(goal=goal,visible=valid,pixel=objects[goal]['pixel'] if valid else None,
                tray=objects['tray']['pixel'] if valid else None)


def run():
    out=FIELD/'intent'/str(time.time_ns())
    out.mkdir(parents=True)
    rows=[]
    wrist=[]
    def frame(role,ts,now,img,raw):
        if role=='wrist':
            wrist.append(dict(ms=ts,**measure(img)))
            return
        objects=detect(img)['objects']
        goal='red' if len(rows)<5 else 'blue'
        item=select(objects,goal)
        rows.append(dict(ms=ts,**item))
        if item['visible']:
            (out/(goal+'.jpg')).write_bytes(raw)
    receive(start(7),frame)
    counts={g:sum(x['goal']==g and x['visible'] for x in rows) for g in ('red','blue')}
    result=dict(fixed_frames=len(rows),valid_by_goal=counts,wrist_frames=len(wrist),
                wrist_red_ok=sum(x['status']=='ok' for x in wrist),
                motion_sent=False,policy='scripted change after five fixed frames')
    (out/'events.json').write_text(json.dumps(dict(summary=result,rows=rows,wrist=wrist),indent=2))
    print(out,result,flush=True)
    return out,rows


if __name__=='__main__':
    run()
