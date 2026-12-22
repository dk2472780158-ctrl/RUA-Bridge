"""Red-only follow-up on new diagonal offsets. No production changes."""
from center_bench import ROOT,current,nominal_and_candidate,patch,pick,json


def run():
    b=current()
    opening=float(pick.waypoints(b,'red',.345)[0][2][5])
    section,base,approach=nominal_and_candidate(b,opening)
    rows=[]
    for x in (-9,-6,-3,3,6,9):
        for y in (-4,4):
            for tag,fn in [('original',base),('approach',approach)]:
                with patch.object(pick,'pose',fn):
                    r,_=pick.run(b,'red',offset_mm=(x,y))
                r.update(center_method=tag)
                rows.append(r)
            print(x,y,[r['success'] for r in rows[-2:]])
    print([sum(r['success'] for r in rows[i::2]) for i in (0,1)])
    return dict(simulation_only=True,scene=b.digest,section=section,trials=rows)


if __name__=='__main__':
    (ROOT/'M4-16-red.json').write_text(json.dumps(run(),indent=2,ensure_ascii=False)+'\n')
