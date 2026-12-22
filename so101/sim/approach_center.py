"""Use the pregrasp opening per color to define a constant offset for each trial."""
from center_bench import ROOT,current,nominal_and_candidate,patch,pick,json


def run():
    b=current()
    rows=[]
    for color in ('red','blue','green'):
        opening=float(pick.waypoints(b,color,.345)[0][2][5])
        section,base,approach=nominal_and_candidate(b,opening)
        for split,cases in [('prior',[(0,0),(-5,0),(5,0),(0,-5),(0,5),(-8,0),(8,0)]),
                            ('extra',[(-7,3),(-7,-3),(7,3),(7,-3)])]:
            for offset in cases:
                for tag,fn in [('original',base),('approach',approach)]:
                    with patch.object(pick,'pose',fn):
                        r,_=pick.run(b,color,offset_mm=offset)
                    r.update(center_method=tag,split=split,opening_rad=opening,
                             center_mm=16 if tag=='original' else section['center_x_mm'])
                    rows.append(r)
    for split in ('prior','extra'):
        for tag in ('original','approach'):
            rr=[r for r in rows if r['split']==split and r['center_method']==tag]
            print(split,tag,sum(r['success'] for r in rr),len(rr))
    return dict(simulation_only=True,scene=b.digest,trials=rows)


if __name__=='__main__':
    data=run()
    (ROOT/'M4-16-approach.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
