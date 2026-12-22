"""Exercise the event path without network or login."""
import asyncio,json
from types import SimpleNamespace
from rua_direct import Episode,COLORS,parse,serve,np

class Replay:
    def __init__(self,env,actions):
        self.env=env
        self.actions=actions
        self.acks=[]
    async def events(self):
        for i,k in enumerate(self.actions):
            frame=self.env.rgb()
            assert frame.shape==(400,600,3)
            assert np.array_equal(frame[10,10],COLORS[self.env.target if self.env.stage else 'R'])
            yield SimpleNamespace(action=parse(dict(type='computer.press',character=k.lower())),
                                  update=SimpleNamespace(command_id=str(i)))
    def send_result(self,i,status,**kwargs):
        self.acks.append(status)

async def test():
    assert parse({'type':'computer.click','key':'R'}) is None
    assert parse({'type':'computer.press','key':'ctrl+r'}) is None
    assert parse({'type':'computer.press','key':'o'})=='O'
    reports=[]
    for expected,actions in [('B','DRRBDCLTO'),('G','RGDCLTO'),('B','RGDCLTO'),('G','RB')]:
        e=Episode(expected,'offline-event-test')
        try:
            session=Replay(e,actions)
            await serve(session,e)
            if actions.startswith('DRR'):
                assert session.acks[:3]==['failed','succeeded','failed']
            r=e.report()
            print(expected,actions,r['success'],r['physical_result'])
            reports.append(r)
        finally: e.close()
    assert [r['success'] for r in reports]==[True,True,False,False]
    assert reports[2]['physical_result']['success']
    return reports

if __name__=='__main__':
    asyncio.run(test())
