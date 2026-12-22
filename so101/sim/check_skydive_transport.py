"""Test installed third-party video and event types locally, without contacting a service."""
import asyncio
from types import SimpleNamespace
from av import VideoFrame
from skydive import VideoInput,ActionSpace,Operation
from rua_direct import Episode,parse,np

async def check():
    e=Episode('B','transport-test')
    async def frames():
        while True:
            yield VideoFrame.from_ndarray(e.rgb(),format='rgb24')
    video=VideoInput(frames(),fps=10)
    space=ActionSpace({'computer.press':parse})
    try:
        for i,k in enumerate('RBDCLTO'):
            f=await video.recv()
            assert f.width==600 and f.height==400
            patch=f.to_ndarray(format='rgb24')[15,15]
            if i in (0,1): assert np.argmax(patch)==(0 if i==0 else 2)
            u=SimpleNamespace(op=Operation.READY,command_type='computer.press',
                              command=dict(type='computer.press',key=k))
            assert e.apply(space.project(u))
        assert e.report()['success']
        print('Offline VideoInput + ActionSpace passed; no login or remote inference.')
    finally:
        video.stop()
        e.close()
if __name__=='__main__': asyncio.run(check())
