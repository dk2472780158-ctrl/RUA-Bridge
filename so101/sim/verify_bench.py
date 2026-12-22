"""Replay-independent consistency checks of the saved offline experiments."""
import json
import numpy as np
from field_layout import ROOT,anchor
from field_bench import current


def load(name):
    return json.loads((ROOT/name).read_text())


def verify_group(g):
    rows=g['rows']
    assert len(rows)%3==0
    for n in range(0,len(rows),3):
        triple=rows[n:n+3]
        assert [r['method'] for r in triple]==['x','plane_x','xy']
        for r in triple:
            assert r['requested']==r['initial_state']
            for k in ('target','offset_mm','fault','execution_delay_s','requested','frame_age_s','reobserved'):
                assert r[k]==triple[0][k]
            if r['success']:
                assert r['new_target_ok'] and not r['self_contact'] and not r['high_release']
                assert not r['finger_wall_phases'] and r['red_drift_mm']<=15
                if r['pre_switch_drop']:
                    assert r['recovery_lifted']
        if triple[-1]['correction_mm'] is not None:
            assert triple[1]['correction_mm']==[triple[-1]['correction_mm'][0],0.]
    for method in ('x','plane_x','xy'):
        cases=[r for r in rows if r['method']==method and r['pre_switch_drop']]
        print(g['label'],method,sum(r['success'] for r in cases),'/',len(cases))


if __name__=='__main__':
    for group in load('M4-09-recovery.json')['groups']:
        verify_group(group)
    data=load('M4-10-datum.json')
    assert all(r['success'] for g in data['groups'] for r in g['results'])
    assert not any(r['success'] for g in data['mismatched'] for r in g['results'])
    data=load('M4-11-bench.json')
    verify_group(data['recovery'])
    bench=current()
    assert data['recovery']['scene']==bench.digest
    delta=bench.pos['red'][:2]-bench.reset().xanchor[0,:2]
    assert np.isclose(np.linalg.norm(delta),.17)
    assert len(data['initial'])==21 and all(r['success'] for r in data['initial'])
    fixture=np.array([[0,0],[0,-120],[0,120]])
    rr=np.linalg.norm(fixture-[170,10],axis=1)
    np.testing.assert_allclose(anchor(fixture,rr)['pivot_xy_mm'],[170,10])
    print('Static experiment checks passed. No hardware access.')
