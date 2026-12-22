"""Kinematic sensitivity only. No motor interface or trajectory export."""
import json
import sys
from pathlib import Path
import mujoco as mj
import numpy as np
from red_release import extract, project, ROOT
from pick import pose


def conflicts(m, d, q):
    d.qpos[:6] = q
    mj.mj_forward(m, d)
    hits = set()
    if np.any((q < m.jnt_range[:6, 0]) | (q > m.jnt_range[:6, 1])):
        hits.add('joint_limit')
    for contact in d.contact:
        if contact.dist >= 0:
            continue
        names = sorted(m.body(m.geom_bodyid[g]).name for g in contact.geom)
        if any(n not in {'world', 'white_tray', 'red_block', 'blue_block', 'green_block',
                         'base_link'} for n in names):
            hits.add('/'.join(names))
    return sorted(hits)


def study(folder):
    obs = json.loads((folder/'readback.json').read_text())
    if (obs['enable_before'] != [0]*6 or obs['enable_after'] != [0]*6 or
            obs['raw_ticks'] != obs['after']['raw_ticks'] or obs['model'] != 777):
        raise ValueError('Expected stable passive readback')
    axes = json.loads((ROOT/'field/so101-calibration-v1.json').read_text())['joints']
    limits = np.array([[x['raw_min'], x['raw_max']] for x in axes[:5]])
    results = []
    for label, b in extract()[2]:
        d = b.reset()
        for cap in (80, 82, 84, 86, 88, 90):
            arm = project(np.array(obs['raw_ticks'][:5]), limits, b.m, np.radians(cap))
            for jaw in (.53, .72):
                start = np.r_[arm, jaw]
                pre = pose(b.m, *b.pos['red'][:2], .07, jaw, tilt=.25)
                up = start.copy()
                up[2] -= .25
                coupled = start.copy()
                coupled[2:4] += [-.2, .2]
                routes = dict(direct=np.linspace(start, pre, 121),
                              coupled=np.vstack([np.linspace(start, coupled, 61),
                                                 np.linspace(coupled, pre, 61)[1:]]),
                              staged=np.vstack([np.linspace(start, up, 61),
                                                np.linspace(up, pre, 61)[1:]]))
                row = dict(layout=label, cap_deg=cap, jaw_rad=jaw,
                           initial=conflicts(b.m, d, start))
                for mode, route in routes.items():
                    hits = [conflicts(b.m, d, q) for q in route]
                    row[mode] = dict(blocked_samples=sum(map(bool, hits)),
                                     pairs=sorted(set().union(*hits)))
                results.append(row)
    report = dict(motion_allowed=False, assumptions='Kinematic samples only. Layout, elbow mapping and jaw unverified. Support and cables absent.',
                  cases=results, clear={mode:sum(not r[mode]['pairs'] for r in results)
                                        for mode in routes})
    (folder/'start-study.json').write_text(json.dumps(report, indent=2))
    print(len(results), report['clear'], sum(bool(r['initial']) for r in results))


if __name__ == '__main__':
    study(Path(sys.argv[1]))
