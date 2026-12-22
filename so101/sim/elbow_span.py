"""Offline consistency test. A constant offset or sign cannot change angular span."""
import json
from math import degrees, isfinite
from encoder_replay import ROOT, mj


def compare(low, high, bounds, divisor):
    left, right = bounds
    if not (0 <= low < high <= 4095 and isfinite(left) and isfinite(right)
            and left < right and divisor in (4095, 4096)):
        raise ValueError('Invalid span')
    span = (high-low)*360/divisor
    excess = span-(right-left)
    return dict(divisor=divisor, span_deg=round(span, 5), excess_deg=round(excess, 5),
                offset_alone_can_fit=excess <= 0)


def audit(folders):
    model = mj.MjModel.from_xml_path(str(ROOT/'我的实验/场景-05.xml'))
    bounds = list(map(degrees, model.joint('elbow_flex').range))
    results = []
    config = None
    for folder in folders:
        axis = json.loads((folder/'config.json').read_text())['axes'][2]
        if axis['id'] != 3 or (config is not None and config != axis):
            raise ValueError('Elbow configuration changed')
        config = axis
        path, = folder.glob('passive-*[0-9].jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        after = json.loads((folder/'after.json').read_text())
        if any(r['torque_enable'] != [0]*6 or r['model'] != 777 for r in rows+[after]):
            raise ValueError('Unexpected device state')
        q = [r['raw_ticks'][2] for r in rows]
        lo, hi = min(q), max(q)
        results.append(dict(session=folder.name, samples=len(q), observed=[lo,hi],
                            endpoint_counts=[q.count(lo), q.count(hi)], after=after['raw_ticks'],
                            tests=[compare(lo,hi,bounds,d) for d in (4095,4096)]))
    post = results[-1]['after'][2]
    hist = json.loads((folders[-1]/'so101-calibration-v1.json').read_text())['joints'][2]
    centers = [(config['minimum']+config['maximum'])/2, (hist['raw_min']+hist['raw_max'])/2]
    return dict(model_bounds_deg=bounds, sessions=results, post_ticks=post,
                post_excess_deg_by_center={str(c):round((post-c)*360/4095-bounds[1],5) for c in centers},
                assumptions='Linear 1:1 mapping. Positive sign for post comparison only. No clipping.',
                calibration_verified=False, motion_allowed=False)


if __name__ == '__main__':
    root = ROOT/'field/calibration-backups'
    folders = [root/name for name in ('1797961858833','1797962044582')]
    result = audit(folders)
    (folders[-1]/'elbow-span.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)
