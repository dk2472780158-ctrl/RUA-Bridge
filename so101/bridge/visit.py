"""One read-only visit. Stable plateaus are candidates, never angular references."""
import argparse
import json
from pathlib import Path
from statistics import median
from calibration_review import NAMES,write_review
from visit_fit import evaluate
from spatial_fit import evaluate_geometry


def plateaus(rows):
    group=[]
    for i,r in enumerate(rows):
        ticks=r['raw_ticks']
        if (r.get('motion_command_sent') is not False or r['model'] != 777
                or r['torque_enable'] != [0]*6 or len(ticks)!=6
                or any(type(v)!=int or not 0<=v<4096 for v in ticks)):
            raise ValueError('设备状态无法确认，停止接收候选姿态')
        if group:
            last=rows[group[-1]]
            times=lambda t: [t['start_ms'], t['windows_ms']['fixed'],t['windows_ms']['wrist']]
            gaps=[x-y for x,y in zip(times(r),times(last))]
            if (not all(0<g<=850 for g in gaps) or
                    any(abs(v-w)>3 for j in group for v,w in zip(ticks,rows[j]['raw_ticks']))):
                yield group
                group=[]
        group.append(i)
    if group:
        yield group


def candidates(rows):
    result=[]
    for group in plateaus(rows):
        duration=rows[group[-1]]['start_ms']-rows[group[0]]['start_ms']
        if len(group)<4 or duration<900:
            continue
        q=[median(values) for values in zip(*(rows[i]['raw_ticks'] for i in group))]
        if any(max(abs(x-y) for x,y in zip(q,p['median_ticks']))<12 for p in result):
            continue
        # Prefer interior samples to reduce the effect of transport delay.
        idx=min(group[1:-1],key=lambda i:rows[i]['windows_sample_gap_ms'])
        result.append(dict(index=idx,median_ticks=q,count=len(group),duration_ms=duration))
    return result


def analyze(folder):
    if not (folder/'session.json').exists():
        raise ValueError('找不到采集批次')
    # Retire only generated results before reevaluating changed input files.
    for name in ('calibration-review.md','calibration-review.json','visit.json'):
        (folder/name).unlink(missing_ok=True)

    summary=json.loads((folder/'session.json').read_text())
    frames=folder/'burst'
    rows=[json.loads((frames/str(i)/'observation.json').read_text()) for i in range(summary['pairs'])]
    if not rows or any(len(r['raw_ticks'])!=6 for r in rows):
        raise ValueError('没有有效的六轴采集数据')
    ranges=[[min(v),max(v)] for v in zip(*(r['raw_ticks'] for r in rows))]
    if ranges!=summary['range_ticks']:
        raise ValueError('采集摘要与原始位置范围不一致')
    poses=candidates(rows)
    counts=[]
    for k in range(6):
        distinct=[]
        for val in sorted(p['median_ticks'][k] for p in poses):
            if not distinct or val-distinct[-1]>=12:
                distinct.append(val)
        counts.append(len(distinct))
    for p in poses:
        sub=frames/str(p['index'])
        report=json.loads((sub/'readiness.json').read_text())
        p['outside_soft_limits']=[a['id'] for a in report['axes'] if a['margin']<0]
        p['frames']=[str((sub/name).relative_to(folder)) for name in ('fixed.jpg','wrist.jpg')]
    fits=evaluate(folder,poses)
    missing=[f'axis_{i+1}_{r["status"]}' for i,r in enumerate(fits) if r['status']!='review_only']
    geometry=evaluate_geometry(folder)
    missing.extend(k for k,r in geometry.items() if r['status']!='review_only')
    result=dict(pairs=len(rows),candidates=poses,distinct_levels=counts,
                diagnostics=fits,geometry=geometry,missing=missing,
                motion_allowed=False,calibration_verified=False)
    write_review(folder,result)
    (folder/'visit.json').write_text(json.dumps(result,indent=2))
    return result


def describe(folder,report):
    lines=[f"只读采集完成   {report['pairs']} 组配对    {len(report['candidates'])} 个不同静止姿态",
           '各轴可区分的读数档数（含重复姿态过滤）']
    lines+=['   '.join(f'{n} {c}' for n,c in zip(NAMES[:6],report['distinct_levels']))]
    for p in report['candidates']:
        lines.append(f"样本 {p['index']}    持续 {p['duration_ms']} ms    超出软件范围的电机 {p['outside_soft_limits']}")
    lines.append('各轴参考拟合状态   '+' / '.join(r['status'] for r in report['diagnostics']))
    for k,r in report['geometry'].items():
        lines.append(f"{k}   {r['status']}   "+(f"复验最大误差 {r['max_check_mm']:.2f} mm" if 'max_check_mm' in r else r.get('reason','')))
    lines+=['读数变化不证明关节方向。未写入参数，未授权运动。',
            '拟合值仅供复核，不能用于驱动。',str(folder)]
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--replay',type=Path)
    group.add_argument('--seconds',type=int,choices=range(6,121),metavar='6..120')
    args=parser.parse_args()
    folder=args.replay
    if folder is None:
        from session_check import capture
        folder=capture(seconds=args.seconds,require_disabled=True)
    report=analyze(folder)
    print(describe(folder,report))
