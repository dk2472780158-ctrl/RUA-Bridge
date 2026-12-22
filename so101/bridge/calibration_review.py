"""Offline review of a single SO-101 session. No hardware or motion interface."""
import argparse
import json
from pathlib import Path

NAMES=('底座旋转','肩部','肘部','腕俯仰','腕旋转','夹爪开度','桌面到基座','方块顶面到基座','抓取中心')
GROUPS=('desk','cube_top','grasp_center')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def review(folder, report, limits):
    session=read(folder/'session.json')
    if session.get('motion_allowed') is not False or session['pairs']!=report['pairs'] or not report['pairs']:
        raise ValueError('采集摘要与复验输入不一致')
    if [j['id'] for j in limits]!=list(range(1,7)) or len(report['diagnostics'])!=6:
        raise ValueError('电机编号或数量错误')
    blockers=[]
    if not session.get('torque_all_zero'):
        blockers.append('采集未确认全部电机使能值为零')
    if not report['candidates']:
        blockers.append('缺少静止候选姿态')
    ranges=session['range_ticks']
    offsets=[]
    for i,(a,(lo,hi)) in enumerate(zip(limits,ranges,strict=True)):
        if not 0<=lo<=hi<4096 or not 0<=a['soft_min']<a['soft_max']<4096:
            raise ValueError('位置记录或软件限位无效')
        margin=min(lo-a['soft_min'],a['soft_max']-hi)
        offsets.append(margin)
        if margin<0:
            observed=str(lo) if lo==hi else f'{lo}–{hi}'
            blockers.append(f"ID {i+1} {NAMES[i]}记录 {observed} 格，软件范围 {a['soft_min']}–{a['soft_max']} 格，最多越界 {-margin} 格")
    entries=[]
    diagnostics=report['diagnostics']+[report['geometry'][key] for key in GROUPS]
    for i,d in enumerate(diagnostics):
        state=d['status']
        error=None
        if state=='review_only':
            error=d['max_check_error' if i<6 else 'max_check_mm']
            note='待人工核验'
            if d.get('zero_extrapolated'):
                note+='，零位为外推值'
                blockers.append(NAMES[i]+'零位未被参考角覆盖')
        elif state=='missing':
            n=4 if i in (6,7) else 2
            note=f"尚缺 {max(0,n-d.get('fit',0))} 个拟合点、{max(0,1-d.get('check',0))} 个复验点"
            if d.get('source_missing'):
                note+='，需注明测量来源'
        else:
            note=d.get('reason') or {'inconsistent_references':'参考变化不单调或位置太近',
                'need_distinct_interior_check':'需要拟合区间内独立的复验点'}.get(state,'参考数据无效')
        entries.append(dict(name=NAMES[i],status=state,max_error=error,
                            unit='°' if i<5 else 'mm',note=note))
    pending=[e['name'] for e in entries if e['status']!='review_only']
    if pending:
        blockers.append('缺少有效独立复验的项目包括'+'、'.join(pending))
    blockers.append('本报告只做离线诊断，不能授权运动')
    return dict(session=folder.name,pairs=report['pairs'],poses=len(report['candidates']),
                entries=entries,soft_margin_ticks=offsets,blockers=blockers,
                fixed_ok=session['fixed_ok'],wrist_ok=session['wrist_ok'],
                motion_allowed=False,calibration_verified=False)


def markdown(r):
    lines=['# SO-101 标定复验记录','',f"批次 `{r['session']}`",'',
           f"共 {r['pairs']} 组配对，筛出 {r['poses']} 个不同的静止姿态。腕部有效 {r['wrist_ok']} 组。",
           '固定相机检出组数为'+'、'.join(f"{name} {r['fixed_ok'][k]}" for k,name in
             zip(('red','blue','green','tray'),('红块','蓝块','绿块','白盒')))+'。','',
           '## 运动拦截原因','',*['- '+b for b in r['blockers']],'','## 独立复验','',
           '| 项目 | 最大复验误差 | 参考数据 |','|---|---:|---|']
    for item in r['entries']:
        error='未计算' if item['max_error'] is None else f"{item['max_error']:.4g} {item['unit']}"
        lines.append(f"| {item['name']} | {error} | {item['note']} |")
    lines+=['','每行的点数按该项单独统计，同一姿态可用于多个关节。图像检出率不等于空间定位精度。缺失数据不记为零误差。',
            '','角度参考应独立于编码器和命令值。平面对应点需包含实际基座坐标，抓取中心需在不同开度下复验。']
    return '\n'.join(lines)+'\n'


def write_review(folder,report):
    limits=read(folder.parent.parent/'so101-calibration-v1.json')['joints']
    result=review(folder,report,limits)
    (folder/'calibration-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (folder/'calibration-review.md').write_text(markdown(result))
    return result


if __name__=='__main__':
    from visit import analyze
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    args=parser.parse_args()
    folder=args.session.resolve()
    analyze(folder)
    print((folder/'calibration-review.md').read_text())
