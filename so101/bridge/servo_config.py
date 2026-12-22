"""Read STS3215 configuration only. Register map: LeRobot v0.4.3 feetech/tables.py."""
import json
from joints import FIELD, connect, sample, parse
from torque_status import decode, status

REGISTERS = {9: 2, 11: 2, 31: 2, 33: 1}


def request(i, addr):
    if i not in range(1, 7) or addr not in REGISTERS:
        raise ValueError('Unsupported read')
    body = bytes([i, 4, 2, addr, REGISTERS[addr]])
    return b'\xff\xff' + body + bytes([~sum(body) & 255])


def read_config(port, i, addr):
    req = request(i, addr)
    if port.in_waiting or port.write(req) != len(req):
        raise IOError('Unexpected serial data or incomplete read request')
    buf = port.read(6 + REGISTERS[addr])
    return decode(i, buf) if REGISTERS[addr] == 1 else parse(buf, req)


def signed_offset(value):
    if not 0 <= value < 4096:
        raise ValueError('Unexpected offset encoding')
    return -(value & 2047) if value & 2048 else value


def registers(port, i):
    lo, hi, raw, mode = [read_config(port, i, addr) for addr in (9, 11, 31, 33)]
    return dict(id=i, minimum=lo, maximum=hi, offset_raw=raw,
                homing_offset=signed_offset(raw), mode=mode)


def compare(row, axis, tick):
    lo, hi = row['minimum'], row['maximum']
    if not 0 <= lo < hi <= 4095:
        raise ValueError('Unexpected configured range')
    return dict(name=axis['name'], position=tick,
                windows_sweep=[axis['raw_min'],axis['raw_max']],
                windows_soft=[axis['soft_min'],axis['soft_max']],
                configured_margin=min(tick-lo,hi-tick),
                soft_margin=min(tick-axis['soft_min'],axis['soft_max']-tick))


def render(report):
    lines=['# SO-101 舵机配置快照','',
           '两次配置读取一致。位置与偏移单位为编码器格数，余量为负表示超出相应范围。','',
           '| ID | 关节 | 偏移 | 模式 | 位置 | 舵机配置范围 | 配置余量 | Windows 软件范围 | 软件余量 |',
           '|---|---|---:|---:|---:|---|---:|---|---:|']
    for r in report['registers']:
        a,b=r['windows_soft']
        lines.append(f"| {r['id']} | {r['name']} | {r['homing_offset']} | {r['mode']} | {r['position']} | "
                     f"{r['minimum']}–{r['maximum']} | {r['configured_margin']} | {a}–{b} | {r['soft_margin']} |")
    lines+=['','模式 0 为位置模式。配置范围不代表物理硬限位。偏移值不能直接作为 MuJoCo 的零角或重复叠加到当前位置。',
            '','该历史快照仅供核对。未修改舵机配置，不能据此授权运动。']
    return '\n'.join(lines)+'\n'


def collect():
    axes = json.loads((FIELD/'so101-calibration-v1.json').read_text())['joints']
    ids = list(range(1, 7))
    if [a['id'] for a in axes] != ids:
        raise ValueError('Windows calibration ID mismatch')
    with connect() as port:
        before = sample(port)
        torque = [status(port,i) for i in ids]
        rows = [registers(port,i) for i in ids]
        if rows != [registers(port,i) for i in ids]:
            raise ValueError('Configuration changed during read')
        after = sample(port)
        end_torque = [status(port,i) for i in ids]
    for row, axis, tick in zip(rows, axes, after['raw_ticks'], strict=True):
        row.update(compare(row,axis,tick))
    report = dict(before=before,after=after,torque_before=torque,torque_after=end_torque,
                  registers=rows,consistent_reads=2,motion_allowed=False)
    path = FIELD/f"servo-config-{before['start_ms']}.json"
    with path.open('x') as fp:
        json.dump(report,fp,indent=2)
    path.with_suffix('.md').write_text(render(report))
    print(path)
    print(json.dumps(report))


if __name__ == '__main__':
    collect()
