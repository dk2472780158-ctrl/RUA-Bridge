"""Read volatile position targets without enabling or writing any register."""
import json
from joints import FIELD, connect, parse, sample
from servo_config import registers
from torque_status import status
from startup_state import classify,goal_check


def stored(port,i):
    if i not in range(1,7):
        raise ValueError('Invalid ID')
    body=bytes([i,4,2,42,2])
    req=b'\xff\xff'+body+bytes([~sum(body)&255])
    if port.in_waiting or port.write(req)!=8:
        raise IOError('Serial traffic')
    return parse(port.read(8),req)


def collect():
    sw=json.loads((FIELD/'so101-calibration-v1.json').read_text())['joints']
    ids=range(1,7)
    with connect() as p:
        row=sample(p)
        row['enable_before']=[status(p,i) for i in ids]
        cfg=[registers(p,i) for i in ids]
        row['position']=classify(row['raw_ticks'],sw,cfg)
        row['stored_goals']=[stored(p,i) for i in ids]
        row['after']=sample(p)
        row['enable_after']=[status(p,i) for i in ids]
    row['goal_check']=goal_check(row)
    return row


if __name__=='__main__':
    report=collect()
    (FIELD/f"startup-{report['start_ms']}.json").write_text(json.dumps(report,indent=2))
    print(report)
