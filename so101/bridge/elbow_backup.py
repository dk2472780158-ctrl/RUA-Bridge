"""Snapshot only STS3215 calibration registers. No write or torque commands."""
import hashlib
import json
import shutil
from servo_config import FIELD, connect, sample, registers, signed_offset, status


def read_all(port):
    return [registers(port,i) for i in range(1,7)]


def verify(folder):
    manifest=json.loads((folder/'sha256.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Backup checksum mismatch')
    data=json.loads((folder/'config.json').read_text())
    if [r['id'] for r in data['axes']]!=list(range(1,7)):
        raise ValueError('Invalid ID order')
    for r in data['axes']:
        if signed_offset(r['offset_raw'])!=r['homing_offset'] or not 0<=r['minimum']<r['maximum']<=4095:
            raise ValueError('Invalid configuration')
    return data


def backup():
    with connect() as port:
        row=sample(port)
        row['torque_before']=[status(port,i) for i in range(1,7)]
        row['axes']=read_all(port)
        if read_all(port)!=row['axes']:
            raise ValueError('Configuration changed')
        row['torque_after']=[status(port,i) for i in range(1,7)]
    folder=FIELD/'calibration-backups'/str(row['start_ms'])
    folder.mkdir(parents=True)
    (folder/'config.json').write_text(json.dumps(row,indent=2))
    for name in ('so101-calibration-v1.json','m1-observations/m1-sweep-latest.json','adapter.txt'):
        shutil.copy2(FIELD/name,folder)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    (folder/'sha256.json').write_text(json.dumps(hashes,indent=2))
    if verify(folder)!=row:
        raise ValueError('Invalid round trip')
    return folder,row


if __name__=='__main__':
    folder,row=backup()
    print(folder,row)
